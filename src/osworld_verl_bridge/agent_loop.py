from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopMetrics, AgentLoopOutput, register
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from verl.workers.rollout.replica import TokenOutput

from osworld_verl_bridge.env_pool import get_worker_env_pool
from osworld_verl_bridge.qwen3vl_adapter import Qwen3VLPolicyAdapter


def _as_py(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _load_task_config(kwargs: dict[str, Any]) -> dict[str, Any]:
    extra_info = _as_py(kwargs.get("extra_info", {})) or {}
    if isinstance(extra_info, str):
        extra_info = json.loads(extra_info)

    task_config = extra_info.get("task_config")
    if isinstance(task_config, str):
        return json.loads(task_config)
    if isinstance(task_config, dict):
        return task_config

    task_config_path = extra_info.get("task_config_path") or kwargs.get("task_config_path")
    task_config_path = _as_py(task_config_path)
    if not task_config_path:
        raise ValueError("OSWorldAgentLoop requires extra_info.task_config_path or extra_info.task_config")

    path = Path(str(task_config_path)).expanduser()
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _extract_instruction(kwargs: dict[str, Any], task_config: dict[str, Any]) -> str:
    if task_config.get("instruction"):
        return str(task_config["instruction"])
    raw_prompt = kwargs.get("raw_prompt")
    if raw_prompt:
        for message in reversed(list(raw_prompt)):
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                texts = [item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"]
                if texts:
                    return "\n".join(texts)
    raise ValueError("No instruction found in task config or raw_prompt")


def _decode_response(tokenizer, token_ids: list[int]) -> str:
    return tokenizer.decode(token_ids, skip_special_tokens=False)


@register("osworld_qwen3vl")
class OSWorldQwen3VLAgentLoop(AgentLoopBase):
    """verl AgentLoop that drives OSWorld Docker environments with Qwen3-VL."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.max_steps = int(os.getenv("OSWORLD_MAX_STEPS", "15"))
        self.pause = float(os.getenv("OSWORLD_STEP_PAUSE", "0"))
        self.evaluate_at_end = os.getenv("OSWORLD_EVALUATE_AT_END", "0").lower() in {"1", "true", "yes"}
        self.coordinate_type = os.getenv("OSWORLD_COORDINATE_TYPE", "relative")
        self.history_n = int(os.getenv("OSWORLD_HISTORY_N", "4"))

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        task_config = _load_task_config(kwargs)
        instruction = _extract_instruction(kwargs, task_config)
        env = get_worker_env_pool().get()
        policy = Qwen3VLPolicyAdapter(coordinate_type=self.coordinate_type, history_n=self.history_n)

        metrics = AgentLoopMetrics()
        obs = await asyncio.to_thread(env.reset, task_config=task_config)

        prompt_ids: list[int] | None = None
        response_ids: list[int] = []
        response_mask: list[int] = []
        multi_modal_data: dict[str, Any] = {}
        mm_processor_kwargs = self._get_mm_processor_kwargs()
        reward_score = 0.0
        done = False
        last_info: dict[str, Any] = {}

        started = time.time()
        for step_idx in range(self.max_steps):
            prompt_bundle = policy.build_prompt(instruction, obs)
            messages = prompt_bundle.messages
            multi_modal_data = await self.process_multi_modal_info(messages)
            images = multi_modal_data.get("images")
            videos = multi_modal_data.get("videos")
            audios = multi_modal_data.get("audios")
            mm_processor_kwargs = self._get_mm_processor_kwargs(audios)

            prompt_ids = await self.apply_chat_template(
                messages,
                images=images,
                videos=videos,
                audios=audios,
                mm_processor_kwargs=mm_processor_kwargs,
            )

            turn_metrics: dict[str, Any] = {}
            with simple_timer("generate_sequences", turn_metrics):
                output: TokenOutput = await self.server_manager.generate(
                    request_id=uuid4().hex,
                    prompt_ids=prompt_ids,
                    sampling_params=sampling_params,
                    image_data=images,
                    video_data=videos,
                    audio_data=audios,
                    mm_processor_kwargs=mm_processor_kwargs,
                )
            metrics.generate_sequences += turn_metrics.get("generate_sequences", 0.0)
            if output.num_preempted is not None:
                metrics.num_preempted = max(metrics.num_preempted, output.num_preempted)

            turn_response_ids = output.token_ids[: self.rollout_config.response_length - len(response_ids)]
            if not turn_response_ids:
                break
            response_ids.extend(turn_response_ids)
            response_mask.extend([1] * len(turn_response_ids))

            response_text = _decode_response(self.tokenizer, turn_response_ids)
            _, actions = policy.parse_response(response_text, prompt_bundle)
            if not actions:
                reward_score -= 0.05
                break

            for action in actions:
                obs, _, done, last_info = await asyncio.to_thread(env.step, action, self.pause)
                if action == "DONE" or last_info.get("done"):
                    done = True
                    reward_score += 1.0
                    break
                if action == "FAIL" or last_info.get("fail"):
                    done = True
                    reward_score -= 1.0
                    break
            if done or len(response_ids) >= self.rollout_config.response_length:
                break

        if self.evaluate_at_end:
            try:
                reward_score = float(await asyncio.to_thread(env.evaluate))
            except Exception:
                reward_score -= 1.0

        reward_score -= 0.01 * max(0, len(policy.actions) - 1)
        prompt_ids = prompt_ids or []
        response_ids = response_ids[: self.rollout_config.response_length]
        response_mask = response_mask[: self.rollout_config.response_length]

        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            multi_modal_data=multi_modal_data,
            mm_processor_kwargs=mm_processor_kwargs,
            reward_score=reward_score,
            num_turns=max(1, len(policy.responses) * 2),
            metrics=metrics,
            extra_fields={
                "osworld_task_id": task_config.get("id"),
                "osworld_done": done,
                "osworld_info": last_info,
                "osworld_elapsed_s": time.time() - started,
            },
        )

