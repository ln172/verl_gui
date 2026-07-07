from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from io import BytesIO
from typing import Any

from PIL import Image

from mm_agents.qwen3vl_agent import Qwen3VLAgent, process_image


@dataclass
class PromptBundle:
    messages: list[dict[str, Any]]
    image: Image.Image
    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    processed_image_b64: str


class Qwen3VLPolicyAdapter:
    """Reuse OSWorld's Qwen3-VL prompt/action conventions without API calls."""

    def __init__(
        self,
        *,
        coordinate_type: str = "relative",
        history_n: int = 4,
        add_thought_prefix: bool = False,
    ) -> None:
        self.agent = Qwen3VLAgent(
            coordinate_type=coordinate_type,
            history_n=history_n,
            add_thought_prefix=add_thought_prefix,
        )
        self.coordinate_type = coordinate_type
        self.history_n = history_n
        self.responses: list[str] = []
        self.actions: list[str] = []
        self.screenshots: list[str] = []

    def build_prompt(self, instruction: str, obs: dict[str, Any]) -> PromptBundle:
        screenshot_bytes = obs["screenshot"]
        raw_image = Image.open(BytesIO(screenshot_bytes)).convert("RGB")
        original_width, original_height = raw_image.size

        processed_image_b64 = process_image(screenshot_bytes)
        processed_image = Image.open(BytesIO(base64.b64decode(processed_image_b64))).convert("RGB")
        processed_width, processed_height = processed_image.size
        self.screenshots.append(processed_image_b64)

        current_step = len(self.actions)
        history_start_idx = max(0, current_step - self.history_n)
        previous_actions = [
            f"Step {i + 1}: {self.actions[i]}"
            for i in range(history_start_idx, current_step)
            if i < len(self.actions)
        ]
        previous_actions_str = "\n".join(previous_actions) if previous_actions else "None"

        description_prompt_lines = [
            "Use a mouse and keyboard to interact with a computer, and take screenshots.",
            "* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.",
            "* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.",
            (
                f"* The screen's resolution is {processed_width}x{processed_height}."
                if self.coordinate_type == "absolute"
                else "* The screen's resolution is 1000x1000."
            ),
            "* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.",
            "* If you tried clicking on a program or link but it failed to load even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.",
            "* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.",
        ]
        description_prompt = "\n".join(description_prompt_lines)

        action_description_prompt = """
* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order.
* `type`: Type a string of text on the keyboard.
* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.
* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.
* `right_click`: Click the right mouse button at a specified (x, y) pixel coordinate on the screen.
* `middle_click`: Click the middle mouse button at a specified (x, y) pixel coordinate on the screen.
* `double_click`: Double-click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `triple_click`: Triple-click the left mouse button at a specified (x, y) pixel coordinate on the screen (simulated as double-click since it's the closest action).
* `scroll`: Performs a scroll of the mouse scroll wheel.
* `hscroll`: Performs a horizontal scroll (mapped to regular scroll).
* `wait`: Wait specified seconds for the change to happen.
* `terminate`: Terminate the current task and report its completion status.
* `answer`: Answer a question.
        """

        tools_def = {
            "type": "function",
            "function": {
                "name_for_human": "computer_use",
                "name": "computer_use",
                "description": description_prompt,
                "parameters": {
                    "properties": {
                        "action": {
                            "description": action_description_prompt,
                            "enum": [
                                "key",
                                "type",
                                "mouse_move",
                                "left_click",
                                "left_click_drag",
                                "right_click",
                                "middle_click",
                                "double_click",
                                "scroll",
                                "wait",
                                "terminate",
                            ],
                            "type": "string",
                        },
                        "keys": {"description": "Required only by `action=key`.", "type": "array"},
                        "text": {"description": "Required only by `action=type`.", "type": "string"},
                        "coordinate": {"description": "The x,y coordinates for mouse actions.", "type": "array"},
                        "pixels": {"description": "The amount of scrolling.", "type": "number"},
                        "time": {"description": "The seconds to wait.", "type": "number"},
                        "status": {
                            "description": "The status of the task.",
                            "type": "string",
                            "enum": ["success", "failure"],
                        },
                    },
                    "required": ["action"],
                    "type": "object",
                },
                "args_format": "Format the arguments as a JSON object.",
            },
        }

        system_prompt = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
""" + json.dumps(tools_def) + """
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

# Response format

Response format for every step:
1) Action: a short imperative describing what to do in the UI.
2) A single <tool_call>...</tool_call> block containing only the JSON: {"name": <function-name>, "arguments": <args-json-object>}.

Rules:
- Output exactly in the order: Action, <tool_call>.
- Be brief: one sentence for Action.
- Do not output anything else outside those parts.
- If finishing, use action=terminate in the tool call."""

        instruction_prompt = f"""
Please generate the next move according to the UI screenshot, instruction and previous actions.

Instruction: {instruction}

Previous actions:
{previous_actions_str}"""

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]}
        ]

        history_len = min(self.history_n, len(self.responses))
        if history_len > 0:
            history_responses = self.responses[-history_len:]
            history_screenshots = self.screenshots[-history_len - 1 : -1]
            for idx in range(history_len):
                if idx < len(history_screenshots):
                    history_image = Image.open(BytesIO(base64.b64decode(history_screenshots[idx]))).convert("RGB")
                    content = [{"type": "image", "image": history_image}]
                    if idx == 0:
                        content.append({"type": "text", "text": instruction_prompt})
                    messages.append({"role": "user", "content": content})
                messages.append({"role": "assistant", "content": [{"type": "text", "text": history_responses[idx]}]})
            messages.append({"role": "user", "content": [{"type": "image", "image": processed_image}]})
        else:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": processed_image},
                        {"type": "text", "text": instruction_prompt},
                    ],
                }
            )

        return PromptBundle(
            messages=messages,
            image=processed_image,
            original_width=original_width,
            original_height=original_height,
            processed_width=processed_width,
            processed_height=processed_height,
            processed_image_b64=processed_image_b64,
        )

    def parse_response(self, response: str, prompt: PromptBundle) -> tuple[str, list[str]]:
        low_level_instruction, actions = self.agent.parse_response(
            response,
            prompt.original_width,
            prompt.original_height,
            prompt.processed_width,
            prompt.processed_height,
        )
        self.responses.append(response)
        self.actions.append(low_level_instruction or "No parsed action")
        return low_level_instruction, actions
