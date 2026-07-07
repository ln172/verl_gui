#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}"
TRAIN_DATA="${TRAIN_DATA:-${ROOT_DIR}/data/osworld_train.parquet}"
VAL_DATA="${VAL_DATA:-${TRAIN_DATA}}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-osworld_qwen3vl_ppo}"

python -m verl.trainer.main_ppo \
  data.train_files="${TRAIN_DATA}" \
  data.val_files="${VAL_DATA}" \
  data.prompt_key=prompt \
  data.return_raw_chat=True \
  data.truncation=error \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.rollout.name=sglang \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.agent.default_agent_loop=osworld_qwen3vl \
  actor_rollout_ref.rollout.agent.agent_loop_config_path="${ROOT_DIR}/configs/osworld_agent_loop.yaml" \
  actor_rollout_ref.rollout.agent.num_workers="${OSWORLD_AGENT_WORKERS:-8}" \
  actor_rollout_ref.rollout.prompt_length="${PROMPT_LENGTH:-8192}" \
  actor_rollout_ref.rollout.response_length="${RESPONSE_LENGTH:-2048}" \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP:-1}" \
  actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}" \
  trainer.project_name=osworld_verl \
  trainer.experiment_name="${EXPERIMENT_NAME}" \
  "$@"
