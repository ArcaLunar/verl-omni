#!/usr/bin/env bash
# Ascend variant: one 16-NPU node (8 student + 8 teacher); set both counts to 4 for 8 NPUs.
# Run from the repository root. Requires torch-npu, CANN, vLLM and vllm-ascend.
set -euo pipefail

export STUDENT_PATH=${STUDENT_PATH:-Qwen/Qwen3.5-4B}
export TEACHER_PATH=${TEACHER_PATH:-Qwen/Qwen3-VL-32B-Thinking}
export TRAIN_FILE=${TRAIN_FILE:-"$HOME/data/visulogic/train.parquet"}
export VAL_FILE=${VAL_FILE:-"$HOME/data/visulogic/val.parquet"}

exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking_npu.sh" \
    actor_rollout_ref.rollout.n=4 \
    distillation.distillation_loss.use_task_rewards=true \
    distillation.distillation_loss.distillation_loss_coef=1.0 \
    reward.custom_reward_function.path=verl_omni/utils/reward_score/visulogic_reward.py \
    trainer.val_before_train=true \
    trainer.experiment_name=qwen3_5_4b_lora_visulogic_bpm_qwen3_vl_32b_thinking_npu \
    "$@"
