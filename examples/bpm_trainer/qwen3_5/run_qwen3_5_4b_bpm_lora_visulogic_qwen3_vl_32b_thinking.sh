#!/usr/bin/env bash
# VisuLogic GRPO task rewards + cross-tokenizer BPM distillation, with a LoRA student.
# Run from the repository root; prepare data with ../data_process/visulogic.py.
# Defaults: one 8-GPU node, 4 student GPUs (FSDP2 + TP=1 rollout), 4 teacher GPUs (TP=2).
# Inherits the native vLLM engines, explicit thinking flags and topology checks from MMK12.
set -euo pipefail

export STUDENT_PATH=${STUDENT_PATH:-Qwen/Qwen3.5-4B}
export TEACHER_PATH=${TEACHER_PATH:-Qwen/Qwen3-VL-32B-Thinking}
export TRAIN_FILE=${TRAIN_FILE:-"$HOME/data/visulogic/train.parquet"}
export VAL_FILE=${VAL_FILE:-"$HOME/data/visulogic/val.parquet"}

exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking.sh" \
    actor_rollout_ref.rollout.n=4 \
    distillation.distillation_loss.use_task_rewards=true \
    distillation.distillation_loss.distillation_loss_coef=1.0 \
    reward.custom_reward_function.path=verl_omni/utils/reward_score/visulogic_reward.py \
    trainer.val_before_train=true \
    trainer.experiment_name=qwen3_5_4b_lora_visulogic_bpm_qwen3_vl_32b_thinking \
    "$@"
