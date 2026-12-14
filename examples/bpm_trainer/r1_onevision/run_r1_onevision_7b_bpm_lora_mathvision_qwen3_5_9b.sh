#!/usr/bin/env bash
# MathVision GRPO + BPM with a LoRA student. Run from the repository root.
# Defaults to 4 student GPUs and 4 teacher GPUs on one node.
set -euo pipefail

export STUDENT_PATH=${STUDENT_PATH:-Fancy-MLLM/R1-Onevision-7B}
export TEACHER_PATH=${TEACHER_PATH:-Qwen/Qwen3.5-9B}
export TRAIN_FILE=${TRAIN_FILE:-"$HOME/data/mathvision/train.parquet"}
export VAL_FILE=${VAL_FILE:-"$HOME/data/mathvision/val.parquet"}
export LORA_TARGET_MODULES=${LORA_TARGET_MODULES:-"['q_proj','k_proj','v_proj','o_proj']"}

script_dir=$(dirname "${BASH_SOURCE[0]}")

# R1-OneVision reasons from the dataset prompt. The inherited teacher template opens <think>.
exec bash "$script_dir/../qwen3_5/run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking.sh" \
    '~data.apply_chat_template_kwargs.enable_thinking' \
    data.train_batch_size=32 \
    actor_rollout_ref.rollout.n=4 \
    distillation.distillation_loss.use_task_rewards=true \
    distillation.distillation_loss.distillation_loss_coef=1.0 \
    +reward.custom_reward_function.reward_kwargs.format_score=0.0 \
    trainer.val_before_train=true \
    trainer.experiment_name=r1_onevision_7b_lora_mathvision_bpm_qwen3_5_9b \
    "$@"
