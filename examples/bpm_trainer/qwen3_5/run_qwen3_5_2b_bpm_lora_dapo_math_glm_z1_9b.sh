#!/usr/bin/env bash
# Qwen3.5-2B (LoRA) on DAPO-Math-17k (train) and MATH-500 + AIME 2026 (val), distilled on-policy from
# GLM-Z1-9B-0414 with BPM (cross-tokenizer, arXiv:2607.22334).
# Run from the repository root.
#
# Reuses run_qwen3_5_2b_bpm_lora_dapo_math_qwen3_32b.sh with GLM-Z1-9B-0414 teacher defaults:
#   - TEACHER_PATH=zai-org/GLM-Z1-9B-0414 (151k GLM-4 byte-level BPE, distinct from Qwen3.5 248k)
#   - TEACHER_TP=1 on TEACHER_GPUS=4 (four TP=1 replicas for the 9B teacher; override TEACHER_TP=2 on smaller GPUs)
#   - TEACHER_CHAT_TEMPLATE_KWARGS="{}" (GLM-Z1's chat template always enables thinking without a toggle;
#     BPM's seam normalization balances "<think>\n" and detects "<|user|>" as a turn-end stop token)
set -euo pipefail

export TEACHER_PATH=${TEACHER_PATH:-zai-org/GLM-Z1-9B-0414}
export TEACHER_GPUS=${TEACHER_GPUS:-4}
export TEACHER_TP=${TEACHER_TP:-1}
export TEACHER_CHAT_TEMPLATE_KWARGS=${TEACHER_CHAT_TEMPLATE_KWARGS:-"{}"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec bash "${SCRIPT_DIR}/run_qwen3_5_2b_bpm_lora_dapo_math_qwen3_32b.sh" \
    trainer.experiment_name=qwen3_5_2b_lora_dapo_math_bpm_glm_z1_9b \
    "$@"
