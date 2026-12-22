#!/usr/bin/env bash
# Ascend NPU variant of run_qwen3_5_2b_bpm_lora_dapo_math_glm_z1_9b.sh:
# Qwen3.5-2B (LoRA) distilled from GLM-Z1-9B-0414 on DAPO-Math-17k (train) / MATH-500 + AIME 2026 (val).
# Run from the repository root in the Ascend environment (torch-npu, CANN, vLLM + vllm-ascend).
#
# Default layout on one 8-NPU node: 4 student NPUs (four TP=1 rollout replicas, FSDP2 actor
# across all 4) and 4 teacher NPUs (four TP=1 replicas of the 9B teacher; override TEACHER_TP=2
# for two TP=2 replicas if memory is tight).
#
# All paths, thinking flags, and BPM knobs are inherited from the base GPU launcher.
set -euo pipefail

export VLLM_ASCEND_ENABLE_NZ=0
export TRAIN_GPUS=${TRAIN_GPUS:-4}
export TEACHER_GPUS=${TEACHER_GPUS:-4}
export STUDENT_TP=${STUDENT_TP:-1}
export TEACHER_TP=${TEACHER_TP:-1}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# vllm-ascend's AscendSampler does not implement processed_logprobs yet; force raw_logprobs.
exec bash "${SCRIPT_DIR}/run_qwen3_5_2b_bpm_lora_dapo_math_glm_z1_9b.sh" \
    trainer.device=npu \
    actor_rollout_ref.rollout.cudagraph_capture_sizes="[1,2,4,16,64,128,512,1024,2048,3072,4096]" \
    actor_rollout_ref.rollout.logprobs_mode=raw_logprobs \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=PIECEWISE \
    ++distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
    ++distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm.compilation_config.cudagraph_mode=PIECEWISE \
    trainer.logger='["console","tensorboard"]' \
    trainer.experiment_name=qwen3_5_2b_lora_dapo_math_bpm_glm_z1_9b_npu \
    "$@"
