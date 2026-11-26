#!/usr/bin/env bash
# Ascend NPU variant of run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking.sh:
# Qwen3.5-0.8B (LoRA) distilled from Qwen3-VL-32B-Thinking on MMK12.
# Run from the repository root in the Ascend environment (torch-npu, CANN, vLLM + vllm-ascend).
#
# Default layout on one 16-NPU Ascend 910C node: 8 student NPUs (eight TP=1 rollout replicas,
# FSDP2 actor across all 8) and 8 teacher NPUs (four TP=2 replicas). On an 8-NPU node, set
# TRAIN_GPUS=4 TEACHER_GPUS=4.
#
# All paths, thinking flags, and BPM knobs are inherited from the base GPU launcher.
set -euo pipefail

export VLLM_ASCEND_ENABLE_NZ=0
export TRAIN_GPUS=${TRAIN_GPUS:-8}
export TEACHER_GPUS=${TEACHER_GPUS:-8}

# vllm-ascend's AscendSampler does not implement processed_logprobs yet; force raw_logprobs.
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking.sh" \
    actor_rollout_ref.rollout.cudagraph_capture_sizes="[1,2,4,16,64,128,512,1024,2048,3072,4096]" \
    actor_rollout_ref.rollout.logprobs_mode=raw_logprobs \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=PIECEWISE \
    ++distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
    ++distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm.compilation_config.cudagraph_mode=PIECEWISE \
    trainer.logger='["console","tensorboard"]' \
    trainer.experiment_name=qwen3_5_0_8b_lora_mmk12_bpm_qwen3_vl_32b_thinking_npu \
    "$@"
