#!/usr/bin/env bash
# Ascend variant. Defaults to 8 student NPUs and 8 teacher NPUs on one node.
set -euo pipefail

export VLLM_ASCEND_ENABLE_NZ=0
export TRAIN_GPUS=${TRAIN_GPUS:-8}
export TEACHER_GPUS=${TEACHER_GPUS:-8}

script_dir=$(dirname "${BASH_SOURCE[0]}")

# AscendSampler requires raw log probabilities.
exec bash "$script_dir/run_r1_onevision_7b_bpm_lora_mathvision_qwen3_5_9b.sh" \
    actor_rollout_ref.rollout.cudagraph_capture_sizes="[1,2,4,16,64,128,512,1024,2048,3072,4096]" \
    actor_rollout_ref.rollout.logprobs_mode=raw_logprobs \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=PIECEWISE \
    ++distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm.additional_config.weight_nz_mode=0 \
    ++distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm.compilation_config.cudagraph_mode=PIECEWISE \
    trainer.logger='["console","tensorboard"]' \
    trainer.experiment_name=r1_onevision_7b_lora_mathvision_bpm_qwen3_5_9b_npu \
    "$@"
