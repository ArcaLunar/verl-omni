#!/usr/bin/env bash
# Qwen3-VL-2B-Thinking (LoRA) on MMMU-Pro, distilled on-policy from Qwen3.5-27B with BPM
# (cross-tokenizer, arXiv:2607.22334). Pure distillation: no task reward in the loss.
# Run from the repository root (reward path resolves relative to cwd).
#
# Layout on one 8-GPU node: student rollout + actor on TRAIN_GPUS (STUDENT_TP per rollout
# replica, FSDP2 actor across all TRAIN_GPUS), teacher on TEACHER_GPUS (TEACHER_TP per
# vLLM replica). Both roles use verl's native vLLM engine: vLLM-Omni does not ship
# qwen3_vl or qwen3_5 pipelines (the teacher `_target_` override lets a native vLLM
# teacher coexist with a top-k distillation loss).
#
# Thinking: both student and teacher explicitly receive enable_thinking=true so both
# operate in the same thinking regime with "<think>\n" pre-filled at the assistant turn.
# Keep teacher_generation_suffix empty so BPM's seam normalization handles any duplicate
# opening "<think>" and preserves clipped thinking responses.
#
# Vocabulary & objective defaults: student (Qwen3-VL, 152k) and teacher (Qwen3.5, 248k)
# are both byte-level BPE with distinct vocabularies. BETA=0.5 uses symmetric JSD
# (override BETA=0.0 for forward KL or BETA=1.0 for skew reverse KL),
# WHITESPACE_MASK=indentation keeps Qwen's lone pre-number space tokens, and TOPK=128
# widens teacher top-k coverage. To combine BPM with GRPO task rewards, pass
# distillation.distillation_loss.use_task_rewards=true together with rollout.n>=4.
#
# Data preparation (run once):
#   python examples/bpm_trainer/data_process/mmmu_pro.py --local_save_dir ~/data/mmmu_pro
#
# Runtime dependencies (all Ray worker nodes): qwen-vl-utils, a vLLM build with Qwen3-VL
# and Qwen3.5 support, and Qwen3.5 Gated-DeltaNet kernels (flash-linear-attention and
# causal-conv1d on GPU, or the matching vllm-ascend stack on NPU).
#
# Environment overrides (Hub IDs or local checkpoint directories are both accepted):
#   STUDENT_PATH           default Qwen/Qwen3-VL-2B-Thinking
#   TEACHER_PATH           default Qwen/Qwen3.5-27B
#   TRAIN_FILE / VAL_FILE  default ~/data/mmmu_pro/{train,val}.parquet
#   TRAIN_GPUS / STUDENT_TP  default 4 / 1
#   TEACHER_GPUS / TEACHER_TP  default 4 / 4 (override TEACHER_TP=2 on 80 GB GPUs for 2 replicas)
set -euo pipefail

# Make verl_omni available to Ray workers (activates the qwen3_vl adapter registration)
export VERL_USE_EXTERNAL_MODULES=${VERL_USE_EXTERNAL_MODULES:+${VERL_USE_EXTERNAL_MODULES},}verl_omni

STUDENT_PATH=${STUDENT_PATH:-Qwen/Qwen3-VL-2B-Thinking}
TEACHER_PATH=${TEACHER_PATH:-Qwen/Qwen3.5-27B}
TRAIN_FILE=${TRAIN_FILE:-"$HOME/data/mmmu_pro/train.parquet"}
VAL_FILE=${VAL_FILE:-"$HOME/data/mmmu_pro/val.parquet"}
TRAIN_GPUS=${TRAIN_GPUS:-4}
STUDENT_TP=${STUDENT_TP:-1}
TEACHER_GPUS=${TEACHER_GPUS:-4}
TEACHER_TP=${TEACHER_TP:-4}
TOPK=${TOPK:-128}
BETA=${BETA:-0.5}
WHITESPACE_MASK=${WHITESPACE_MASK:-indentation}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-8192}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-8192}
# Leave headroom for multi-image MMMU-Pro prompts and the teacher's tokenization.
TEACHER_MAX_MODEL_LEN=${TEACHER_MAX_MODEL_LEN:-32768}
# Target Qwen3-VL text attention and MLP projections while leaving model.visual untouched.
LORA_TARGET_MODULES=${LORA_TARGET_MODULES:-"['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']"}

for name in TRAIN_GPUS STUDENT_TP TEACHER_GPUS TEACHER_TP TOPK; do
    if ! [[ "${!name}" =~ ^[1-9][0-9]*$ ]]; then
        echo "${name} must be a positive integer, got '${!name}'" >&2
        exit 1
    fi
done
if (( TRAIN_GPUS % STUDENT_TP != 0 )); then
    echo "TRAIN_GPUS (${TRAIN_GPUS}) must be a multiple of STUDENT_TP (${STUDENT_TP})" >&2
    exit 1
fi
if (( TEACHER_GPUS % TEACHER_TP != 0 )); then
    echo "TEACHER_GPUS (${TEACHER_GPUS}) must be a multiple of TEACHER_TP (${TEACHER_TP})" >&2
    exit 1
fi

python3 -m verl_omni.trainer.main_omni \
    "data.train_files=${TRAIN_FILE}" \
    "data.val_files=${VAL_FILE}" \
    data.train_batch_size=32 \
    "data.max_prompt_length=${MAX_PROMPT_LEN}" \
    "data.max_response_length=${MAX_RESPONSE_LEN}" \
    data.truncation='error' \
    data.filter_overlong_prompts=true \
    +data.apply_chat_template_kwargs.enable_thinking=true \
    "actor_rollout_ref.model.path=${STUDENT_PATH}" \
    actor_rollout_ref.model.lora_rank=32 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.model.lora_dtype=float32 \
    actor_rollout_ref.model.lora.merge=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.exclude_modules=".*visual.*" \
    "actor_rollout_ref.model.target_modules=${LORA_TARGET_MODULES}" \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.actor.optim.weight_decay=0.01 \
    actor_rollout_ref.actor.optim.clip_grad=1.0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=false \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=false \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.temperature=1.0 \
    "actor_rollout_ref.rollout.tensor_model_parallel_size=${STUDENT_TP}" \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.7 \
    actor_rollout_ref.rollout.load_format=safetensors \
    "actor_rollout_ref.rollout.prompt_length=${MAX_PROMPT_LEN}" \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384 \
    actor_rollout_ref.rollout.enable_prefix_caching=False \
    +actor_rollout_ref.rollout.agent.agent_loop_manager_class=verl_omni.trainer.omni.bpm.agent_loop.BPMAgentLoopManagerTQ \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    distillation.enabled=true \
    distillation.nnodes=1 \
    "distillation.n_gpus_per_node=${TEACHER_GPUS}" \
    distillation.distillation_loss.loss_mode=bpm \
    "distillation.distillation_loss.topk=${TOPK}" \
    distillation.distillation_loss.use_task_rewards=false \
    distillation.distillation_loss.use_policy_gradient=false \
    distillation.distillation_loss.loss_max_clamp=null \
    distillation.teacher_models.teacher_model._target_=verl.workers.config.DistillationTeacherModelConfig \
    "distillation.teacher_models.teacher_model.model_path=${TEACHER_PATH}" \
    distillation.teacher_models.teacher_model.inference.name=vllm \
    "distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=${TEACHER_TP}" \
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=0.8 \
    "distillation.teacher_models.teacher_model.inference.max_model_len=${TEACHER_MAX_MODEL_LEN}" \
    distillation.teacher_models.teacher_model.inference.enable_prefix_caching=False \
    "bpm.beta=${BETA}" \
    "bpm.whitespace_mask=${WHITESPACE_MASK}" \
    bpm.teacher_modalities="['image']" \
    +bpm.teacher_chat_template_kwargs.enable_thinking=true \
    reward.reward_manager.source=register \
    reward.reward_manager.name=naive \
    reward.custom_reward_function.path=verl_omni/utils/reward_score/choice_reward.py \
    reward.custom_reward_function.name=compute_score \
    trainer.val_before_train=true \
    trainer.balance_batch=True \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name=bpm \
    trainer.experiment_name=qwen3_vl_2b_thinking_lora_mmmu_pro_bpm_qwen3_5_27b \
    "trainer.n_gpus_per_node=${TRAIN_GPUS}" \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=10 \
    trainer.total_epochs=3 \
    "$@"
