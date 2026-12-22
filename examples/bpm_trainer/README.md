# Cross-Tokenizer On-Policy Distillation (BPM) Recipes

Last updated: 12/22/2026

Recipes for [BPM](https://github.com/verl-project/verl-omni/blob/main/docs/algo/bpm.md): on-policy distillation from a teacher whose
tokenizer differs from the student's. The student samples its own responses; the teacher
scores them after re-rendering the prompt in its own chat template, and its next-token
distribution is mapped onto the student vocabulary by byte-prefix marginalization.

| Recipe | Student / teacher | Platform | Launcher |
| --- | --- | --- | --- |
| MMMU-Pro LoRA, pure distillation | Qwen3-VL-2B-Thinking / Qwen3.5-27B | GPU | [run_qwen3_vl_2b_thinking_bpm_lora_mmmu_pro_qwen3_5_27b.sh](qwen3_vl/run_qwen3_vl_2b_thinking_bpm_lora_mmmu_pro_qwen3_5_27b.sh) |
| MMMU-Pro LoRA, pure distillation | same | Ascend NPU | [run_qwen3_vl_2b_thinking_bpm_lora_mmmu_pro_qwen3_5_27b_npu.sh](qwen3_vl/run_qwen3_vl_2b_thinking_bpm_lora_mmmu_pro_qwen3_5_27b_npu.sh) |

## Qwen3-VL-2B-Thinking from Qwen3.5-27B on MMMU-Pro

The loss is the BPM target alone (`use_task_rewards=false`); the multiple-choice reward
(`choice_reward.py`) is computed for training and validation accuracy logging. Rollouts
sample one response per prompt at temperature 1.0, as in the paper.

Layout on one 8-device node (both GPU and Ascend NPU defaults): student rollout and actor
on `TRAIN_GPUS=4` (`STUDENT_TP=1`, four rollout replicas and FSDP2 across all 4 devices),
teacher on `TEACHER_GPUS=4` (`TEACHER_TP=4`, one 4-way tensor-parallel vLLM replica for
the 27B teacher). Both roles run on verl's native vLLM engine: vLLM-Omni does not ship
`qwen3_vl` or `qwen3_5` pipelines, and `verl_omni/pipelines/qwen3_vl/` registers
`Qwen3VLForConditionalGeneration` for FSDP2 training.

Both student and teacher explicitly pass `enable_thinking=true`, so both operate in the
same thinking regime with `<think>\n` pre-filled at the start of the assistant turn. Keep
`bpm.teacher_generation_suffix` at its default `""`; BPM's seam normalization handles any
duplicate opening `<think>` and preserves `<think>\n` on clipped thinking responses when
the student prompt opened `<think>`.

On Ascend NPU use the `_npu` launcher: it defaults to 8 NPUs (4 student + 4 teacher),
sets `trainer.device=npu`, adds the vllm-ascend settings (`VLLM_ASCEND_ENABLE_NZ=0`,
`weight_nz_mode=0`, piecewise graphs), and sets `actor_rollout_ref.rollout.logprobs_mode=raw_logprobs`
because vllm-ascend's `AscendSampler` does not implement `processed_logprobs`. On a
16-NPU node, override `TRAIN_GPUS=8 TEACHER_GPUS=8` (two TP=4 teacher replicas).

[MMMU-Pro](https://huggingface.co/datasets/MMMU/MMMU_Pro) publishes a `test` split
(1,730 rows in `standard (10 options)`). The converter holds out a subject-stratified
validation split (`--val_ratio 0.1`, `--seed 42`) and aligns up to 7 inline images per
problem (`<image 1>`..`<image 7>` -> `<image>`). This split is for the training example;
training on rows from `test` makes those rows unsuitable for benchmark reporting.

Run from the repository root in the installed GPU or Ascend environment. Data conversion
uses `datasets` and `pyarrow`. Training uses `qwen-vl-utils`, a vLLM build with Qwen3-VL
and Qwen3.5 support, and the Qwen3.5 Gated-DeltaNet kernels (`flash-linear-attention` and
`causal-conv1d` on GPU, or the matching vllm-ascend stack on NPU).

```bash
python examples/bpm_trainer/data_process/mmmu_pro.py --local_save_dir ~/data/mmmu_pro

# GPU, 4 student devices + 4 teacher devices by default.
bash examples/bpm_trainer/qwen3_vl/run_qwen3_vl_2b_thinking_bpm_lora_mmmu_pro_qwen3_5_27b.sh

# Ascend NPU, 4 student devices + 4 teacher devices (8 NPUs total) by default.
bash examples/bpm_trainer/qwen3_vl/run_qwen3_vl_2b_thinking_bpm_lora_mmmu_pro_qwen3_5_27b_npu.sh
```

Use `--local_dataset_path` with a local `MMMU/MMMU_Pro` snapshot, and `--subset` to switch
between `"standard (10 options)"` (default), `"standard (4 options)"`, and `"vision"`.

`STUDENT_PATH` / `TEACHER_PATH` default to the Hugging Face Hub IDs
`Qwen/Qwen3-VL-2B-Thinking` and `Qwen/Qwen3.5-27B`; both accept a local checkpoint
directory instead.

Environment overrides:

| Variable | Default | Meaning |
| --- | --- | --- |
| `STUDENT_PATH` | `Qwen/Qwen3-VL-2B-Thinking` | Student checkpoint: Hub ID or local dir. |
| `TEACHER_PATH` | `Qwen/Qwen3.5-27B` | Teacher checkpoint: Hub ID or local dir; its tokenizer, processor and chat template are read from it. |
| `TRAIN_FILE` | `~/data/mmmu_pro/train.parquet` | Training parquet (single file, quoted glob, or Hydra list). |
| `VAL_FILE` | `~/data/mmmu_pro/val.parquet` | Validation parquet; same forms as `TRAIN_FILE`. |
| `TRAIN_GPUS` / `STUDENT_TP` | `4` / `1` | Student device count and rollout TP (same 4 / 1 default on NPU). |
| `TEACHER_GPUS` / `TEACHER_TP` | `4` / `4` | Teacher device count and vLLM TP (override `TEACHER_TP=2` on 80 GB GPUs for 2 replicas). |
| `TOPK` | `128` | Teacher top-k log-probs per position; wider top-k reduces tail mass (`bpm_q_other`) and `STOP_BRIDGE` drops. |
| `BETA` | `0.5` | `bpm.beta`; `0.5` is symmetric JSD, `0.0` is forward KL, `1.0` is skew reverse KL. |
| `WHITESPACE_MASK` | `indentation` | `bpm.whitespace_mask`; `indentation` keeps the lone-space rows Qwen tokenizers emit before numbers (`all` reproduces the paper's code mask). |
| `MAX_PROMPT_LEN` | `8192` | Maximum prompt length (headroom for multi-image MMMU-Pro questions and 10 options). |
| `MAX_RESPONSE_LEN` | `8192` | Maximum student response length. |
| `TEACHER_MAX_MODEL_LEN` | `32768` | Teacher context; leaves headroom for the teacher's tokenization and image expansion. |

Any Hydra override passed on the command line comes last and wins. To anchor response
length with task rewards alongside BPM, pass `distillation.distillation_loss.use_task_rewards=true`
together with `actor_rollout_ref.rollout.n=4` (or larger, since GRPO needs group size >= 2).

The two tokenizers are both byte-level BPE with distinct vocabularies: Qwen3-VL has
151,643 base BPE tokens while Qwen3.5 has 248,044, so BPM's byte-prefix mapping aligns
their distributions across the differing segmentations.

## Validation

- CPU: `tests/trainer/omni/bpm/test_bpm_recipe_on_cpu.py` composes the GPU and NPU launchers'
  overrides and checks the teacher, student, thinking kwargs, loss, and agent-loop wiring.
- CPU: `tests/pipelines/test_qwen3_vl_thinker_adapter_on_cpu.py` checks the Qwen3-VL training
  adapter registration, tokenizer/processor chat templates, and M-RoPE bindings.
- CPU: `tests/utils/test_mmmu_pro_data_on_cpu.py` checks MMMU-Pro option parsing, multi-image
  placeholder alignment, and stratified train/val splitting.
- Smoke on 3 devices with a tiny random student and a tiny random Qwen3.5-MoE teacher:
  `tests/special_e2e/run_bpm_qwen3_omni_thinker_lora_smoke.sh` (GPU) and
  `run_bpm_qwen3_omni_thinker_lora_npu_smoke.sh` (Ascend NPU).
- The full-size recipe has not been run yet.
