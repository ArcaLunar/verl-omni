# Cross-Tokenizer On-Policy Distillation (BPM) Recipes

Last updated: 12/14/2026

Recipes for [BPM](https://github.com/verl-project/verl-omni/blob/main/docs/algo/bpm.md): on-policy distillation from a teacher whose
tokenizer differs from the student's. The student samples its own responses; the teacher
scores them after re-rendering the prompt in its own chat template, and its next-token
distribution is mapped onto the student vocabulary by byte-prefix marginalization.

| Recipe | Student / teacher | Platform | Launcher |
| --- | --- | --- | --- |
| MMK12 LoRA, pure distillation | Qwen3.5-0.8B / Qwen3-VL-32B-Thinking | GPU | [run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking.sh](https://github.com/verl-project/verl-omni/blob/main/examples/bpm_trainer/qwen3_5/run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking.sh) |
| MMK12 LoRA, pure distillation | same | Ascend NPU | [run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking_npu.sh](https://github.com/verl-project/verl-omni/blob/main/examples/bpm_trainer/qwen3_5/run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking_npu.sh) |
| MathVision LoRA, GRPO + BPM | R1-OneVision-7B / Qwen3.5-9B | GPU | [GPU launcher](r1_onevision/run_r1_onevision_7b_bpm_lora_mathvision_qwen3_5_9b.sh) |
| MathVision LoRA, GRPO + BPM | same | Ascend NPU | [NPU launcher](r1_onevision/run_r1_onevision_7b_bpm_lora_mathvision_qwen3_5_9b_npu.sh) |

## R1-OneVision-7B from Qwen3.5-9B on MathVision

The LoRA student generates four responses per problem. GRPO uses the existing math
scorer for option letters and mathematical answers, with format reward set to zero.
BPM uses a supervised distillation loss with coefficient 1.0. Both roles use native
vLLM.

[R1-OneVision-7B's Qwen2.5-VL chat template](https://huggingface.co/Fancy-MLLM/R1-Onevision-7B/blob/main/chat_template.json)
ends at the assistant header. The dataset prompt asks the student to reason step by
step inside `<think></think>` and put its boxed answer in `<answer></answer>`.
The [Qwen3.5-9B teacher](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/chat_template.jinja)
explicitly receives `enable_thinking=true` and pre-fills `<think>\n` when re-rendering
the prompt for scoring. BPM removes a duplicate opening tag at the prompt/response
boundary if the student generates one.

[MathVision](https://huggingface.co/datasets/MathLLMs/MathVision) publishes `test`
and its `testmini` subset. The converter uses `testmini` for validation and the
remaining `test` IDs for training. This split is for the training example. Training
on the full-test complement makes the full test set unsuitable for benchmark reporting.
The parquet files embed the original images and keep answers in reward metadata.

Run from the repository root in the installed GPU or Ascend environment. Data
conversion uses `datasets` and `pyarrow`. Training uses `math-verify`,
`qwen-vl-utils` and a vLLM build with Qwen3.5 support. Use the Qwen3.5
Gated-DeltaNet kernels for your platform, including `flash-linear-attention`
and `causal-conv1d` on GPU or the corresponding vLLM-Ascend stack on NPU.

```bash
python examples/bpm_trainer/data_process/mathvision.py

# GPU, 4 student devices + 4 teacher devices by default.
bash examples/bpm_trainer/r1_onevision/run_r1_onevision_7b_bpm_lora_mathvision_qwen3_5_9b.sh

# Ascend NPU, 8 student devices + 8 teacher devices by default.
bash examples/bpm_trainer/r1_onevision/run_r1_onevision_7b_bpm_lora_mathvision_qwen3_5_9b_npu.sh
```

Use `--local_dataset_path` with a local MathVision dataset snapshot. The launchers
default to `~/data/mathvision/{train,val}.parquet`, `Fancy-MLLM/R1-Onevision-7B`
and `Qwen/Qwen3.5-9B`. Set `TRAIN_FILE`, `VAL_FILE`, `STUDENT_PATH` and
`TEACHER_PATH` to override them. Set `TRAIN_GPUS=4 TEACHER_GPUS=4` for an 8-NPU
node. The student rollout defaults to TP=1 and the teacher to TP=2.
Hydra overrides passed as arguments take precedence over recipe defaults.

## Qwen3.5-0.8B from Qwen3-VL-32B-Thinking on MMK12

The loss is the BPM target alone (`use_task_rewards=false`); the MMK12 reward is computed
for logging only. Rollouts sample one response per prompt at temperature 1.0, as in the
paper.

Layout on one 8-GPU node: student rollout and actor on `TRAIN_GPUS=4` (`STUDENT_TP=1`,
four rollout replicas and FSDP2 across all 4 GPUs), teacher on `TEACHER_GPUS=4` as two
vLLM replicas at `TEACHER_TP=2`. Both roles run on verl's native vLLM engine: vLLM-Omni
does not ship a `qwen3_5` pipeline, and `Qwen3-VL-32B-Thinking` is outside verl-omni's
omni model registry.

Both student and teacher explicitly pass `enable_thinking=true`, so both operate in the
same thinking regime with `<think>\n` pre-filled at the start of the assistant turn. Keep
`bpm.teacher_generation_suffix` at its default `""`; BPM's seam normalization handles any
duplicate opening `<think>` and preserves `<think>\n` on clipped thinking responses when
the student prompt opened `<think>`.

On Ascend NPU (910C, 16 NPUs per node) use the `_npu` launcher: it defaults to 8 NPUs for
the student and 8 for the teacher (four TP=2 replicas on vllm-ascend), adds the
vllm-ascend settings (`VLLM_ASCEND_ENABLE_NZ=0`, `weight_nz_mode=0`, piecewise graphs),
and sets `actor_rollout_ref.rollout.logprobs_mode=raw_logprobs` because vllm-ascend's
`AscendSampler` does not implement `processed_logprobs`.

Data preparation and dependencies follow the
[MMK12 GSPO recipe](https://github.com/verl-project/verl-omni/blob/main/examples/gspo_trainer/README.md).
The converter reads every raw `train-*.parquet` / `test-*.parquet` shard and writes one
`train.parquet` and one `test.parquet`, which `TRAIN_FILE` / `VAL_FILE` default to:

```bash
pip install math-verify qwen-vl-utils
python examples/gspo_trainer/data_process/mmk12.py \
    --local_dataset_path <path_to_raw_mmk12> --local_save_dir ~/data/mmk12 \
    --prompt_style thinking

bash examples/bpm_trainer/qwen3_5/run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking.sh
```

Passing `--prompt_style thinking` omits the instruct prompt's `"start with <think>"`
clause (which conflicts with Qwen3.5 and Qwen3-VL-Thinking's pre-filled `<think>\n`)
while keeping `<answer>\boxed{...}</answer>` for `mmk12_reward`.

The raw shards themselves are not usable as `TRAIN_FILE` / `VAL_FILE`: they still carry
the `id / question / answer / subject / image` schema, which lacks the `prompt` and
`reward_model` columns the RL dataset reads.

`STUDENT_PATH` / `TEACHER_PATH` default to the Hugging Face Hub IDs `Qwen/Qwen3.5-0.8B`
and `Qwen/Qwen3-VL-32B-Thinking`; both accept a local checkpoint directory instead.

Environment overrides:

| Variable | Default | Meaning |
| --- | --- | --- |
| `STUDENT_PATH` | `Qwen/Qwen3.5-0.8B` | Student checkpoint: Hub ID or local dir. |
| `TEACHER_PATH` | `Qwen/Qwen3-VL-32B-Thinking` | Teacher checkpoint: Hub ID or local dir; its tokenizer, processor and chat template are read from it. |
| `TRAIN_FILE` | `~/data/mmk12/train.parquet` | Training parquet (single file, quoted glob, or Hydra list). |
| `VAL_FILE` | `~/data/mmk12/test.parquet` | Validation parquet; same forms as `TRAIN_FILE`. |
| `TRAIN_GPUS` / `STUDENT_TP` | `4` / `1` | Student GPU count and rollout TP (`8` / `1` on NPU). |
| `TEACHER_GPUS` / `TEACHER_TP` | `4` / `2` | Teacher GPU count and vLLM TP (`8` / `2` on NPU). |
| `TOPK` | `128` | Teacher top-k log-probs per position; wider top-k reduces tail mass (`bpm_q_other`) and `STOP_BRIDGE` drops. |
| `BETA` | `0.5` | `bpm.beta`; `0.5` is symmetric JSD (reduces FKL mode-covering PPL/length drift on 0.8B), `0.0` is forward KL, `1.0` is skew reverse KL. |
| `WHITESPACE_MASK` | `indentation` | `bpm.whitespace_mask`; `indentation` keeps the lone-space rows Qwen tokenizers emit before numbers on math text (`all` reproduces the paper's code mask). |
| `TEACHER_MAX_MODEL_LEN` | `32768` | Teacher context; leaves headroom for the teacher's tokenization and image expansion. |

Any Hydra override passed on the command line comes last and wins. To anchor response
length with task rewards alongside BPM, pass `distillation.distillation_loss.use_task_rewards=true`
together with `actor_rollout_ref.rollout.n=4` (or larger, since GRPO needs group size >= 2).

The two tokenizers are both byte-level BPE with distinct vocabularies: Qwen3.5 has
248,044 base BPE tokens while Qwen3-VL has 151,643, so BPM's byte-prefix mapping aligns
their distributions across the differing segmentations.

## Validation

- CPU: `tests/trainer/omni/bpm/test_bpm_recipe_on_cpu.py` composes the GPU and NPU launchers'
  overrides and checks the teacher, student, thinking kwargs, loss, and agent-loop wiring.
- Smoke on 3 devices with a tiny random student and a tiny random Qwen3.5-MoE teacher:
  `tests/special_e2e/run_bpm_qwen3_omni_thinker_lora_smoke.sh` (GPU) and
  `run_bpm_qwen3_omni_thinker_lora_npu_smoke.sh` (Ascend NPU).
- The full-size recipe has not been run yet.
