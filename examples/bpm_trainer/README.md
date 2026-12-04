# Cross-Tokenizer On-Policy Distillation (BPM) Recipes

Last updated: 12/04/2026

Recipes for [BPM](https://github.com/verl-project/verl-omni/blob/main/docs/algo/bpm.md): on-policy distillation from a teacher whose
tokenizer differs from the student's. The student samples its own responses; the teacher
scores them after re-rendering the prompt in its own chat template, and its next-token
distribution is mapped onto the student vocabulary by byte-prefix marginalization.

| Recipe | Student / teacher | Platform | Launcher |
| --- | --- | --- | --- |
| MMK12 LoRA, pure distillation | Qwen3.5-0.8B / Qwen3-VL-32B-Thinking | GPU | [run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking.sh](https://github.com/verl-project/verl-omni/blob/main/examples/bpm_trainer/qwen3_5/run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking.sh) |
| MMK12 LoRA, pure distillation | same | Ascend NPU | [run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking_npu.sh](https://github.com/verl-project/verl-omni/blob/main/examples/bpm_trainer/qwen3_5/run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking_npu.sh) |
| VisuLogic LoRA, GRPO + BPM | Qwen3.5-4B / Qwen3-VL-32B-Thinking | GPU | [GPU launcher](qwen3_5/run_qwen3_5_4b_bpm_lora_visulogic_qwen3_vl_32b_thinking.sh) |
| VisuLogic LoRA, GRPO + BPM | same | Ascend NPU | [NPU launcher](qwen3_5/run_qwen3_5_4b_bpm_lora_visulogic_qwen3_vl_32b_thinking_npu.sh) |

## Qwen3.5-4B from Qwen3-VL-32B-Thinking on VisuLogic

These launchers reuse the MMK12 BPM recipe below, replacing the student, data and
reward. They combine GRPO task rewards (`rollout.n=4`, `use_task_rewards=true`)
with a supervised BPM loss (`use_policy_gradient=false`, `distillation_loss_coef=1.0`).
Here `use_policy_gradient` controls how the **distillation** term is applied; task
rewards still drive the GRPO policy loss. Both models use native vLLM with thinking
enabled. The teacher scores the student's sampled responses; it does not generate
reference solutions. BPM handles the models' different tokenizers.

Use the official [VisuLogic-Train](https://huggingface.co/datasets/VisuLogic/VisuLogic-Train)
release (Apache-2.0). Download one annotation format and the images:

```bash
hf download VisuLogic/VisuLogic-Train \
    visulogic_train_qwen.jsonl images.zip \
    --repo-type dataset --local-dir ~/data/visulogic_raw

python examples/bpm_trainer/data_process/visulogic.py \
    --local_dataset_path ~/data/visulogic_raw \
    --local_save_dir ~/data/visulogic --val_size 256 --seed 42
```

The converter reads `images.zip` directly (or an extracted `images/` directory),
checks image decoding and rejects duplicate IDs. Rephrased questions with identical
image bytes and the same answer are deduplicated before splitting; conflicting
answers fail conversion. The converter writes self-contained image-byte parquet files
and `split_manifest.json` with the annotation checksum, retained IDs and dropped IDs.
The checked release has 4,296 rows but only 3,235 unique images, giving 2,979 training
and 256 validation rows with the defaults. No source chat messages
or reference solutions are included in prompts. The separate 1,000-question
[VisuLogic benchmark](https://huggingface.co/datasets/VisuLogic/VisuLogic) is not used
for training or validation; reserve it for final evaluation.

The task scorer accepts exactly one final `<answer>A</answer>` (A-D), ignores the
thinking section and gives binary correctness reward. Missing, ambiguous or invalid
answers earn zero; correct formatting alone earns zero. This scorer needs no
`math-verify` or external judge. `accuracy` and `valid_answer` are logged separately.

Run from the repository root in the installed GPU or Ascend environment. Additional
runtime dependencies are `qwen-vl-utils` and the Qwen3.5 Gated-DeltaNet kernels
(`flash-linear-attention` and `causal-conv1d` on GPU; use the corresponding Ascend
stack on NPU). Data conversion needs `datasets`, `pyarrow` and Pillow.

```bash
# GPU: 4 student GPUs + 4 teacher GPUs on one node.
bash examples/bpm_trainer/qwen3_5/run_qwen3_5_4b_bpm_lora_visulogic_qwen3_vl_32b_thinking.sh

# Ascend: defaults to 8 student NPUs + 8 teacher NPUs on one node.
# For an 8-NPU node, explicitly allocate 4 + 4.
TRAIN_GPUS=4 TEACHER_GPUS=4 \
    bash examples/bpm_trainer/qwen3_5/run_qwen3_5_4b_bpm_lora_visulogic_qwen3_vl_32b_thinking_npu.sh
```

`STUDENT_PATH` defaults to `Qwen/Qwen3.5-4B`, `TEACHER_PATH` to
`Qwen/Qwen3-VL-32B-Thinking`, and `TRAIN_FILE` / `VAL_FILE` to
`~/data/visulogic/{train,val}.parquet`. Local checkpoints and all environment knobs
listed below are supported. Validation runs before training. Checkpoints use the
VisuLogic experiment name rather than the MMK12 experiment directory. The resource
layouts are starting configurations, not verified memory requirements for these
full-size models; adjust batch sizes, sequence lengths and parallelism for your hardware.

Command-line Hydra overrides come last. For a short first run, append:

```bash
    data.train_batch_size=8 actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    trainer.total_training_steps=1 trainer.save_freq=-1 \
    trainer.logger='["console"]'
```

To run pure BPM instead, append
`distillation.distillation_loss.use_task_rewards=false actor_rollout_ref.rollout.n=1`.
To change the teacher/task balance, set
`distillation.distillation_loss.distillation_loss_coef=<weight>`.

CPU coverage checks parquet/image round trips, split isolation, answer leakage,
reward parsing and both launchers' Hydra composition. Full-model GPU/NPU training
and convergence remain unvalidated.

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

- CPU: `tests/trainer/omni/bpm/test_bpm_recipe_on_cpu.py` composes both launchers'
  overrides and checks the teacher, student, thinking kwargs, loss, and agent-loop wiring.
- Smoke on 3 devices with a tiny random student and a tiny random Qwen3.5-MoE teacher:
  `tests/special_e2e/run_bpm_qwen3_omni_thinker_lora_smoke.sh` (GPU) and
  `run_bpm_qwen3_omni_thinker_lora_npu_smoke.sh` (Ascend NPU).
- The full-size recipe has not been run yet.
