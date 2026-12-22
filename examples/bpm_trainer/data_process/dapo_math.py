# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Convert DAPO-Math-17k (train) and MATH-500 + AIME 2026 (val) to verl RL parquet files."""

import argparse
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset

DEFAULT_TRAIN_DATASET = "BytedTsinghua-SIA/DAPO-Math-17k"
DEFAULT_MATH500_DATASET = "HuggingFaceH4/MATH-500"
DEFAULT_AIME26_DATASET = "MathArena/aime_2026"
TRAIN_DATA_SOURCE = "math_dapo"
MATH500_DATA_SOURCE = "HuggingFaceH4/MATH-500"
AIME26_DATA_SOURCE = "aime26"

# Both Qwen3.5 and Qwen3/GLM-Z1 pre-fill <think>\n via their chat templates, so the
# instruction asks for step-by-step reasoning and a boxed final answer without adding
# a duplicate <think> prompt instruction.
MATH_BOXED_INSTRUCTION = "Let's think step by step and output the final answer within \\boxed{}."


def _last_boxed_content(text: str) -> str | None:
    """Return the content of the last ``\\boxed{...}`` expression, or ``None``."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    depth = 0
    for pos in range(idx + len("\\boxed{"), len(text)):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return text[idx + len("\\boxed{") : pos].strip()
            depth -= 1
    return None


def _stringify_subject(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list | tuple):
        return ", ".join(str(item).strip() for item in value if str(item).strip())
    return str(value).strip()


def extract_prompt_text(example: dict[str, Any]) -> str:
    """Extract the user prompt text from a DAPO-Math row in chat-list or string form."""
    raw_prompt = example.get("prompt")
    if isinstance(raw_prompt, list) and raw_prompt:
        user_parts = [
            str(msg.get("content", "")).strip()
            for msg in raw_prompt
            if isinstance(msg, dict) and msg.get("role") == "user" and str(msg.get("content", "")).strip()
        ]
        if user_parts:
            return "\n\n".join(user_parts)
        first = raw_prompt[0]
        if isinstance(first, dict) and str(first.get("content", "")).strip():
            return str(first["content"]).strip()
    elif isinstance(raw_prompt, str) and raw_prompt.strip():
        return raw_prompt.strip()

    for key in ("problem", "Problem", "question"):
        problem = str(example.get(key) or "").strip()
        if problem:
            return problem
    raise ValueError("Row is missing a non-empty prompt, problem, or question field.")


def extract_ground_truth(example: dict[str, Any]) -> str:
    """Extract the rule-verifier ground-truth answer string from a math row."""
    reward_model = example.get("reward_model")
    if isinstance(reward_model, dict):
        raw_gt = reward_model.get("ground_truth")
        gt = "" if raw_gt is None else str(raw_gt).strip()
        if gt:
            return gt

    for key in ("answer", "Answer", "ground_truth", "solution", "Solution"):
        raw_val = example.get(key)
        raw = "" if raw_val is None else str(raw_val).strip()
        if not raw:
            continue
        if key in ("solution", "Solution"):
            boxed = _last_boxed_content(raw)
            if boxed:
                return boxed
        return raw

    raise ValueError("Row is missing a non-empty reward_model.ground_truth, answer, or solution.")


def ensure_answer_instruction(prompt_text: str) -> str:
    """Append the boxed-answer instruction when a plain prompt specifies no answer format."""
    if "Answer:" in prompt_text or "\\boxed" in prompt_text:
        return prompt_text
    return f"{prompt_text}\n\n{MATH_BOXED_INSTRUCTION}"


def convert_dapo_row(example: dict[str, Any], index: int, split: str = "train") -> dict[str, Any]:
    """Convert one DAPO-Math-17k sample to verl's text-only RL schema."""
    content = ensure_answer_instruction(extract_prompt_text(example))
    ground_truth = extract_ground_truth(example)
    raw_extra = example.get("extra_info")
    extra_dict = dict(raw_extra) if isinstance(raw_extra, dict) else {}
    return {
        "data_source": TRAIN_DATA_SOURCE,
        "prompt": [{"role": "user", "content": content}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": {
            "split": split,
            "index": index,
            "id": str(extra_dict.get("index", index)),
            "subject": str(example.get("data_source") or TRAIN_DATA_SOURCE),
            "level": "",
        },
    }


def _convert_eval_row(
    example: dict[str, Any],
    index: int,
    *,
    data_source: str,
    split: str,
    dataset_label: str,
) -> dict[str, Any]:
    """Convert one MATH-500 or AIME row using a shared schema for ``concatenate_datasets``."""
    problem = str(example.get("problem") or example.get("Problem") or "").strip()
    if not problem:
        raise ValueError(f"{dataset_label} row {index} needs a non-empty problem.")
    answer = extract_ground_truth(example)
    content = f"{problem}\n\n{MATH_BOXED_INSTRUCTION}"
    sample_id = example.get("unique_id")
    if sample_id is None or str(sample_id).strip() == "":
        sample_id = example.get("problem_idx")
    if sample_id is None or str(sample_id).strip() == "":
        sample_id = example.get("ID")
    if sample_id is None or str(sample_id).strip() == "":
        sample_id = f"{split}_{index}"
    subject = _stringify_subject(example.get("subject") or example.get("problem_type"))
    level_val = example.get("level")
    level = "" if level_val is None else str(level_val).strip()
    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": content}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {
            "split": split,
            "index": index,
            "id": str(sample_id),
            "subject": subject,
            "level": level,
        },
    }


def convert_math500_row(example: dict[str, Any], index: int, split: str = "val") -> dict[str, Any]:
    """Convert one MATH-500 sample to verl's text-only RL schema."""
    return _convert_eval_row(
        example,
        index,
        data_source=MATH500_DATA_SOURCE,
        split=split,
        dataset_label="MATH-500",
    )


def convert_aime26_row(example: dict[str, Any], index: int, split: str = "val") -> dict[str, Any]:
    """Convert one AIME 2026 sample to verl's text-only RL schema."""
    return _convert_eval_row(
        example,
        index,
        data_source=AIME26_DATA_SOURCE,
        split=split,
        dataset_label="AIME-2026",
    )


def deduplicate_train_indices(dataset: Dataset) -> list[int]:
    """Return first-seen row indices with unique prompt texts.

    The upstream ``BytedTsinghua-SIA/DAPO-Math-17k`` release repeats its ~17k unique
    prompts roughly 100x (~1.79M rows); deduplicating keeps one training row per problem.
    """
    seen: set[str] = set()
    kept: list[int] = []
    for idx, row in enumerate(dataset):
        key = extract_prompt_text(row)
        if key in seen:
            continue
        seen.add(key)
        kept.append(idx)
    return kept


def convert_datasets(
    train_dataset: Dataset,
    math500_dataset: Dataset,
    aime26_dataset: Dataset,
    output_dir: Path,
    *,
    deduplicate: bool = True,
    max_train_samples: int | None = None,
    aime_repeat: int = 1,
) -> tuple[Dataset, Dataset, Dataset]:
    """Convert DAPO-Math train and MATH-500 + AIME 2026 val splits and write parquet files."""
    if max_train_samples is not None and max_train_samples <= 0:
        raise ValueError(f"max_train_samples must be positive, got {max_train_samples}.")
    if aime_repeat <= 0:
        raise ValueError(f"aime_repeat must be positive, got {aime_repeat}.")

    if deduplicate:
        kept = deduplicate_train_indices(train_dataset)
        train_dataset = train_dataset.select(kept)
    if max_train_samples is not None:
        train_dataset = train_dataset.select(range(min(max_train_samples, len(train_dataset))))

    if aime_repeat > 1:
        aime26_dataset = aime26_dataset.select(list(range(len(aime26_dataset))) * aime_repeat)

    train_out = train_dataset.map(
        convert_dapo_row,
        with_indices=True,
        fn_kwargs={"split": "train"},
        remove_columns=train_dataset.column_names,
    )
    math500_out = math500_dataset.map(
        convert_math500_row,
        with_indices=True,
        fn_kwargs={"split": "val"},
        remove_columns=math500_dataset.column_names,
    )
    aime26_out = aime26_dataset.map(
        convert_aime26_row,
        with_indices=True,
        fn_kwargs={"split": "val"},
        remove_columns=aime26_dataset.column_names,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, split_ds in (("train", train_out), ("math500", math500_out), ("aime26", aime26_out)):
        output = output_dir / f"{name}.parquet"
        split_ds.to_parquet(output)
        print(f"[{name}] wrote {len(split_ds)} rows to {output}")
    return train_out, math500_out, aime26_out


def _load_split(source: str, preferred_split: str) -> Dataset:
    path = Path(source).expanduser()
    if path.is_file() and path.suffix == ".parquet":
        loaded = load_dataset("parquet", data_files={preferred_split: str(path)})
        return loaded[preferred_split]
    loaded = load_dataset(str(path) if path.exists() else source)
    if isinstance(loaded, DatasetDict):
        split_name = preferred_split if preferred_split in loaded else next(iter(loaded))
        return loaded[split_name]
    return loaded


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train_dataset",
        default=DEFAULT_TRAIN_DATASET,
        help="Hugging Face dataset ID for training prompts.",
    )
    parser.add_argument(
        "--train_local_path",
        type=Path,
        help="Optional local snapshot directory or parquet file for the training split.",
    )
    parser.add_argument(
        "--math500_dataset",
        default=DEFAULT_MATH500_DATASET,
        help="Hugging Face dataset ID for MATH-500 validation.",
    )
    parser.add_argument(
        "--math500_local_path",
        type=Path,
        help="Optional local snapshot directory or parquet file for MATH-500.",
    )
    parser.add_argument(
        "--aime26_dataset",
        default=DEFAULT_AIME26_DATASET,
        help="Hugging Face dataset ID for AIME 2026 validation.",
    )
    parser.add_argument(
        "--aime26_local_path",
        type=Path,
        help="Optional local snapshot directory or parquet file for AIME 2026.",
    )
    parser.add_argument(
        "--aime_repeat",
        type=int,
        default=1,
        help="Repeat AIME 2026 rows to lower validation variance when val_kwargs.n=1 (e.g. 8 for avg@8).",
    )
    parser.add_argument(
        "--no_deduplicate",
        action="store_true",
        help="Keep duplicate prompts from the raw training dataset.",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="Optional cap on the number of training rows written after deduplication.",
    )
    parser.add_argument("--local_save_dir", type=Path, default=Path.home() / "data/dapo_math")
    args = parser.parse_args()

    train_source = str(args.train_local_path.expanduser()) if args.train_local_path else args.train_dataset
    math500_source = str(args.math500_local_path.expanduser()) if args.math500_local_path else args.math500_dataset
    aime26_source = str(args.aime26_local_path.expanduser()) if args.aime26_local_path else args.aime26_dataset
    convert_datasets(
        _load_split(train_source, "train"),
        _load_split(math500_source, "test"),
        _load_split(aime26_source, "train"),
        args.local_save_dir.expanduser(),
        deduplicate=not args.no_deduplicate,
        max_train_samples=args.max_train_samples,
        aime_repeat=args.aime_repeat,
    )
