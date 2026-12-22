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
"""Convert MMMU-Pro to verl RL parquet with a stratified train/val holdout."""

import argparse
import ast
import json
import random
import re
import string
from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import Dataset, Image, load_dataset

DATASET_ID = "MMMU/MMMU_Pro"
DEFAULT_SUBSET = "standard (10 options)"
SUPPORTED_SUBSETS = ("standard (10 options)", "standard (4 options)", "vision")
IMAGE_COLUMNS = ("image", *(f"image_{i}" for i in range(1, 8)))
IMAGE_REFERENCE = re.compile(r"<image\s*(\d+)>")

# Both Qwen3-VL-Thinking and Qwen3.5 pre-fill <think>\n via their chat templates, so the
# instruction asks for step-by-step reasoning and a bare letter inside <answer></answer>
# without asking for a duplicate opening <think> tag or embedding a literal example tag.
STANDARD_INSTRUCTION = (
    "Solve the multiple-choice question step by step. "
    "Put only the letter of the correct option inside <answer></answer> tags."
)
VISION_INSTRUCTION = (
    "Solve the multiple-choice question shown in the image step by step. "
    "Put only the letter of the correct option inside <answer></answer> tags."
)


def parse_options(raw_options: Any) -> list[str]:
    """Parse MMMU-Pro's option list from a Python-literal string, JSON string, or sequence."""
    if raw_options is None:
        return []
    if isinstance(raw_options, str):
        stripped = raw_options.strip()
        if not stripped:
            return []
        try:
            parsed = ast.literal_eval(stripped)
        except (SyntaxError, ValueError):
            parsed = json.loads(stripped)
    elif isinstance(raw_options, list | tuple):
        parsed = list(raw_options)
    else:
        raise TypeError(f"Unsupported MMMU-Pro options type: {type(raw_options)!r}")
    if not isinstance(parsed, list | tuple):
        raise ValueError(f"MMMU-Pro options must decode to a sequence, got {type(parsed)!r}.")
    return [str(option).strip() for option in parsed]


def extract_images(example: dict[str, Any]) -> dict[int, dict[str, bytes]]:
    """Collect non-empty inline image payloads keyed by 1-based slot index."""
    images: dict[int, dict[str, bytes]] = {}
    single = example.get("image")
    if isinstance(single, dict) and single.get("bytes"):
        images[1] = {"bytes": single["bytes"]}
    elif isinstance(single, bytes | bytearray) and single:
        images[1] = {"bytes": bytes(single)}

    for idx in range(1, 8):
        field = example.get(f"image_{idx}")
        if isinstance(field, dict) and field.get("bytes"):
            images[idx] = {"bytes": field["bytes"]}
        elif isinstance(field, bytes | bytearray) and field:
            images[idx] = {"bytes": bytes(field)}
    return images


def align_image_placeholders(
    text: str,
    available_images: dict[int, dict[str, bytes]],
) -> tuple[str, list[dict[str, bytes]]]:
    """Replace ``<image k>`` tags with sequential ``<image>`` tokens matching the image list 1-to-1."""
    ordered_images: list[dict[str, bytes]] = []
    seen: set[int] = set()

    def _replace(match: re.Match[str]) -> str:
        idx = int(match.group(1))
        if idx in available_images and idx not in seen:
            seen.add(idx)
            ordered_images.append(available_images[idx])
            return "<image>"
        return f"image {idx}"

    normalized = IMAGE_REFERENCE.sub(_replace, text)
    unreferenced = [idx for idx in sorted(available_images) if idx not in seen]
    if unreferenced:
        prefix = "\n".join("<image>" for _ in unreferenced) + "\n"
        normalized = prefix + normalized
        ordered_images = [available_images[idx] for idx in unreferenced] + ordered_images
    return normalized, ordered_images


def convert_row(example: dict[str, Any], index: int, split: str, subset: str) -> dict[str, Any]:
    """Convert one MMMU-Pro sample to verl's multimodal RL schema."""
    sample_id = str(example.get("id") or f"{split}_{index}")
    answer = str(example.get("answer") or "").strip().upper()
    available_images = extract_images(example)
    if not answer or not available_images:
        raise ValueError(f"MMMU-Pro row {sample_id!r} needs a non-empty answer and at least one inline image.")

    raw_options = parse_options(example.get("options"))
    if len(raw_options) > len(string.ascii_uppercase):
        raise ValueError(f"MMMU-Pro row {sample_id!r} has too many options ({len(raw_options)}).")
    options_map = dict(zip(string.ascii_uppercase, raw_options, strict=False))
    if options_map and answer not in options_map:
        raise ValueError(f"MMMU-Pro row {sample_id!r} answer {answer!r} is not in options {sorted(options_map)}.")
    if not options_map and (len(answer) != 1 or answer not in string.ascii_uppercase):
        raise ValueError(f"MMMU-Pro row {sample_id!r} answer must be a single option letter, got {answer!r}.")

    if subset == "vision":
        body = VISION_INSTRUCTION
        if options_map:
            letters = ", ".join(options_map)
            body += f" Valid options: {letters}."
        content, images = align_image_placeholders(body, available_images)
    else:
        question = str(example.get("question") or "").strip()
        if not question:
            raise ValueError(f"MMMU-Pro row {sample_id!r} needs a non-empty question.")
        body = question
        if options_map:
            option_lines = "\n".join(f"{letter}. {option}" for letter, option in options_map.items())
            body = f"{body}\n\n{option_lines}"
        aligned_body, images = align_image_placeholders(body, available_images)
        content = f"{STANDARD_INSTRUCTION}\n\n{aligned_body}"

    return {
        "data_source": "mmmu_pro",
        "prompt": [{"role": "user", "content": content}],
        "images": images,
        "ability": "multimodal_reasoning",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {
            "id": sample_id,
            "split": split,
            "index": index,
            "subset": subset,
            "subject": str(example.get("subject") or ""),
            "options": json.dumps(options_map, ensure_ascii=False),
        },
    }


def stratified_split_indices(subjects: list[str], val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    """Split row indices into disjoint train and validation sets stratified by subject."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}.")
    if len(subjects) < 2:
        raise ValueError(f"Need at least 2 rows to build train and val splits, got {len(subjects)}.")

    rng = random.Random(seed)
    by_subject: dict[str, list[int]] = defaultdict(list)
    for idx, subject in enumerate(subjects):
        by_subject[str(subject or "")].append(idx)

    train_indices: list[int] = []
    val_indices: list[int] = []
    for subject in sorted(by_subject):
        group = list(by_subject[subject])
        rng.shuffle(group)
        if len(group) == 1:
            train_indices.extend(group)
            continue
        val_count = max(1, min(len(group) - 1, round(len(group) * val_ratio)))
        val_indices.extend(group[:val_count])
        train_indices.extend(group[val_count:])

    if not val_indices:
        # Fallback when every subject is a singleton: move a seeded sample to validation.
        rng.shuffle(train_indices)
        val_count = max(1, min(len(train_indices) - 1, round(len(train_indices) * val_ratio)))
        val_indices = train_indices[:val_count]
        train_indices = train_indices[val_count:]

    return sorted(train_indices), sorted(val_indices)


def convert_dataset(
    dataset: Dataset,
    output_dir: Path,
    *,
    subset: str = DEFAULT_SUBSET,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> None:
    """Write stratified train and validation parquet files from MMMU-Pro's test split."""
    if subset not in SUPPORTED_SUBSETS:
        raise ValueError(f"Unsupported MMMU-Pro subset {subset!r}; expected one of {SUPPORTED_SUBSETS}.")

    subjects = list(dataset["subject"]) if "subject" in dataset.column_names else [""] * len(dataset)
    train_indices, val_indices = stratified_split_indices(subjects, val_ratio=val_ratio, seed=seed)

    for col in IMAGE_COLUMNS:
        if col in dataset.column_names:
            dataset = dataset.cast_column(col, Image(decode=False))

    splits = {}
    for split, indices in (("train", train_indices), ("val", val_indices)):
        split_ds = dataset.select(indices)
        splits[split] = split_ds.map(
            convert_row,
            with_indices=True,
            fn_kwargs={"split": split, "subset": subset},
            remove_columns=split_ds.column_names,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, split_ds in splits.items():
        output = output_dir / f"{split}.parquet"
        split_ds.to_parquet(output)
        print(f"[{split}] wrote {len(split_ds)} rows to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local_dataset_path", type=Path, help="Optional local snapshot of MMMU/MMMU_Pro.")
    parser.add_argument(
        "--subset",
        choices=SUPPORTED_SUBSETS,
        default=DEFAULT_SUBSET,
        help="MMMU-Pro configuration to convert.",
    )
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Fraction of rows held out for validation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified train/val splitting.")
    parser.add_argument("--local_save_dir", type=Path, default=Path.home() / "data/mmmu_pro")
    args = parser.parse_args()

    source = str(args.local_dataset_path.expanduser()) if args.local_dataset_path else DATASET_ID
    raw_dataset = load_dataset(source, args.subset)
    split_name = "test" if "test" in raw_dataset else next(iter(raw_dataset))
    convert_dataset(
        raw_dataset[split_name],
        args.local_save_dir.expanduser(),
        subset=args.subset,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
