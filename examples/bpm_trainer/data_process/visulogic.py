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
"""Convert official VisuLogic-Train annotations and images to verl RL parquet.

Download visulogic_train_qwen.jsonl and images.zip from
https://huggingface.co/datasets/VisuLogic/VisuLogic-Train. An extracted images/
directory is also accepted. Only id, question and answer are read from annotations;
the source chat messages and reference solutions never enter the model prompt.
"""

import argparse
import hashlib
import io
import json
import random
import re
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

from datasets import Dataset
from PIL import Image

INSTRUCTION = (
    "Solve the visual reasoning problem step by step. "
    "Give exactly one final option letter A, B, C, or D inside <answer></answer> tags, "
    "for example <answer>B</answer>."
)


def convert_dataset(local_dataset_path: Path, local_save_dir: Path, val_size: int = 256, seed: int = 42) -> None:
    """Write deterministic train/val splits with inline, verified image bytes.

    Args:
        local_dataset_path: Directory containing the official JSONL and images.zip or images/.
        local_save_dir: Destination for train.parquet, val.parquet and split_manifest.json.
        val_size: Number of held-out training examples; the official benchmark is not used.
        seed: Seed for the shuffled split.
    """
    annotations = local_dataset_path / "visulogic_train_qwen.jsonl"
    with annotations.open() as source:
        examples = [json.loads(line) for line in source if line.strip()]
    if not 0 < val_size < len(examples):
        raise ValueError(f"val_size must be between 1 and {len(examples) - 1}, got {val_size}.")

    rows = []
    seen_ids = set()
    seen_images = {}
    dropped_duplicate_ids = []
    with ExitStack() as stack:
        image_dir = local_dataset_path / "images"
        archive = None if image_dir.is_dir() else stack.enter_context(ZipFile(local_dataset_path / "images.zip"))
        for example in examples:
            sample_id = str(example["id"])
            question = example["question"].strip()
            answer = example["answer"].strip().upper()
            if not re.fullmatch(r"[0-9]+", sample_id) or sample_id in seen_ids:
                raise ValueError(f"Invalid or duplicate VisuLogic id: {sample_id!r}.")
            if not question or answer not in {"A", "B", "C", "D"}:
                raise ValueError(f"Invalid question or answer for VisuLogic id {sample_id}.")
            seen_ids.add(sample_id)
            image_name = f"images/{sample_id}.png"
            image_bytes = (
                archive.read(image_name) if archive is not None else (local_dataset_path / image_name).read_bytes()
            )
            with Image.open(io.BytesIO(image_bytes)) as image:
                image.verify()
            image_hash = hashlib.sha256(image_bytes).hexdigest()
            if image_hash in seen_images:
                if seen_images[image_hash] != answer:
                    raise ValueError(f"Conflicting answers for duplicate image at id {sample_id}.")
                dropped_duplicate_ids.append(sample_id)
                continue
            seen_images[image_hash] = answer
            rows.append(
                {
                    "data_source": "visulogic",
                    "prompt": [{"role": "user", "content": f"<image>\n{INSTRUCTION}\n\n{question}"}],
                    "images": [{"bytes": image_bytes}],
                    "ability": "visual_reasoning",
                    "reward_model": {"style": "rule", "ground_truth": answer},
                    "extra_info": {"id": sample_id, "image_sha256": image_hash},
                }
            )

    if val_size >= len(rows):
        raise ValueError(f"val_size must be smaller than the {len(rows)} unique images, got {val_size}.")
    random.Random(seed).shuffle(rows)
    splits = {"train": rows[val_size:], "val": rows[:val_size]}
    local_save_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": "VisuLogic/VisuLogic-Train",
        "annotation_sha256": hashlib.sha256(annotations.read_bytes()).hexdigest(),
        "input_rows": len(examples),
        "dropped_duplicate_ids": dropped_duplicate_ids,
        "seed": seed,
        "splits": {},
    }
    print(f"Read {len(examples)} rows; removed {len(dropped_duplicate_ids)} duplicate images.")
    for split, split_rows in splits.items():
        for index, row in enumerate(split_rows):
            row["extra_info"].update(split=split, index=index)
        output = local_save_dir / f"{split}.parquet"
        Dataset.from_list(split_rows).to_parquet(str(output))
        manifest["splits"][split] = [row["extra_info"]["id"] for row in split_rows]
        print(f"[{split}] wrote {len(split_rows)} examples to {output}")
    (local_save_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local_dataset_path", type=Path, required=True)
    parser.add_argument("--local_save_dir", type=Path, default=Path.home() / "data/visulogic")
    parser.add_argument("--val_size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    convert_dataset(args.local_dataset_path.expanduser(), args.local_save_dir.expanduser(), args.val_size, args.seed)
