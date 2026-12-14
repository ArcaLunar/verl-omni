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
"""Convert MathVision to verl RL parquet, holding out testmini from the full test split."""

import argparse
import json
import re
from pathlib import Path
from typing import Any

from datasets import Dataset, Image, load_dataset

DATASET_ID = "MathLLMs/MathVision"
IMAGE_REFERENCE = re.compile(r"<image(\d+)>")
INSTRUCTION = (
    "Solve the problem step by step, enclosing your reasoning in <think></think> tags. "
    "Put your final answer in \\boxed{} inside <answer></answer> tags."
)


def _convert_row(example: dict[str, Any], index: int, split: str) -> dict[str, Any]:
    sample_id = example["id"]
    question = example["question"].strip()
    answer = example["answer"].strip()
    image = example["decoded_image"]
    if not question or not answer or not image or not image["bytes"]:
        raise ValueError(f"MathVision row {sample_id!r} needs a question, answer and inline image.")

    # MathVision stores one composite image per problem, including problems with multiple figure references.
    if IMAGE_REFERENCE.findall(question) == ["1"]:
        question = IMAGE_REFERENCE.sub("<image>", question)
    else:
        question = "<image>\n" + IMAGE_REFERENCE.sub(r"figure \1", question)

    options = dict(zip("ABCDE", example["options"] or [], strict=False))
    if options:
        question += "\n" + "\n".join(f"{letter}. {option}" for letter, option in options.items())
        question += "\nGive the letter of the correct option as your final answer."

    return {
        "data_source": "mathvision",
        "prompt": [{"role": "user", "content": f"{INSTRUCTION}\n\n{question}"}],
        "images": [{"bytes": image["bytes"]}],
        "ability": "math_vl",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {"id": sample_id, "split": split, "index": index, "options": json.dumps(options)},
    }


def convert_dataset(test: Dataset, testmini: Dataset, output_dir: Path) -> None:
    """Write disjoint train and validation files using the upstream problem IDs."""
    test_ids = list(test["id"])
    val_ids = set(testmini["id"])
    if len(set(test_ids)) != len(test_ids) or len(val_ids) != len(testmini):
        raise ValueError("MathVision problem IDs must be unique within each source split.")
    if not val_ids or not val_ids.issubset(test_ids):
        raise ValueError("MathVision testmini must be a nonempty subset of test by problem ID.")

    train_indices = [index for index, sample_id in enumerate(test_ids) if sample_id not in val_ids]
    if not train_indices:
        raise ValueError("MathVision has no training rows after holding out testmini.")

    splits = {}
    for split, dataset in (("train", test.select(train_indices)), ("val", testmini)):
        dataset = dataset.cast_column("decoded_image", Image(decode=False))
        splits[split] = dataset.map(
            _convert_row, with_indices=True, fn_kwargs={"split": split}, remove_columns=dataset.column_names
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for split, dataset in splits.items():
        output = output_dir / f"{split}.parquet"
        dataset.to_parquet(output)
        print(f"[{split}] wrote {len(dataset)} rows to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local_dataset_path", type=Path, help="Optional local snapshot of the dataset repository.")
    parser.add_argument("--local_save_dir", type=Path, default=Path.home() / "data/mathvision")
    args = parser.parse_args()
    dataset = load_dataset(str(args.local_dataset_path.expanduser()) if args.local_dataset_path else DATASET_ID)
    convert_dataset(dataset["test"], dataset["testmini"], args.local_save_dir.expanduser())
