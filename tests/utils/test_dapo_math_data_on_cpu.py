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
"""Check DAPO-Math-17k (train) and MATH-500 + AIME 2026 (val) parquet conversion."""

import importlib.util
from pathlib import Path

import pytest
from datasets import Dataset, concatenate_datasets

CONVERTER = Path(__file__).parents[2] / "examples/bpm_trainer/data_process/dapo_math.py"
spec = importlib.util.spec_from_file_location("dapo_math_data", CONVERTER)
dapo_math = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dapo_math)


def test_convert_datasets_deduplicates_dapo_and_aligns_math500_with_aime26(tmp_path):
    raw_train = Dataset.from_list(
        [
            {
                "data_source": "math_dapo",
                "prompt": [{"role": "user", "content": "Solve x + 2 = 5. End with Answer: $Answer"}],
                "ability": "MATH",
                "reward_model": {"style": "rule-lighteval/MATH_v2", "ground_truth": "3"},
                "extra_info": {"index": 0},
            },
            {
                "data_source": "math_dapo",
                "prompt": [{"role": "user", "content": "Solve x + 2 = 5. End with Answer: $Answer"}],
                "ability": "MATH",
                "reward_model": {"style": "rule-lighteval/MATH_v2", "ground_truth": "3"},
                "extra_info": {"index": 1},
            },
            {
                "data_source": "math_dapo",
                "prompt": "Compute 2 * 7.",
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": "14"},
                "extra_info": {"index": 2},
            },
        ]
    )
    raw_math500 = Dataset.from_list(
        [
            {
                "problem": "Find the value of 3^2 + 4^2.",
                "solution": "We compute $9 + 16 = \\boxed{25}$.",
                "answer": "25",
                "subject": "Algebra",
                "level": 1,
                "unique_id": "test/algebra/1.json",
            },
            {
                "problem": "Simplify \\frac{2}{4}.",
                "solution": "Dividing numerator and denominator by 2 gives \\boxed{\\frac{1}{2}}.",
                "answer": "",
                "subject": "Prealgebra",
                "level": 1,
                "unique_id": "test/prealgebra/2.json",
            },
        ]
    )
    raw_aime26 = Dataset.from_list(
        [
            {
                "problem_idx": 1,
                "problem": "Find the remainder when 2^10 is divided by 1000.",
                "answer": 24,
                "problem_type": ["Number Theory"],
            },
            {
                "problem_idx": 2,
                "problem": "Compute 100 + 23.",
                "answer": 123,
                "problem_type": ["Algebra", "Arithmetic"],
            },
        ]
    )

    dapo_math.convert_datasets(raw_train, raw_math500, raw_aime26, tmp_path)

    train_ds = Dataset.from_parquet(str(tmp_path / "train.parquet"))
    math500_ds = Dataset.from_parquet(str(tmp_path / "math500.parquet"))
    aime26_ds = Dataset.from_parquet(str(tmp_path / "aime26.parquet"))

    # verl's RLHFDataset concatenates multi-file val_files; verify identical Arrow schemas.
    combined_val = concatenate_datasets([math500_ds, aime26_ds])
    assert len(combined_val) == 4
    assert [row["data_source"] for row in combined_val] == [
        "HuggingFaceH4/MATH-500",
        "HuggingFaceH4/MATH-500",
        "aime26",
        "aime26",
    ]

    train_rows = list(train_ds)
    assert len(train_rows) == 2
    assert train_rows[0]["data_source"] == "math_dapo"
    assert train_rows[0]["prompt"] == [{"role": "user", "content": "Solve x + 2 = 5. End with Answer: $Answer"}]
    assert train_rows[0]["reward_model"] == {"style": "rule", "ground_truth": "3"}
    assert "\\boxed{}" in train_rows[1]["prompt"][0]["content"]
    assert "<think>" not in train_rows[1]["prompt"][0]["content"]
    assert train_rows[1]["reward_model"] == {"style": "rule", "ground_truth": "14"}

    math500_rows = list(math500_ds)
    assert math500_rows[0]["reward_model"] == {"style": "rule", "ground_truth": "25"}
    assert math500_rows[1]["reward_model"] == {"style": "rule", "ground_truth": "\\frac{1}{2}"}
    assert math500_rows[0]["extra_info"]["id"] == "test/algebra/1.json"

    aime26_rows = list(aime26_ds)
    assert aime26_rows[0]["reward_model"] == {"style": "rule", "ground_truth": "24"}
    assert aime26_rows[1]["reward_model"] == {"style": "rule", "ground_truth": "123"}
    assert aime26_rows[1]["extra_info"]["subject"] == "Algebra, Arithmetic"
    assert "\\boxed{}" in aime26_rows[0]["prompt"][0]["content"]


def test_convert_datasets_supports_max_train_samples_aime_repeat_and_no_deduplicate(tmp_path):
    raw_train = Dataset.from_list(
        [
            {"prompt": "Q1", "answer": "1"},
            {"prompt": "Q1", "answer": "1"},
            {"prompt": "Q2", "answer": "2"},
        ]
    )
    raw_math500 = Dataset.from_list([{"problem": "V1", "answer": "7"}])
    raw_aime26 = Dataset.from_list([{"problem_idx": 1, "problem": "A1", "answer": 42}])

    out_dir_dedup = tmp_path / "dedup"
    dapo_math.convert_datasets(
        raw_train, raw_math500, raw_aime26, out_dir_dedup, deduplicate=True, max_train_samples=1, aime_repeat=4
    )
    assert len(Dataset.from_parquet(str(out_dir_dedup / "train.parquet"))) == 1
    assert len(Dataset.from_parquet(str(out_dir_dedup / "aime26.parquet"))) == 4

    out_dir_raw = tmp_path / "raw"
    dapo_math.convert_datasets(raw_train, raw_math500, raw_aime26, out_dir_raw, deduplicate=False)
    assert len(Dataset.from_parquet(str(out_dir_raw / "train.parquet"))) == 3


def test_convert_row_rejects_missing_prompt_or_ground_truth():
    with pytest.raises(ValueError, match="prompt"):
        dapo_math.convert_dapo_row({"reward_model": {"ground_truth": "1"}}, 0)
    with pytest.raises(ValueError, match="ground_truth"):
        dapo_math.convert_dapo_row({"prompt": "Solve 1 + 1."}, 0)
    with pytest.raises(ValueError, match="problem"):
        dapo_math.convert_math500_row({"problem": "", "answer": "1"}, 0)
    with pytest.raises(ValueError, match="problem"):
        dapo_math.convert_aime26_row({"problem": "", "answer": 42}, 0)
