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
"""Check MMMU-Pro conversion, multi-image alignment, and stratified train/val splitting."""

import importlib.util
import io
import json
from pathlib import Path

import pytest
from datasets import Dataset, Image
from PIL import Image as PILImage

CONVERTER = Path(__file__).parents[2] / "examples/bpm_trainer/data_process/mmmu_pro.py"
spec = importlib.util.spec_from_file_location("mmmu_pro_data", CONVERTER)
mmmu_pro = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mmmu_pro)


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    PILImage.new("RGB", (8, 8), color=color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def standard_dataset():
    img_red = _png_bytes((255, 0, 0))
    img_blue = _png_bytes((0, 0, 255))
    options_10 = repr([f"opt {i}" for i in range(1, 11)])
    rows = [
        {
            "id": "math_1",
            "question": "Compare <image 2> with <image 1> and revisit <image 1>.",
            "options": options_10,
            "answer": "J",
            "subject": "Math",
            "image_1": {"bytes": img_red, "path": None},
            "image_2": {"bytes": img_blue, "path": None},
        },
        {
            "id": "math_2",
            "question": "What value is shown in the chart?",
            "options": options_10,
            "answer": "B",
            "subject": "Math",
            "image_1": {"bytes": img_red, "path": None},
            "image_2": None,
        },
        {
            "id": "art_1",
            "question": "Identify the style in <image 1>.",
            "options": ["Baroque", "Cubism", "Gothic", "Rococo"],
            "answer": "C",
            "subject": "Art",
            "image_1": {"bytes": img_blue, "path": None},
            "image_2": None,
        },
        {
            "id": "art_2",
            "question": "Which period matches <image 1> and missing <image 3>?",
            "options": ["Baroque", "Cubism", "Gothic", "Rococo"],
            "answer": "A",
            "subject": "Art",
            "image_1": {"bytes": img_red, "path": None},
            "image_2": None,
        },
    ]
    ds = Dataset.from_list(rows).cast_column("image_1", Image()).cast_column("image_2", Image())
    return ds, img_red, img_blue


def test_standard_conversion_aligns_images_and_stratifies_splits(tmp_path, standard_dataset):
    dataset, img_red, img_blue = standard_dataset
    mmmu_pro.convert_dataset(dataset, tmp_path, subset="standard (10 options)", val_ratio=0.5, seed=42)

    train = list(Dataset.from_parquet(str(tmp_path / "train.parquet")))
    val = list(Dataset.from_parquet(str(tmp_path / "val.parquet")))
    assert len(train) == 2 and len(val) == 2
    assert {r["extra_info"]["subject"] for r in train} == {"Art", "Math"}
    assert {r["extra_info"]["subject"] for r in val} == {"Art", "Math"}

    by_id = {r["extra_info"]["id"]: r for r in train + val}
    assert set(by_id) == {"math_1", "math_2", "art_1", "art_2"}

    multi = by_id["math_1"]
    content = multi["prompt"][0]["content"]
    assert content.count("<image>") == len(multi["images"]) == 2
    assert multi["images"] == [{"bytes": img_blue}, {"bytes": img_red}]
    assert "revisit image 1" in content
    assert "<think>" not in content
    assert multi["reward_model"]["ground_truth"] == "J"
    assert len(json.loads(multi["extra_info"]["options"])) == 10
    assert "J. opt 10" in content

    unreferenced = by_id["math_2"]
    assert unreferenced["prompt"][0]["content"].count("<image>") == len(unreferenced["images"]) == 1
    assert unreferenced["images"] == [{"bytes": img_red}]

    missing_ref = by_id["art_2"]
    assert missing_ref["prompt"][0]["content"].count("<image>") == len(missing_ref["images"]) == 1
    assert "missing image 3" in missing_ref["prompt"][0]["content"]


def test_vision_subset_conversion(tmp_path):
    img = _png_bytes((0, 255, 0))
    rows = [
        {"id": "v1", "options": "['x', 'y', 'z', 'w']", "answer": "D", "subject": "Physics", "image": {"bytes": img}},
        {"id": "v2", "options": "['x', 'y', 'z', 'w']", "answer": "A", "subject": "Physics", "image": {"bytes": img}},
    ]
    ds = Dataset.from_list(rows).cast_column("image", Image())
    mmmu_pro.convert_dataset(ds, tmp_path, subset="vision", val_ratio=0.5, seed=7)

    train = list(Dataset.from_parquet(str(tmp_path / "train.parquet")))
    val = list(Dataset.from_parquet(str(tmp_path / "val.parquet")))
    assert len(train) == 1 and len(val) == 1
    for row in train + val:
        assert row["prompt"][0]["content"].startswith("<image>\n")
        assert row["prompt"][0]["content"].count("<image>") == len(row["images"]) == 1
        assert "Valid options: A, B, C, D." in row["prompt"][0]["content"]


def test_convert_row_rejects_invalid_answer_or_missing_image():
    img = _png_bytes((1, 2, 3))
    with pytest.raises(ValueError, match="not in options"):
        mmmu_pro.convert_row(
            {"id": "bad_ans", "question": "Q?", "options": "['a', 'b']", "answer": "E", "image_1": {"bytes": img}},
            0,
            "train",
            "standard (10 options)",
        )
    with pytest.raises(ValueError, match="at least one inline image"):
        mmmu_pro.convert_row(
            {"id": "no_img", "question": "Q?", "options": "['a', 'b']", "answer": "A"},
            0,
            "train",
            "standard (10 options)",
        )
