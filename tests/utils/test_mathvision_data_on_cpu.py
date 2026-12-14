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
"""Check MathVision's benchmark holdout and verl media schema."""

import importlib.util
import io
import json
from pathlib import Path

import pytest
from datasets import Dataset, Image
from PIL import Image as PILImage

CONVERTER = Path(__file__).parents[2] / "examples/bpm_trainer/data_process/mathvision.py"
spec = importlib.util.spec_from_file_location("mathvision_data", CONVERTER)
mathvision = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mathvision)


@pytest.fixture
def source_data():
    image = io.BytesIO()
    PILImage.new("RGB", (16, 16)).save(image, format="PNG")
    rows = [
        {
            "id": "12",
            "question": "What is the shaded area? <image1>",
            "options": [],
            "answer": "99",
            "solution": "PRIVATE_SOLUTION",
        },
        {
            "id": "24",
            "question": "Which piece fits with <image1> to make <image2>?",
            "options": ["First piece", "Second piece"],
            "answer": "B",
            "solution": None,
        },
    ]
    raw_rows = [{**row, "decoded_image": {"bytes": image.getvalue(), "path": None}} for row in rows]
    data = Dataset.from_list(raw_rows).cast_column("decoded_image", Image())
    return data, image.getvalue()


def test_conversion_roundtrip_holds_out_testmini(tmp_path, source_data):
    data, image = source_data
    mathvision.convert_dataset(data, data.select([1]), tmp_path)
    train, val = (list(Dataset.from_parquet(str(tmp_path / f"{split}.parquet"))) for split in ("train", "val"))
    [open_problem], [choice_problem] = train, val

    assert open_problem["extra_info"]["id"] == "12"
    assert choice_problem["extra_info"]["id"] == "24"
    assert open_problem["reward_model"]["ground_truth"] == "99"
    assert choice_problem["reward_model"]["ground_truth"] == "B"
    assert json.loads(choice_problem["extra_info"]["options"]) == {"A": "First piece", "B": "Second piece"}

    for row in (open_problem, choice_problem):
        [message] = row["prompt"]
        assert message["role"] == "user"
        assert message["content"].count("<image>") == len(row["images"]) == 1
        assert "<think></think>" in message["content"]
        assert "PRIVATE_SOLUTION" not in message["content"]
        assert row["images"] == [{"bytes": image}]
    assert "99" not in open_problem["prompt"][0]["content"]
    assert "figure 1 to make figure 2" in choice_problem["prompt"][0]["content"]
    assert "A. First piece\nB. Second piece" in choice_problem["prompt"][0]["content"]


def test_conversion_rejects_testmini_ids_missing_from_test(tmp_path, source_data):
    data, _ = source_data
    with pytest.raises(ValueError, match="testmini must be a nonempty subset"):
        mathvision.convert_dataset(data.select([0]), data.select([1]), tmp_path)
    assert not list(tmp_path.glob("*.parquet"))
