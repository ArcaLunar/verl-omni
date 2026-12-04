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
"""Exercise VisuLogic conversion without model weights or network access."""

import importlib.util
import io
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
from datasets import Dataset
from PIL import Image

CONVERTER = Path(__file__).parents[2] / "examples/bpm_trainer/data_process/visulogic.py"
spec = importlib.util.spec_from_file_location("visulogic_data", CONVERTER)
visulogic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(visulogic)


@pytest.fixture
def raw_data(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = []
    images = {}
    with ZipFile(raw / "images.zip", "w") as archive:
        for index in range(6):
            sample_id = f"{index:05d}"
            buffer = io.BytesIO()
            Image.new("RGB", (16, 16), color=(index * 40, 0, 0)).save(buffer, format="PNG")
            images[sample_id] = buffer.getvalue()
            archive.writestr(f"images/{sample_id}.png", images[sample_id])
            rows.append(
                {
                    "id": sample_id,
                    "question": "Which shape completes the pattern?",
                    "answer": "ABCD"[index % 4],
                    "message": json.dumps([{"role": "assistant", "content": "DO_NOT_LEAK_CHAT"}]),
                    "solution": "DO_NOT_LEAK_SOLUTION",
                }
            )
    (raw / "visulogic_train_qwen.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return raw, rows, images


@pytest.mark.parametrize("extracted", [False, True])
def test_conversion_roundtrip_is_disjoint_deterministic_and_does_not_leak_answers(tmp_path, raw_data, extracted):
    raw, originals, images = raw_data
    if extracted:
        with ZipFile(raw / "images.zip") as archive:
            archive.extractall(raw)
        (raw / "images.zip").unlink()
    output = tmp_path / "output"
    visulogic.convert_dataset(raw, output, val_size=2, seed=17)
    manifest = json.loads((output / "split_manifest.json").read_text())
    assert len(manifest["splits"]["train"]) == 4
    assert len(manifest["splits"]["val"]) == 2
    assert not set(manifest["splits"]["train"]) & set(manifest["splits"]["val"])
    assert set(sum(manifest["splits"].values(), [])) == set(images)
    answers = {row["id"]: row["answer"] for row in originals}
    for split in ("train", "val"):
        for row in Dataset.from_parquet(str(output / f"{split}.parquet")):
            sample_id = row["extra_info"]["id"]
            assert row["images"] == [{"bytes": images[sample_id]}]
            assert row["reward_model"] == {"style": "rule", "ground_truth": answers[sample_id]}
            assert row["data_source"] == "visulogic"
            assert row["extra_info"]["split"] == split
            assert row["prompt"] == [
                {"role": "user", "content": f"<image>\n{visulogic.INSTRUCTION}\n\n{originals[0]['question']}"}
            ]
            assert "DO_NOT_LEAK" not in str(row)
            assert "<think>" not in row["prompt"][0]["content"]
    visulogic.convert_dataset(raw, output, val_size=2, seed=17)
    assert json.loads((output / "split_manifest.json").read_text()) == manifest


@pytest.mark.parametrize("failure", ["duplicate_id", "duplicate_image", "bad_answer", "bad_image", "missing_image"])
def test_conversion_rejects_invalid_data_before_writing_parquet(tmp_path, raw_data, failure):
    raw, rows, images = raw_data
    if failure == "duplicate_id":
        rows[1]["id"] = rows[0]["id"]
    elif failure == "bad_answer":
        rows[0]["answer"] = "A or B"
    else:
        with ZipFile(raw / "images.zip", "w") as archive:
            for sample_id, image in images.items():
                if sample_id == "00000":
                    if failure == "missing_image":
                        continue
                    image = b"not an image" if failure == "bad_image" else images["00001"]
                archive.writestr(f"images/{sample_id}.png", image)
    (raw / "visulogic_train_qwen.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "output"
    with pytest.raises((ValueError, OSError, KeyError)):
        visulogic.convert_dataset(raw, output, val_size=2)
    assert not list(output.glob("*.parquet"))


@pytest.mark.parametrize("val_size", [0, 6, 7])
def test_conversion_requires_nonempty_train_and_validation(tmp_path, raw_data, val_size):
    with pytest.raises(ValueError, match="val_size"):
        visulogic.convert_dataset(raw_data[0], tmp_path / "output", val_size=val_size)


def test_same_image_rephrasings_are_deduplicated_before_splitting(tmp_path, raw_data):
    raw, rows, images = raw_data
    rows[1]["answer"] = rows[0]["answer"]
    rows[1]["question"] = "A rephrasing of the first problem."
    (raw / "visulogic_train_qwen.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with ZipFile(raw / "images.zip", "w") as archive:
        for sample_id, image in images.items():
            archive.writestr(f"images/{sample_id}.png", images["00000"] if sample_id == "00001" else image)
    output = tmp_path / "output"
    visulogic.convert_dataset(raw, output, val_size=2)
    manifest = json.loads((output / "split_manifest.json").read_text())
    assert manifest["input_rows"] == 6
    assert manifest["dropped_duplicate_ids"] == ["00001"]
    assert len(manifest["splits"]["train"]) == 3
    image_hashes = [
        {row["extra_info"]["image_sha256"] for row in Dataset.from_parquet(str(output / f"{split}.parquet"))}
        for split in ("train", "val")
    ]
    assert image_hashes[0].isdisjoint(image_hashes[1])
    with pytest.raises(ValueError, match="unique images"):
        visulogic.convert_dataset(raw, tmp_path / "too_large", val_size=5)
