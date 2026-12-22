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
"""CPU tests for the Qwen3-VL dense-VLM training adapter."""

from types import SimpleNamespace

import pytest
import torch.nn as nn
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer
from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
from transformers.models.qwen3_vl import Qwen3VLModel

from verl_omni.pipelines.model_base import OmniModelBase
from verl_omni.pipelines.qwen3_vl.thinker_training_adapter import Qwen3VLThinkerAdapter

_HF_CONFIG = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2))
_MODEL_CONFIG = SimpleNamespace(trust_remote_code=False, hf_config=_HF_CONFIG)


def _patch_loader(monkeypatch, owner, returned, recorder=None):
    def fake_from_pretrained(*args, **kwargs):
        if recorder is not None:
            recorder["args"] = args
            recorder["kwargs"] = kwargs
        return returned

    monkeypatch.setattr(owner, "from_pretrained", fake_from_pretrained)


def test_adapter_registers_the_qwen3_vl_architecture():
    resolved = OmniModelBase.get_class_by_name("Qwen3VLForConditionalGeneration", "thinker")
    assert resolved is Qwen3VLThinkerAdapter


def test_auto_model_class_owns_the_architecture():
    assert MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES["qwen3_vl"] == "Qwen3VLForConditionalGeneration"
    assert Qwen3VLThinkerAdapter.auto_model_class is AutoModelForImageTextToText


def test_nothing_is_stripped():
    assert Qwen3VLThinkerAdapter.get_strip_modules(_MODEL_CONFIG) == []


def test_configure_model_keeps_the_module_graph():
    module = nn.Module()
    module.model = nn.Module()
    module.model.visual = nn.Linear(2, 2)
    module.lm_head = nn.Linear(2, 2)

    configured = Qwen3VLThinkerAdapter.configure_model(module, _MODEL_CONFIG)

    assert configured is module
    assert hasattr(module, "model") and hasattr(module, "lm_head")


def test_tokenizer_reads_the_jinja_template_beside_the_checkpoint(tmp_path, monkeypatch):
    (tmp_path / "chat_template.jinja").write_text("{{ jinja_template }}")
    tokenizer = SimpleNamespace(chat_template=None)
    _patch_loader(monkeypatch, AutoTokenizer, tokenizer)

    configured = Qwen3VLThinkerAdapter.configure_tokenizer(str(tmp_path), _MODEL_CONFIG)

    assert configured is tokenizer
    assert tokenizer.chat_template == "{{ jinja_template }}"


def test_tokenizer_reads_the_json_template_beside_the_checkpoint(tmp_path, monkeypatch):
    (tmp_path / "chat_template.json").write_text('{"chat_template": "{{ json_template }}"}')
    tokenizer = SimpleNamespace(chat_template=None)
    _patch_loader(monkeypatch, AutoTokenizer, tokenizer)

    Qwen3VLThinkerAdapter.configure_tokenizer(str(tmp_path), _MODEL_CONFIG)

    assert tokenizer.chat_template == "{{ json_template }}"


def test_tokenizer_keeps_the_template_it_already_has(tmp_path, monkeypatch):
    tokenizer = SimpleNamespace(chat_template="{{ from_tokenizer_config }}")
    _patch_loader(monkeypatch, AutoTokenizer, tokenizer)

    Qwen3VLThinkerAdapter.configure_tokenizer(str(tmp_path), _MODEL_CONFIG)

    assert tokenizer.chat_template == "{{ from_tokenizer_config }}"


def test_tokenizer_without_any_template_fails_closed(tmp_path, monkeypatch):
    _patch_loader(monkeypatch, AutoTokenizer, SimpleNamespace(chat_template=None))

    with pytest.raises(FileNotFoundError, match="chat template"):
        Qwen3VLThinkerAdapter.configure_tokenizer(str(tmp_path), _MODEL_CONFIG)


def test_processor_completes_template_and_binds_mrope_helpers(tmp_path, monkeypatch):
    (tmp_path / "chat_template.json").write_text('{"chat_template": "{{ processor_template }}"}')
    tokenizer = SimpleNamespace(chat_template=None)
    processor = SimpleNamespace(tokenizer=tokenizer)
    recorder: dict = {}
    _patch_loader(monkeypatch, AutoProcessor, processor, recorder)

    configured = Qwen3VLThinkerAdapter.configure_processor(str(tmp_path), _MODEL_CONFIG)

    assert configured is processor
    assert tokenizer.chat_template == "{{ processor_template }}"
    assert recorder["kwargs"]["trust_remote_code"] is False
    assert processor.config is _HF_CONFIG
    assert processor.get_rope_index.__func__ is Qwen3VLModel.get_rope_index
    assert processor.get_rope_index.__self__ is processor
    if hasattr(Qwen3VLModel, "get_vision_position_ids"):
        assert processor.get_vision_position_ids.__func__ is Qwen3VLModel.get_vision_position_ids
        assert processor.get_vision_position_ids.__self__ is processor


def test_processor_loads_config_when_model_config_has_no_hf_config(tmp_path, monkeypatch):
    processor = SimpleNamespace()
    loaded_config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2))
    _patch_loader(monkeypatch, AutoProcessor, processor)
    _patch_loader(monkeypatch, AutoConfig, loaded_config)

    configured = Qwen3VLThinkerAdapter.configure_processor(
        str(tmp_path), SimpleNamespace(trust_remote_code=False, hf_config=None)
    )

    assert configured is processor
    assert processor.config is loaded_config
    assert processor.get_rope_index.__func__ is Qwen3VLModel.get_rope_index
