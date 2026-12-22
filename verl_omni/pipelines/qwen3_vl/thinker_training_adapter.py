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
"""Qwen3-VL dense vision-language training adapter.

Qwen3-VL checkpoints (``Qwen3VLForConditionalGeneration``) are single-stage
vision-language models: the language model is ``model.language_model``, the vision
tower is ``model.visual``, and ``Qwen3VLPreTrainedModel`` already declares
``_no_split_modules = ["Qwen3VLTextDecoderLayer", "Qwen3VLVisionBlock"]``. There is
no talker/codec stage to strip. The adapter registers the architecture, ensures a
chat template is attached to the tokenizer/processor, and binds ``Qwen3VLModel``'s
M-RoPE helpers onto ``Qwen3VLProcessor`` so verl's agent loop computes 3D
vision position IDs.
"""

import json
import os
import types
from typing import Any

from transformers import AutoModelForImageTextToText

from verl_omni.pipelines.model_base import OmniModelBase

__all__ = ["Qwen3VLThinkerAdapter"]

_CHAT_TEMPLATE_FILES = ("chat_template.jinja", "chat_template.json")


def _checkpoint_chat_template(model_path: str) -> str | None:
    for name in _CHAT_TEMPLATE_FILES:
        path = os.path.join(model_path, name)
        if not os.path.isfile(path):
            continue
        if name.endswith(".json"):
            with open(path) as f:
                template = json.load(f).get("chat_template")
        else:
            with open(path) as f:
                template = f.read()
        if template:
            return template
    return None


def _ensure_chat_template(tokenizer: Any, model_path: str) -> None:
    if getattr(tokenizer, "chat_template", None):
        return
    template = _checkpoint_chat_template(model_path)
    if template is None:
        raise FileNotFoundError(
            "Qwen3-VL needs a chat template: the tokenizer has none and neither "
            f"{_CHAT_TEMPLATE_FILES[0]} nor {_CHAT_TEMPLATE_FILES[1]} exists under {model_path}."
        )
    tokenizer.chat_template = template


@OmniModelBase.register("Qwen3VLForConditionalGeneration", stage="thinker")
class Qwen3VLThinkerAdapter(OmniModelBase):
    """Training adapter for the single-stage Qwen3-VL dense VLM."""

    auto_model_class = AutoModelForImageTextToText

    @classmethod
    def get_strip_modules(cls, model_config: Any) -> list[str]:
        """Return submodules to delete before FSDP wrapping: none.

        Args:
            model_config: The ``OmniModelConfig`` (unused).

        Returns:
            list[str]: Always empty; Qwen3-VL is a single-stage VLM.
        """
        return []

    @classmethod
    def configure_tokenizer(cls, model_path: str, model_config: Any) -> Any:
        """Load the Qwen3-VL tokenizer with a usable chat template.

        Args:
            model_path: Local path to the model checkpoint.
            model_config: The ``OmniModelConfig``.

        Returns:
            The tokenizer, with ``chat_template`` set.

        Raises:
            FileNotFoundError: If no chat template can be found.
        """
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=model_config.trust_remote_code)
        _ensure_chat_template(tokenizer, model_path)
        return tokenizer

    @classmethod
    def configure_processor(cls, model_path: str, model_config: Any) -> Any:
        """Load ``Qwen3VLProcessor`` with chat template and M-RoPE position helpers bound.

        Binding ``config``, ``get_rope_index``, and ``get_vision_position_ids`` matches
        ``verl.utils.hf_processor`` so verl's agent loop produces 4-channel M-RoPE
        position IDs rather than falling back to 1D text positions.

        Args:
            model_path: Local path to the model checkpoint.
            model_config: The ``OmniModelConfig``.

        Returns:
            The configured processor.

        Raises:
            FileNotFoundError: If the processor tokenizer has no chat template.
        """
        from transformers import AutoConfig, AutoProcessor
        from transformers.models.qwen3_vl import Qwen3VLModel

        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=model_config.trust_remote_code)
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is not None:
            _ensure_chat_template(tokenizer, model_path)
        config = getattr(model_config, "hf_config", None)
        if config is None:
            config = AutoConfig.from_pretrained(model_path, trust_remote_code=model_config.trust_remote_code)
        processor.config = config
        processor.get_rope_index = types.MethodType(Qwen3VLModel.get_rope_index, processor)
        if hasattr(Qwen3VLModel, "get_vision_position_ids"):
            processor.get_vision_position_ids = types.MethodType(Qwen3VLModel.get_vision_position_ids, processor)
        return processor
