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
"""Native vLLM async rollout that accepts an ``OmniModelConfig``.

verl's ``vLLMHttpServer._init_model_config`` converts the rollout model config
with ``omega_conf_to_dataclass(..., dataclass_type=HFModelConfig)``, i.e. a
structured ``OmegaConf.merge`` into a closed dataclass.  The omni trainer feeds
an ``OmniModelConfig`` instead, which adds fields such as ``architecture`` and
``model_stage``; the merge then raises ``ConfigKeyError`` before the student
rollout can start.  This subclass keeps verl's native vLLM engine and only
re-routes omni configs through their own ``_target_``.  Non-omni configs (for
example the distillation teacher's ``HFModelConfig``) keep verl's behavior.
"""

from __future__ import annotations

from typing import Any

import ray
from omegaconf import DictConfig
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer, vLLMReplica

from verl_omni.workers.config import OmniModelConfig


def _is_omni_model_config(model_config: Any) -> bool:
    """Return whether a rollout model config is an ``OmniModelConfig``.

    Args:
        model_config: Either an ``OmniModelConfig`` instance or its raw
            ``DictConfig``/``dict`` form carrying a ``_target_``.

    Returns:
        True when the config targets ``OmniModelConfig``.
    """
    if isinstance(model_config, OmniModelConfig):
        return True
    if isinstance(model_config, DictConfig | dict):
        target = model_config.get("_target_", None)
        if isinstance(target, str):
            return target.rsplit(".", 1)[-1] == "OmniModelConfig"
        name = getattr(target, "__name__", None)
        return name == "OmniModelConfig"
    return False


class OmniAwareVLLMHttpServer(vLLMHttpServer):
    """``vLLMHttpServer`` that preserves an omni rollout model config."""

    def _init_model_config(self, model_config):
        """Build the model config, keeping omni configs in their own dataclass.

        Args:
            model_config: The rollout model config from ``actor_rollout_ref.model``.

        Returns:
            An ``OmniModelConfig`` for omni configs, otherwise the result of
            verl's ``HFModelConfig`` conversion (returned as-is if already built).
        """
        if _is_omni_model_config(model_config):
            # ``_target_`` is OmniModelConfig, so instantiate it directly. Going
            # through HFModelConfig would reject the omni-only fields.
            return omega_conf_to_dataclass(model_config)
        return super()._init_model_config(model_config)


class NativeVLLMReplica(vLLMReplica):
    """``vLLMReplica`` whose servers use :class:`OmniAwareVLLMHttpServer`."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(OmniAwareVLLMHttpServer)
