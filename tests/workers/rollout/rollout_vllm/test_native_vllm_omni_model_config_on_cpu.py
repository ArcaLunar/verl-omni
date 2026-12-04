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

import pytest
from omegaconf import OmegaConf
from verl.workers.config import HFModelConfig
from verl.workers.rollout.replica import RolloutReplicaRegistry
from verl.workers.rollout.vllm_rollout import vllm_async_server as base_server

from verl_omni.workers.rollout.vllm_rollout import vllm_native_async_server as native

OMNI_TARGET = "verl_omni.workers.config.omni.OmniModelConfig"
HF_TARGET = "verl.workers.config.HFModelConfig"


@pytest.mark.parametrize(
    ("model_config", "expected"),
    [
        (OmegaConf.create({"_target_": OMNI_TARGET, "path": "/tmp/model"}), True),
        ({"_target_": OMNI_TARGET}, True),
        (OmegaConf.create({"_target_": HF_TARGET, "path": "/tmp/model"}), False),
        ({"_target_": HF_TARGET}, False),
        ({"path": "/tmp/model"}, False),
    ],
)
def test_is_omni_model_config(model_config, expected):
    assert native._is_omni_model_config(model_config) is expected


def test_registry_routes_native_vllm_to_omni_aware_replica():
    assert RolloutReplicaRegistry.get("vllm") is native.NativeVLLMReplica
    assert issubclass(native.NativeVLLMReplica, base_server.vLLMReplica)


def test_omni_config_uses_its_own_dataclass(monkeypatch):
    calls = []

    def _spy(config):
        calls.append(config)
        return "omni-model-config"

    monkeypatch.setattr(native, "omega_conf_to_dataclass", _spy)
    server = native.OmniAwareVLLMHttpServer.__new__(native.OmniAwareVLLMHttpServer)
    cfg = OmegaConf.create({"_target_": OMNI_TARGET, "path": "/tmp/model"})

    assert server._init_model_config(cfg) == "omni-model-config"
    # Omni configs must bypass the HFModelConfig structured merge.
    assert calls == [cfg]


def test_plain_config_defers_to_verl(monkeypatch):
    calls = []

    def _spy(config, dataclass_type=None):
        calls.append((config, dataclass_type))
        return "hf-model-config"

    monkeypatch.setattr(base_server, "omega_conf_to_dataclass", _spy)
    server = native.OmniAwareVLLMHttpServer.__new__(native.OmniAwareVLLMHttpServer)
    cfg = OmegaConf.create({"_target_": HF_TARGET, "path": "/tmp/model"})

    assert server._init_model_config(cfg) == "hf-model-config"
    assert calls == [(cfg, HFModelConfig)]
