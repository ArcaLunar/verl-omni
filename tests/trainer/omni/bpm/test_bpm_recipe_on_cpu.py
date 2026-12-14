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
"""Check the BPM example launchers and their composed trainer configurations."""

import os
import subprocess
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.import_utils import load_class_from_fqn
from verl.workers.config import DistillationTeacherModelConfig

from verl_omni.pipelines.model_base import OmniModelBase
from verl_omni.trainer.omni.bpm.agent_loop import BPMAgentLoopManagerTQ
from verl_omni.trainer.omni.omni_algos import build_omni_distillation_actor_loss

REPO_ROOT = Path(__file__).parents[4]
LAUNCHER = REPO_ROOT / "examples/bpm_trainer/qwen3_5/run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking.sh"
NPU_LAUNCHER = REPO_ROOT / "examples/bpm_trainer/qwen3_5/run_qwen3_5_0_8b_bpm_lora_mmk12_qwen3_vl_32b_thinking_npu.sh"
MATHVISION_DIR = REPO_ROOT / "examples/bpm_trainer/r1_onevision"
MATHVISION_LAUNCHER = MATHVISION_DIR / "run_r1_onevision_7b_bpm_lora_mathvision_qwen3_5_9b.sh"
MATHVISION_NPU_LAUNCHER = MATHVISION_DIR / "run_r1_onevision_7b_bpm_lora_mathvision_qwen3_5_9b_npu.sh"


def _launcher_argv(tmp_path, *extra, launcher=LAUNCHER, **env_overrides):
    """Run a launcher with a stub ``python3`` and return the arguments it passed."""
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    stub = stub_dir / "python3"
    stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$ARGV_OUT"\n')
    stub.chmod(0o755)
    argv_file = tmp_path / "argv.txt"
    env = {**os.environ, "PATH": f"{stub_dir}:{os.environ['PATH']}", "ARGV_OUT": str(argv_file), **env_overrides}
    result = subprocess.run(["bash", str(launcher), *extra], cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    return result, argv_file.read_text().splitlines() if argv_file.exists() else []


def _compose(argv):
    assert argv[:2] == ["-m", "verl_omni.trainer.main_omni"]
    with initialize_config_dir(config_dir=str(REPO_ROOT / "verl_omni/trainer/config"), version_base=None):
        config = compose(config_name="omni_trainer", overrides=argv[2:])
    OmegaConf.resolve(config)
    return config


@pytest.fixture(scope="module")
def recipe_config(tmp_path_factory):
    result, argv = _launcher_argv(
        tmp_path_factory.mktemp("bpm-recipe"),
        "trainer.total_epochs=1",
        STUDENT_PATH="/models/qwen3.5-0.8b",
        TEACHER_PATH="/models/qwen3-vl-32b-thinking",
    )
    assert result.returncode == 0, result.stderr
    return _compose(argv)


def test_recipe_uses_a_native_vllm_thinking_vlm_teacher(recipe_config):
    assert OmniModelBase.peek_class("Qwen3VLForConditionalGeneration", "thinker") is None
    distillation = omega_conf_to_dataclass(recipe_config.distillation)
    [teacher] = distillation.teacher_models.values()
    assert type(teacher) is DistillationTeacherModelConfig
    assert teacher.model_path == "/models/qwen3-vl-32b-thinking"
    assert teacher.inference.name == "vllm"
    assert teacher.num_replicas == 2  # 4 teacher GPUs at TP=2
    assert teacher.inference.max_model_len == 32768
    assert teacher.inference.engine_kwargs["vllm"]["max_logprobs"] == 128
    assert not teacher.inference.enable_prefix_caching
    assert distillation.distillation_loss.loss_settings.use_topk


def test_recipe_keeps_the_student_on_native_vllm_with_thinking_enabled(recipe_config):
    assert recipe_config.actor_rollout_ref.model.path == "/models/qwen3.5-0.8b"
    assert recipe_config.actor_rollout_ref.rollout.name == "vllm"
    assert "vllm_omni" not in recipe_config.actor_rollout_ref.rollout.engine_kwargs
    assert recipe_config.actor_rollout_ref.model.exclude_modules == ".*visual.*"
    assert recipe_config.data.apply_chat_template_kwargs.enable_thinking is True
    targets = list(recipe_config.actor_rollout_ref.model.target_modules)
    assert {"q_proj", "k_proj", "v_proj", "o_proj"} <= set(targets)
    assert {"in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"} <= set(targets)


def test_recipe_defaults_to_hugging_face_model_ids(tmp_path):
    result, argv = _launcher_argv(tmp_path, "trainer.total_epochs=1", STUDENT_PATH="", TEACHER_PATH="")
    assert result.returncode == 0, result.stderr
    config = _compose(argv)
    assert config.actor_rollout_ref.model.path == "Qwen/Qwen3.5-0.8B"
    [teacher] = omega_conf_to_dataclass(config.distillation).teacher_models.values()
    assert teacher.model_path == "Qwen/Qwen3-VL-32B-Thinking"


def test_recipe_builds_the_bpm_loss_and_agent_loop(recipe_config):
    loss_fn = build_omni_distillation_actor_loss(recipe_config)
    bpm = loss_fn.keywords["bpm_config"]
    assert (bpm.beta, bpm.whitespace_mask, bpm.teacher_modalities) == (0.5, "indentation", ["image"])
    assert bpm.teacher_chat_template_kwargs == {"enable_thinking": True}
    assert bpm.teacher_generation_suffix == ""
    assert bpm.teacher_mm_processor_kwargs == {}
    manager_fqn = recipe_config.actor_rollout_ref.rollout.agent.agent_loop_manager_class
    assert load_class_from_fqn(manager_fqn, "AgentLoopManager") is BPMAgentLoopManagerTQ
    assert recipe_config.actor_rollout_ref.rollout.n == 1
    assert recipe_config.trainer.total_epochs == 1


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"TRAIN_GPUS": "3", "STUDENT_TP": "2"}, "multiple of STUDENT_TP"),
        ({"TEACHER_GPUS": "3", "TEACHER_TP": "2"}, "multiple of TEACHER_TP"),
        ({"TOPK": "0"}, "TOPK must be a positive integer"),
    ],
)
def test_recipe_rejects_bad_topology(tmp_path, env, message):
    result, argv = _launcher_argv(tmp_path, **env)
    assert result.returncode != 0 and message in result.stderr
    assert argv == []


def test_npu_variant_adds_ascend_settings_on_top_of_the_recipe(tmp_path):
    result, argv = _launcher_argv(tmp_path, "trainer.total_epochs=1", launcher=NPU_LAUNCHER)
    assert result.returncode == 0, result.stderr
    config = _compose(argv)
    student_vllm = config.actor_rollout_ref.rollout.engine_kwargs.vllm
    assert student_vllm["additional_config"]["weight_nz_mode"] == 0
    assert student_vllm["compilation_config"]["cudagraph_mode"] == "PIECEWISE"
    assert config.actor_rollout_ref.rollout.logprobs_mode == "raw_logprobs"
    assert list(config.trainer.logger) == ["console", "tensorboard"]
    assert (config.trainer.n_gpus_per_node, config.distillation.n_gpus_per_node) == (8, 8)
    [teacher] = omega_conf_to_dataclass(config.distillation).teacher_models.values()
    teacher_vllm = teacher.inference.engine_kwargs["vllm"]
    assert (teacher.inference.name, teacher.num_replicas) == ("vllm", 4)
    assert teacher_vllm["additional_config"]["weight_nz_mode"] == 0
    assert teacher_vllm["compilation_config"]["cudagraph_mode"] == "PIECEWISE"
    assert teacher_vllm["max_logprobs"] == 128
    assert build_omni_distillation_actor_loss(config).keywords["bpm_config"].beta == 0.5
    assert config.trainer.total_epochs == 1


def test_mmk12_thinking_prompt_style_omits_duplicate_think_instruction():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "mmk12_data_process", REPO_ROOT / "examples/gspo_trainer/data_process/mmk12.py"
    )
    mmk12 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mmk12)

    sample = {"question": "What is 1+1?", "answer": "2", "image": {"bytes": b"png"}}
    instruct_prompt = mmk12.make_map_fn("train", prompt_style="instruct")(sample, 0)["prompt"][0]["content"]
    thinking_prompt = mmk12.make_map_fn("train", prompt_style="thinking")(sample, 0)["prompt"][0]["content"]
    assert "start with <think>" in instruct_prompt
    assert "<think>" not in thinking_prompt
    assert "<answer>" in thinking_prompt and "\\boxed{}" in thinking_prompt
    with pytest.raises(ValueError, match="prompt_style"):
        mmk12.make_map_fn("train", prompt_style="unknown")


@pytest.mark.parametrize("launcher", [MATHVISION_LAUNCHER, MATHVISION_NPU_LAUNCHER])
def test_mathvision_recipe_combines_task_rewards_with_cross_tokenizer_distillation(tmp_path, launcher):
    result, argv = _launcher_argv(
        tmp_path,
        launcher=launcher,
        STUDENT_PATH="",
        TEACHER_PATH="",
        TRAIN_FILE="",
        VAL_FILE="",
        TRAIN_GPUS="",
        TEACHER_GPUS="",
        LORA_TARGET_MODULES="",
    )
    assert result.returncode == 0, result.stderr
    config = _compose(argv)
    assert config.actor_rollout_ref.model.path == "Fancy-MLLM/R1-Onevision-7B"
    assert config.data.train_files.endswith("/data/mathvision/train.parquet")
    assert config.data.val_files.endswith("/data/mathvision/val.parquet")
    assert config.actor_rollout_ref.rollout.n == 4
    assert config.distillation.distillation_loss.use_task_rewards is True
    assert config.distillation.distillation_loss.use_policy_gradient is False
    assert config.distillation.distillation_loss.distillation_loss_coef == 1.0
    assert config.reward.custom_reward_function.path.endswith("/mmk12_reward.py")
    assert config.reward.custom_reward_function.reward_kwargs.format_score == 0
    assert "enable_thinking" not in config.data.apply_chat_template_kwargs
    assert list(config.actor_rollout_ref.model.target_modules) == ["q_proj", "k_proj", "v_proj", "o_proj"]
    expected_devices = 8 if launcher == MATHVISION_NPU_LAUNCHER else 4
    assert (config.trainer.n_gpus_per_node, config.distillation.n_gpus_per_node) == (expected_devices, expected_devices)
    if launcher == MATHVISION_NPU_LAUNCHER:
        assert config.actor_rollout_ref.rollout.logprobs_mode == "raw_logprobs"
        assert config.actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode == 0
    assert config.trainer.val_before_train is True
    assert "r1_onevision_7b_lora_mathvision" in config.trainer.experiment_name
    [teacher] = omega_conf_to_dataclass(config.distillation).teacher_models.values()
    assert type(teacher) is DistillationTeacherModelConfig
    assert teacher.model_path == "Qwen/Qwen3.5-9B"
    assert teacher.inference.name == "vllm"
    loss = build_omni_distillation_actor_loss(config)
    assert loss.keywords["distillation_config"].distillation_loss.use_task_rewards is True
    assert loss.keywords["bpm_config"].teacher_chat_template_kwargs == {"enable_thinking": True}


def test_mathvision_recipe_preserves_paths_and_last_caller_override(tmp_path):
    result, argv = _launcher_argv(
        tmp_path,
        "actor_rollout_ref.rollout.n=1",
        "distillation.distillation_loss.use_task_rewards=false",
        launcher=MATHVISION_LAUNCHER,
        STUDENT_PATH="/models/student with spaces",
        TEACHER_PATH="/models/teacher with spaces",
        TRAIN_FILE="/data/math vision/train.parquet",
        VAL_FILE="/data/math vision/val.parquet",
    )
    assert result.returncode == 0, result.stderr
    config = _compose(argv)
    assert config.actor_rollout_ref.model.path == "/models/student with spaces"
    assert config.distillation.teacher_models.teacher_model.model_path == "/models/teacher with spaces"
    assert config.data.train_files == "/data/math vision/train.parquet"
    assert config.data.val_files == "/data/math vision/val.parquet"
    assert config.actor_rollout_ref.rollout.n == 1
    assert config.distillation.distillation_loss.use_task_rewards is False


def test_mathvision_recipe_propagates_trainer_failure(tmp_path):
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    stub = stub_dir / "python3"
    stub.write_text("#!/usr/bin/env bash\nexit 37\n")
    stub.chmod(0o755)
    result = subprocess.run(
        ["bash", str(MATHVISION_NPU_LAUNCHER)],
        env={**os.environ, "PATH": f"{stub_dir}:{os.environ['PATH']}"},
        cwd=REPO_ROOT,
        capture_output=True,
    )
    assert result.returncode == 37
