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
from verl_omni.pipelines.qwen3_5.thinker_training_adapter import Qwen3_5ThinkerAdapter
from verl_omni.pipelines.qwen3_vl.thinker_training_adapter import Qwen3VLThinkerAdapter
from verl_omni.trainer.omni.bpm.agent_loop import BPMAgentLoopManagerTQ
from verl_omni.trainer.omni.omni_algos import build_omni_distillation_actor_loss

REPO_ROOT = Path(__file__).parents[4]
LAUNCHER = REPO_ROOT / "examples/bpm_trainer/qwen3_vl/run_qwen3_vl_2b_thinking_bpm_lora_mmmu_pro_qwen3_5_27b.sh"
NPU_LAUNCHER = (
    REPO_ROOT / "examples/bpm_trainer/qwen3_vl/run_qwen3_vl_2b_thinking_bpm_lora_mmmu_pro_qwen3_5_27b_npu.sh"
)
QWEN3_5_QWEN3_32B_LAUNCHER = (
    REPO_ROOT / "examples/bpm_trainer/qwen3_5/run_qwen3_5_2b_bpm_lora_dapo_math_qwen3_32b.sh"
)
QWEN3_5_QWEN3_32B_NPU_LAUNCHER = (
    REPO_ROOT / "examples/bpm_trainer/qwen3_5/run_qwen3_5_2b_bpm_lora_dapo_math_qwen3_32b_npu.sh"
)
QWEN3_5_GLM_Z1_LAUNCHER = (
    REPO_ROOT / "examples/bpm_trainer/qwen3_5/run_qwen3_5_2b_bpm_lora_dapo_math_glm_z1_9b.sh"
)
QWEN3_5_GLM_Z1_NPU_LAUNCHER = (
    REPO_ROOT / "examples/bpm_trainer/qwen3_5/run_qwen3_5_2b_bpm_lora_dapo_math_glm_z1_9b_npu.sh"
)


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
        STUDENT_PATH="/models/qwen3-vl-2b-thinking",
        TEACHER_PATH="/models/qwen3.5-27b",
    )
    assert result.returncode == 0, result.stderr
    return _compose(argv)


def test_recipe_uses_a_native_vllm_qwen3_5_teacher(recipe_config):
    assert OmniModelBase.peek_class("Qwen3VLForConditionalGeneration", "thinker") is Qwen3VLThinkerAdapter
    distillation = omega_conf_to_dataclass(recipe_config.distillation)
    [teacher] = distillation.teacher_models.values()
    assert type(teacher) is DistillationTeacherModelConfig
    assert teacher.model_path == "/models/qwen3.5-27b"
    assert teacher.inference.name == "vllm"
    assert teacher.inference.tensor_model_parallel_size == 4
    assert teacher.num_replicas == 1  # 4 teacher GPUs at TP=4
    assert teacher.inference.max_model_len == 32768
    assert teacher.inference.engine_kwargs["vllm"]["max_logprobs"] == 128
    assert not teacher.inference.enable_prefix_caching
    assert distillation.distillation_loss.loss_settings.use_topk


def test_recipe_keeps_the_qwen3_vl_student_on_native_vllm_with_thinking_enabled(recipe_config):
    assert recipe_config.actor_rollout_ref.model.path == "/models/qwen3-vl-2b-thinking"
    assert recipe_config.actor_rollout_ref.rollout.name == "vllm"
    assert "vllm_omni" not in recipe_config.actor_rollout_ref.rollout.engine_kwargs
    assert recipe_config.actor_rollout_ref.model.exclude_modules == ".*visual.*"
    assert recipe_config.data.apply_chat_template_kwargs.enable_thinking is True
    assert recipe_config.reward.custom_reward_function.path.endswith("/choice_reward.py")
    targets = list(recipe_config.actor_rollout_ref.model.target_modules)
    assert {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"} <= set(targets)


def test_recipe_defaults_to_hugging_face_model_ids_and_mmmu_pro_paths(tmp_path):
    result, argv = _launcher_argv(
        tmp_path,
        "trainer.total_epochs=1",
        STUDENT_PATH="",
        TEACHER_PATH="",
        TRAIN_FILE="",
        VAL_FILE="",
    )
    assert result.returncode == 0, result.stderr
    config = _compose(argv)
    assert config.actor_rollout_ref.model.path == "Qwen/Qwen3-VL-2B-Thinking"
    assert config.data.train_files.endswith("/data/mmmu_pro/train.parquet")
    assert config.data.val_files.endswith("/data/mmmu_pro/val.parquet")
    assert (config.trainer.n_gpus_per_node, config.distillation.n_gpus_per_node) == (4, 4)
    [teacher] = omega_conf_to_dataclass(config.distillation).teacher_models.values()
    assert teacher.model_path == "Qwen/Qwen3.5-27B"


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


def test_npu_variant_defaults_to_8_npus_and_adds_ascend_settings(tmp_path):
    result, argv = _launcher_argv(
        tmp_path,
        "trainer.total_epochs=1",
        launcher=NPU_LAUNCHER,
        TRAIN_GPUS="",
        TEACHER_GPUS="",
        STUDENT_TP="",
        TEACHER_TP="",
    )
    assert result.returncode == 0, result.stderr
    config = _compose(argv)
    assert config.trainer.device == "npu"
    student_vllm = config.actor_rollout_ref.rollout.engine_kwargs.vllm
    assert student_vllm["additional_config"]["weight_nz_mode"] == 0
    assert student_vllm["compilation_config"]["cudagraph_mode"] == "PIECEWISE"
    assert config.actor_rollout_ref.rollout.logprobs_mode == "raw_logprobs"
    assert list(config.trainer.logger) == ["console", "tensorboard"]
    assert (config.trainer.n_gpus_per_node, config.distillation.n_gpus_per_node) == (4, 4)
    [teacher] = omega_conf_to_dataclass(config.distillation).teacher_models.values()
    teacher_vllm = teacher.inference.engine_kwargs["vllm"]
    assert (teacher.inference.name, teacher.inference.tensor_model_parallel_size, teacher.num_replicas) == (
        "vllm",
        4,
        1,
    )
    assert teacher_vllm["additional_config"]["weight_nz_mode"] == 0
    assert teacher_vllm["compilation_config"]["cudagraph_mode"] == "PIECEWISE"
    assert teacher_vllm["max_logprobs"] == 128
    assert build_omni_distillation_actor_loss(config).keywords["bpm_config"].beta == 0.5
    assert config.trainer.total_epochs == 1


def test_recipe_preserves_paths_and_last_caller_override(tmp_path):
    result, argv = _launcher_argv(
        tmp_path,
        "actor_rollout_ref.rollout.n=4",
        "distillation.distillation_loss.use_task_rewards=true",
        launcher=NPU_LAUNCHER,
        STUDENT_PATH="/models/student with spaces",
        TEACHER_PATH="/models/teacher with spaces",
        TRAIN_FILE="/data/mmmu pro/train.parquet",
        VAL_FILE="/data/mmmu pro/val.parquet",
    )
    assert result.returncode == 0, result.stderr
    config = _compose(argv)
    assert config.actor_rollout_ref.model.path == "/models/student with spaces"
    assert config.distillation.teacher_models.teacher_model.model_path == "/models/teacher with spaces"
    assert config.data.train_files == "/data/mmmu pro/train.parquet"
    assert config.data.val_files == "/data/mmmu pro/val.parquet"
    assert config.actor_rollout_ref.rollout.n == 4
    assert config.distillation.distillation_loss.use_task_rewards is True


def test_npu_launcher_propagates_trainer_failure(tmp_path):
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    stub = stub_dir / "python3"
    stub.write_text("#!/usr/bin/env bash\nexit 37\n")
    stub.chmod(0o755)
    result = subprocess.run(
        ["bash", str(NPU_LAUNCHER)],
        env={**os.environ, "PATH": f"{stub_dir}:{os.environ['PATH']}"},
        cwd=REPO_ROOT,
        capture_output=True,
    )
    assert result.returncode == 37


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


def test_qwen3_5_dapo_math_qwen3_32b_recipe_defaults(tmp_path):
    assert OmniModelBase.peek_class("Qwen3_5ForConditionalGeneration", "thinker") is Qwen3_5ThinkerAdapter
    result, argv = _launcher_argv(
        tmp_path,
        "trainer.total_epochs=1",
        launcher=QWEN3_5_QWEN3_32B_LAUNCHER,
        STUDENT_PATH="",
        TEACHER_PATH="",
        TRAIN_FILE="",
        VAL_FILE="",
    )
    assert result.returncode == 0, result.stderr
    config = _compose(argv)
    assert config.actor_rollout_ref.model.path == "Qwen/Qwen3.5-2B"
    assert config.data.train_files.endswith("/data/dapo_math/train.parquet")
    val_files = list(config.data.val_files)
    assert len(val_files) == 2
    assert val_files[0].endswith("/data/dapo_math/math500.parquet")
    assert val_files[1].endswith("/data/dapo_math/aime26.parquet")
    assert config.data.apply_chat_template_kwargs.enable_thinking is True
    assert config.actor_rollout_ref.model.exclude_modules == ".*visual.*"
    targets = set(config.actor_rollout_ref.model.target_modules)
    assert {"q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj", "gate_proj"} <= targets
    assert (config.trainer.n_gpus_per_node, config.distillation.n_gpus_per_node) == (4, 4)

    distillation = omega_conf_to_dataclass(config.distillation)
    [teacher] = distillation.teacher_models.values()
    assert type(teacher) is DistillationTeacherModelConfig
    assert teacher.model_path == "Qwen/Qwen3-32B"
    assert (teacher.inference.name, teacher.inference.tensor_model_parallel_size, teacher.num_replicas) == (
        "vllm",
        4,
        1,
    )
    assert teacher.inference.engine_kwargs["vllm"]["max_logprobs"] == 128

    bpm = build_omni_distillation_actor_loss(config).keywords["bpm_config"]
    assert (bpm.beta, bpm.whitespace_mask, bpm.teacher_modalities) == (0.0, "indentation", [])
    assert bpm.teacher_chat_template_kwargs == {"enable_thinking": True}
    manager_fqn = config.actor_rollout_ref.rollout.agent.agent_loop_manager_class
    assert load_class_from_fqn(manager_fqn, "AgentLoopManager") is BPMAgentLoopManagerTQ


def test_qwen3_5_dapo_math_glm_z1_9b_recipe_defaults(tmp_path):
    result, argv = _launcher_argv(
        tmp_path,
        "trainer.total_epochs=1",
        launcher=QWEN3_5_GLM_Z1_LAUNCHER,
        STUDENT_PATH="",
        TEACHER_PATH="",
        TRAIN_FILE="",
        VAL_FILE="",
    )
    assert result.returncode == 0, result.stderr
    config = _compose(argv)
    assert config.actor_rollout_ref.model.path == "Qwen/Qwen3.5-2B"
    assert config.trainer.experiment_name == "qwen3_5_2b_lora_dapo_math_bpm_glm_z1_9b"
    assert (config.trainer.n_gpus_per_node, config.distillation.n_gpus_per_node) == (4, 4)

    distillation = omega_conf_to_dataclass(config.distillation)
    [teacher] = distillation.teacher_models.values()
    assert teacher.model_path == "zai-org/GLM-Z1-9B-0414"
    assert (teacher.inference.name, teacher.inference.tensor_model_parallel_size, teacher.num_replicas) == (
        "vllm",
        1,
        4,
    )

    bpm = build_omni_distillation_actor_loss(config).keywords["bpm_config"]
    assert (bpm.beta, bpm.whitespace_mask, bpm.teacher_modalities) == (0.0, "indentation", [])
    assert bpm.teacher_chat_template_kwargs == {}


@pytest.mark.parametrize(
    ("launcher", "expected_teacher", "expected_tp", "expected_replicas", "expected_exp"),
    [
        (
            QWEN3_5_QWEN3_32B_NPU_LAUNCHER,
            "Qwen/Qwen3-32B",
            4,
            1,
            "qwen3_5_2b_lora_dapo_math_bpm_qwen3_32b_npu",
        ),
        (
            QWEN3_5_GLM_Z1_NPU_LAUNCHER,
            "zai-org/GLM-Z1-9B-0414",
            1,
            4,
            "qwen3_5_2b_lora_dapo_math_bpm_glm_z1_9b_npu",
        ),
    ],
)
def test_qwen3_5_dapo_math_npu_variants_default_to_4_plus_4_npus(
    tmp_path, launcher, expected_teacher, expected_tp, expected_replicas, expected_exp
):
    result, argv = _launcher_argv(
        tmp_path,
        "trainer.total_epochs=1",
        launcher=launcher,
        TRAIN_GPUS="",
        TEACHER_GPUS="",
        STUDENT_TP="",
        TEACHER_TP="",
    )
    assert result.returncode == 0, result.stderr
    config = _compose(argv)
    assert config.trainer.device == "npu"
    assert config.trainer.experiment_name == expected_exp
    assert (config.trainer.n_gpus_per_node, config.distillation.n_gpus_per_node) == (4, 4)
    assert config.actor_rollout_ref.rollout.logprobs_mode == "raw_logprobs"
    assert list(config.trainer.logger) == ["console", "tensorboard"]
    student_vllm = config.actor_rollout_ref.rollout.engine_kwargs.vllm
    assert student_vllm["additional_config"]["weight_nz_mode"] == 0
    assert student_vllm["compilation_config"]["cudagraph_mode"] == "PIECEWISE"

    [teacher] = omega_conf_to_dataclass(config.distillation).teacher_models.values()
    assert teacher.model_path == expected_teacher
    assert (teacher.inference.name, teacher.inference.tensor_model_parallel_size, teacher.num_replicas) == (
        "vllm",
        expected_tp,
        expected_replicas,
    )
    teacher_vllm = teacher.inference.engine_kwargs["vllm"]
    assert teacher_vllm["additional_config"]["weight_nz_mode"] == 0
    assert teacher_vllm["compilation_config"]["cudagraph_mode"] == "PIECEWISE"
    assert teacher_vllm["max_logprobs"] == 128
