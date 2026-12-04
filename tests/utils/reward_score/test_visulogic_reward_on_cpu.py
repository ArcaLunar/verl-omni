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
"""Check that VisuLogic rewards only a single correct final option."""

import pytest

from verl_omni.utils.reward_score.visulogic_reward import compute_score


@pytest.mark.parametrize(
    "response",
    [
        "<answer>B</answer>",
        "<think>A seems plausible, but C is wrong.</think><answer> B </answer>",
        "Reasoning with prefilled thinking.</think>\n<answer>b</answer>",
        "<think><answer>A</answer></think><answer>B</answer>",
    ],
)
def test_correct_final_option(response):
    assert compute_score(response, "B", data_source="visulogic", extra_info={}) == {
        "score": 1.0,
        "accuracy": 1.0,
        "valid_answer": 1.0,
    }


@pytest.mark.parametrize(
    "response",
    [
        "B",
        "<think>The answer is B</think>",
        "<answer>A or B</answer>",
        "<answer>A B C D</answer>",
        "<answer>B</answer><answer>B</answer>",
        "<answer>B</answer><answer>",
        "<answer>B</answer> Actually, A.",
        "<think>Still reasoning <answer>B</answer>",
        "<answer>E</answer>",
        "<answer>B",
        "",
    ],
)
def test_invalid_answers_cannot_earn_task_reward(response):
    score = compute_score(response, "B")
    assert score == {"score": 0.0, "accuracy": 0.0, "valid_answer": 0.0}


def test_correct_format_with_wrong_option_earns_zero():
    assert compute_score("<answer>A</answer>", "B") == {"score": 0.0, "accuracy": 0.0, "valid_answer": 1.0}


def test_invalid_ground_truth_is_a_data_error():
    with pytest.raises(ValueError, match="ground_truth"):
        compute_score("<answer>B</answer>", "A or B")
