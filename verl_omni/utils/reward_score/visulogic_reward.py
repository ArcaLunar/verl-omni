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
"""Binary VisuLogic option reward for image-in, text-out training."""

import re


def compute_score(solution_str: str, ground_truth: str, **kwargs) -> dict[str, float]:
    """Score one unambiguous final <answer>A-D</answer>, ignoring thinking.

    Args:
        solution_str: Decoded student response, possibly without the prefilled <think>.
        ground_truth: Single correct option letter A-D.
        **kwargs: Unused reward-manager metadata.

    Returns:
        Binary correctness score and answer-format diagnostic. Format alone earns no reward.
    """
    answer = str(ground_truth).strip().upper()
    if answer not in {"A", "B", "C", "D"}:
        raise ValueError(f"VisuLogic ground_truth must be a single A-D option, got {ground_truth!r}.")
    response = solution_str or ""
    unfinished_think = "<think>" in response and "</think>" not in response
    response = response.rsplit("</think>", 1)[-1]
    matches = re.findall(r"<answer>\s*([A-Da-d])\s*</answer>", response)
    valid = (
        not unfinished_think
        and len(matches) == 1
        and response.count("<answer>") == 1
        and response.count("</answer>") == 1
        and response.rstrip().endswith("</answer>")
    )
    correct = valid and matches[0].upper() == answer
    return {"score": float(correct), "accuracy": float(correct), "valid_answer": float(valid)}
