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
"""BPM distillation loss on the actor.

Per row the student distribution is projected onto the target's explicit cells plus one
complement cell (``p~`` of the paper's appendix) and compared with the packed BPM target
under ``D_beta`` (Eq. 7): forward KL at ``beta=0``, generalized JSD for ``0 < beta < 1``
and skew reverse KL at ``beta=1``. Stop-bridge and forced-delta rows always train under
forward KL. Aggregation over all response tokens gives Eq. 9.

The loss plugs into verl's distillation path: ``"bpm"`` is registered as a logits-level
loss (``use_topk=True``), so the engine hands the student logits to
:func:`bpm_distillation_ppo_loss`; everything else is verl's ``distillation_ppo_loss``.
Divergence formulas follow the official BPM implementation
(``slime_plugins/bpm/loss/bpm_kernels.py``).
"""

from functools import partial
from typing import Any, Callable, Optional

import torch
import torch.utils.checkpoint
from tensordict import TensorDict
from verl.trainer.distillation import distillation_ppo_loss
from verl.trainer.distillation.losses import DistillationLossSettings, register_distillation_loss
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.config import ActorConfig, DistillationConfig
from verl.workers.utils.padding import no_padding_2_padding

from verl_omni.trainer.omni.bpm.alignment import RowKind
from verl_omni.trainer.omni.bpm.encoding import unpack_targets
from verl_omni.trainer.omni.bpm.targets import target_width
from verl_omni.trainer.omni.omni_algos import register_omni_distillation_actor_loss
from verl_omni.workers.config.omni import BPMConfig

__all__ = ["bpm_distillation_ppo_loss", "bpm_logits_loss", "bpm_row_losses", "build_bpm_actor_loss"]

_DIVERGENCE_KINDS = (
    RowKind.ONE_TO_ONE,
    RowKind.ONE_TO_N_HEAD,
    RowKind.ONE_TO_N_INTERIOR,
    RowKind.N_TO_ONE,
    RowKind.M_TO_N,
)
_FSDP_STRATEGIES = {"fsdp", "fsdp2", "veomni"}
_EPS = 1e-12
_BPM_AGENT_LOOP_MANAGER = "verl_omni.trainer.omni.bpm.agent_loop.BPMAgentLoopManagerTQ"


def _expected_target_width(distillation_config: Optional[DistillationConfig]) -> Optional[int]:
    if distillation_config is None:
        return None
    loss_config = getattr(distillation_config, "distillation_loss", None)
    topk = getattr(loss_config, "topk", None) if loss_config is not None else None
    return None if topk is None else 1 + target_width(int(topk))


def _is_content_kind(kinds: torch.Tensor) -> torch.Tensor:
    # plain comparisons instead of torch.isin, which not every accelerator backend implements
    return torch.stack([kinds == kind for kind in _DIVERGENCE_KINDS]).any(dim=0)


def _xlogy_ratio(weight: torch.Tensor, log_weight: torch.Tensor, log_ref: torch.Tensor) -> torch.Tensor:
    """``sum weight * (log_weight - log_ref)`` over cells, with ``0 * log 0 = 0``."""
    return torch.where(weight > 0, weight * (log_weight - log_ref), torch.zeros_like(weight)).sum(-1)


def _chunk_row_losses(
    logits: torch.Tensor,
    cell_ids: torch.Tensor,
    cell_probs: torch.Tensor,
    other: torch.Tensor,
    kinds: torch.Tensor,
    beta: float,
    rkl_lambda: float,
    train_stop: bool,
) -> torch.Tensor:
    logits = logits.float()
    log_z = torch.logsumexp(logits, dim=-1, keepdim=True)
    explicit = cell_probs > 0
    cell_logp = torch.gather(logits, -1, cell_ids) - log_z  # [n, W]
    sentinel = torch.finfo(logits.dtype).min
    # log p_other from the complement logits so it stays exact and differentiable as p_in -> 1.
    dummy_column = logits.shape[1]
    cell_index = torch.where(explicit, cell_ids.clamp_min(0), torch.full_like(cell_ids, dummy_column))
    explicit_mask = logits.new_zeros((logits.shape[0], dummy_column + 1), dtype=torch.bool)
    mask_rows = torch.arange(logits.shape[0], device=logits.device).unsqueeze(1).expand_as(cell_index)
    explicit_mask[mask_rows, cell_index] = True
    complement_logits = logits.masked_fill(explicit_mask[:, :-1], sentinel)
    log_p_other = torch.logsumexp(complement_logits, dim=-1) - log_z.squeeze(-1)

    target = torch.cat([torch.where(explicit, cell_probs.float(), 0.0), other.float().unsqueeze(-1)], dim=-1)
    log_p = torch.cat([torch.where(explicit, cell_logp, 0.0), log_p_other.unsqueeze(-1)], dim=-1)
    student = torch.where(torch.cat([explicit, torch.ones_like(explicit[:, :1])], dim=-1), log_p.exp(), 0.0)
    log_target = torch.log(target.clamp_min(_EPS))

    forward_kl = _xlogy_ratio(target, log_target, log_p)
    if beta == 0.0:
        divergence = forward_kl
    elif beta < 1.0:
        mixture = beta * target + (1.0 - beta) * student
        log_mixture = torch.log(mixture.clamp_min(_EPS))
        divergence = beta * _xlogy_ratio(target, log_target, log_mixture) + (1.0 - beta) * _xlogy_ratio(
            student, log_p, log_mixture
        )
    else:
        skewed = (1.0 - rkl_lambda) * target + rkl_lambda * student
        divergence = _xlogy_ratio(student, log_p, torch.log(skewed.clamp_min(_EPS)))

    zeros = torch.zeros_like(forward_kl)
    content = _is_content_kind(kinds)
    losses = torch.where(content, divergence, zeros)
    losses = torch.where(kinds == RowKind.FORCED_DELTA, forward_kl, losses)
    if train_stop:
        losses = torch.where(kinds == RowKind.STOP_BRIDGE, forward_kl, losses)
    return losses


def bpm_row_losses(
    logits: torch.Tensor,
    cell_ids: torch.Tensor,
    cell_probs: torch.Tensor,
    other: torch.Tensor,
    kinds: torch.Tensor,
    bpm_config: BPMConfig,
) -> torch.Tensor:
    """Per-row BPM divergence between the student and the packed target.

    Args:
        logits: ``(N, V)`` student logits over the full vocabulary.
        cell_ids: int64 ``(N, W)`` explicit target ids; cells with probability 0 are padding.
        cell_probs: float ``(N, W)`` target probabilities of the explicit cells.
        other: float ``(N,)`` complement mass.
        kinds: int ``(N,)`` :class:`RowKind` per row; rows outside the trained kinds get loss 0.
        bpm_config: BPM settings (divergence axis, stop handling, chunk size).

    Returns:
        torch.Tensor: float32 ``(N,)`` per-row loss.
    """
    chunk = partial(
        _chunk_row_losses,
        beta=bpm_config.beta,
        rkl_lambda=bpm_config.rkl_lambda,
        train_stop=bpm_config.stop_bridge == "bridge",
    )
    parts = []
    for start in range(0, logits.shape[0], bpm_config.loss_row_chunk):
        rows = slice(start, start + bpm_config.loss_row_chunk)
        args = (logits[rows], cell_ids[rows], cell_probs[rows], other[rows], kinds[rows])
        if torch.is_grad_enabled() and logits.requires_grad:
            # recompute the fp32 copy of the logits in backward instead of keeping it
            parts.append(torch.utils.checkpoint.checkpoint(chunk, *args, use_reentrant=False))
        else:
            parts.append(chunk(*args))
    if not parts:
        return logits.new_zeros((0,), dtype=torch.float32)
    return torch.cat(parts)


def _split_teacher_fields(
    data: TensorDict,
    strategy: str,
    data_format: str,
    *,
    quant_align_size: Optional[int] = None,
    min_local_rows: Optional[int] = None,
    cp_layout: str = "zigzag",
    local_cp_size: Optional[int] = None,
    pad_to_length_bucket: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lay the packed teacher fields out like the student logits on this rank."""
    packed_ids, packed_probs = data["teacher_ids"], data["teacher_logprobs"]
    if strategy in _FSDP_STRATEGIES:
        if pad_to_length_bucket is not None:
            raise NotImplementedError("BPM teacher fields do not support pad_to_length_bucket under FSDP.")
        from verl.utils.ulysses import get_ulysses_sequence_parallel_world_size, slice_input_tensor

        packed_ids, packed_probs = packed_ids.values().unsqueeze(0), packed_probs.values().unsqueeze(0)
        if get_ulysses_sequence_parallel_world_size() > 1:
            packed_ids, packed_probs = slice_input_tensor(packed_ids, dim=1), slice_input_tensor(packed_probs, dim=1)
        return packed_ids, packed_probs
    if strategy == "megatron":
        from megatron.core import parallel_state
        from verl.models.mcore.util import preprocess_bshd_engine, preprocess_thd_engine

        if parallel_state.get_tensor_model_parallel_world_size() > 1:
            raise NotImplementedError("BPM needs full-vocabulary student logits; use tensor_model_parallel_size=1.")
        if data_format == "thd":
            thd_kwargs = dict(
                quant_align_size=quant_align_size,
                min_local_rows=min_local_rows,
                pad_to_length_bucket=pad_to_length_bucket,
                local_cp_size=local_cp_size,
                cp_layout=cp_layout,
            )
            return (
                preprocess_thd_engine(packed_ids, pre_process=True, **thd_kwargs)[0],
                preprocess_thd_engine(packed_probs, pre_process=True, **thd_kwargs)[0],
            )
        use_fp8_padding = quant_align_size is not None
        return (
            preprocess_bshd_engine(packed_ids, pre_process=True, use_fp8_padding=use_fp8_padding)[0],
            preprocess_bshd_engine(packed_probs, pre_process=True, use_fp8_padding=use_fp8_padding)[0],
        )
    raise NotImplementedError(f"BPM does not support actor strategy {strategy!r}.")


def bpm_logits_loss(
    config: ActorConfig,
    bpm_config: BPMConfig,
    data: TensorDict,
    student_logits: torch.Tensor,
    data_format: str,
    *,
    quant_align_size: Optional[int] = None,
    min_local_rows: Optional[int] = None,
    cp_layout: str = "zigzag",
    local_cp_size: Optional[int] = None,
    pad_to_length_bucket: Optional[int] = None,
    expected_target_width: Optional[int] = None,
) -> dict[str, torch.Tensor]:
    """Logits-processor stage: per-token BPM loss and diagnostics.

    Args:
        config: Actor config; ``strategy`` selects the sequence layout.
        bpm_config: BPM settings.
        data: Micro-batch with nested ``teacher_ids`` / ``teacher_logprobs`` packed by
            :func:`verl_omni.trainer.omni.bpm.encoding.pack_targets`.
        student_logits: ``(B, T_local, V)`` student logits on this rank.
        data_format: ``"thd"`` or ``"bshd"`` (Megatron only).
        quant_align_size: Low-precision packed-length alignment used by Megatron.
        min_local_rows: Dynamic context-parallel minimum local rows used by Megatron.
        cp_layout: Context-parallel THD row layout used by Megatron.
        local_cp_size: Dynamic context-parallel group size used by Megatron.
        pad_to_length_bucket: Static packed-length bucket used by Megatron.
        expected_target_width: Expected ``teacher_ids`` / ``teacher_logprobs`` width.

    Returns:
        dict[str, torch.Tensor]: ``(B, T_local)`` tensors ``distillation_losses``, ``bpm_row_kind``
        and ``bpm_q_other``.
    """
    packed_ids, packed_probs = _split_teacher_fields(
        data,
        config.strategy,
        data_format,
        quant_align_size=quant_align_size,
        min_local_rows=min_local_rows,
        cp_layout=cp_layout,
        local_cp_size=local_cp_size,
        pad_to_length_bucket=pad_to_length_bucket,
    )
    if expected_target_width is not None and packed_ids.shape[-1] != expected_target_width:
        raise ValueError(
            f"BPM teacher fields have width {packed_ids.shape[-1]}, but packed BPM targets need "
            f"{expected_target_width}; set actor_rollout_ref.rollout.agent.agent_loop_manager_class="
            f"{_BPM_AGENT_LOOP_MANAGER}."
        )
    if packed_ids.shape[:2] != student_logits.shape[:2]:
        raise ValueError(
            f"BPM targets {tuple(packed_ids.shape[:2])} do not match student logits {tuple(student_logits.shape[:2])}."
        )
    kinds, other, cell_ids, cell_probs = unpack_targets(packed_ids, packed_probs)
    batch, length, vocab = student_logits.shape
    losses = bpm_row_losses(
        student_logits.reshape(batch * length, vocab),
        cell_ids.reshape(batch * length, -1),
        cell_probs.reshape(batch * length, -1),
        other.reshape(-1),
        kinds.reshape(-1),
        bpm_config,
    )
    return {
        "distillation_losses": losses.view(batch, length),
        "bpm_row_kind": kinds.to(torch.float32),
        "bpm_q_other": other.to(torch.float32).detach(),
    }


@register_distillation_loss(DistillationLossSettings(names=["bpm"], use_topk=True))  # type: ignore[arg-type]
def compute_bpm_distillation_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    model_output: dict,
    data: TensorDict,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Final stage: response-aligned BPM losses and the row-kind census.

    Returns:
        tuple: float ``(bsz, resp_len)`` losses (zero on untrained rows, which still count in
        the token-mean normalizer) and metrics.
    """
    losses = no_padding_2_padding(model_output["distillation_losses"], data)
    kinds = no_padding_2_padding(model_output["bpm_row_kind"], data).round().long()
    other = no_padding_2_padding(model_output["bpm_q_other"], data)
    response_mask = data["response_mask"]
    response_mask = (response_mask.to_padded_tensor(0) if response_mask.is_nested else response_mask).bool()
    num_tokens = response_mask.sum().clamp_min(1)

    metrics: dict[str, Any] = {}
    for kind in RowKind:
        share = ((kinds == kind) & response_mask).sum() / num_tokens
        metrics[f"distillation/bpm_rows_{kind.name.lower()}"] = share.item()
    trained = response_mask & _is_content_kind(kinds)
    if trained.any():
        metrics["distillation/bpm_q_other"] = other[trained].mean().item()
    return losses, metrics


def bpm_distillation_ppo_loss(
    config: ActorConfig,
    distillation_config: DistillationConfig,
    bpm_config: BPMConfig,
    model_output: dict = None,
    data: TensorDict = None,
    dp_group=None,
    student_logits: torch.Tensor = None,
    student_topk_log_probs: torch.Tensor = None,
    data_format: str = "thd",
    quant_align_size: Optional[int] = None,
    min_local_rows: Optional[int] = None,
    cp_layout: str = "zigzag",
    local_cp_size: Optional[int] = None,
    pad_to_length_bucket: Optional[int] = None,
):
    """Actor loss for ``loss_mode=bpm``: BPM in the logits processor, verl's distillation loss after."""
    if student_topk_log_probs is not None:
        raise ValueError("BPM requires full student logits; set actor_rollout_ref.model.use_fused_kernels=false.")
    if student_logits is not None:
        return bpm_logits_loss(
            config,
            bpm_config,
            data,
            student_logits,
            data_format,
            quant_align_size=quant_align_size,
            min_local_rows=min_local_rows,
            cp_layout=cp_layout,
            local_cp_size=local_cp_size,
            pad_to_length_bucket=pad_to_length_bucket,
            expected_target_width=_expected_target_width(distillation_config),
        )
    return distillation_ppo_loss(config, distillation_config, model_output, data, dp_group)


@register_omni_distillation_actor_loss("bpm")
def build_bpm_actor_loss(config) -> Callable:
    """Build the actor loss for ``loss_mode=bpm`` from the full trainer config.

    Raises:
        ValueError: If the run would normalize, scale, clamp, or bypass the BPM objective.
    """
    actor_config: ActorConfig = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    distillation_config: DistillationConfig = omega_conf_to_dataclass(config.distillation)
    bpm_config: BPMConfig = omega_conf_to_dataclass(config.bpm)
    loss_config = distillation_config.distillation_loss
    if actor_config.loss_agg_mode != "token-mean":
        raise ValueError(
            "BPM normalizes by all response tokens (Eq. 9); set actor_rollout_ref.actor.loss_agg_mode=token-mean, "
            f"got {actor_config.loss_agg_mode!r}."
        )
    if loss_config.loss_max_clamp is not None:
        raise ValueError("BPM losses must not be clamped; set distillation.distillation_loss.loss_max_clamp=null.")
    if loss_config.use_policy_gradient:
        raise ValueError("BPM is a supervised loss; set distillation.distillation_loss.use_policy_gradient=false.")
    rollout = config.actor_rollout_ref.rollout
    agent_config = rollout.get("agent", {}) if hasattr(rollout, "get") else getattr(rollout, "agent", {})
    agent_manager = agent_config.get("agent_loop_manager_class") if agent_config else None
    if agent_manager != _BPM_AGENT_LOOP_MANAGER:
        raise ValueError(
            "BPM targets are built by the BPM agent loop; set "
            f"+actor_rollout_ref.rollout.agent.agent_loop_manager_class={_BPM_AGENT_LOOP_MANAGER}, "
            f"got {agent_manager!r}."
        )
    if config.actor_rollout_ref.model.get("use_fused_kernels", False):
        raise ValueError("BPM requires full student logits; set actor_rollout_ref.model.use_fused_kernels=false.")
    rollout_temperature = config.actor_rollout_ref.rollout.get("temperature", 1.0)
    if rollout_temperature != 1.0:
        raise ValueError(
            "BPM scores teacher prompt_logprobs at temperature 1.0 while the actor divides student logits by "
            f"actor_rollout_ref.rollout.temperature; set it to 1.0, got {rollout_temperature!r}."
        )
    return partial(
        bpm_distillation_ppo_loss,
        config=actor_config,
        distillation_config=distillation_config,
        bpm_config=bpm_config,
    )
