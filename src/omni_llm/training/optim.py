"""GPU optimizer split, cosine LR schedule, and Looped-core curriculum helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from omni_llm.model.modeling_omni import OmniForCausalLM

_NO_DECAY_LEAF_NAMES = frozenset({"bias", "loop_embed", "loop_gate", "beta"})

DEFAULT_LOOP_CURRICULUM: tuple[tuple[float, int], ...] = (
    (0.15, 1),
    (0.40, 2),
    (1.0, 3),
)


def _is_no_decay_param(name: str, param: torch.nn.Parameter) -> bool:
    if param.ndim != 2:
        return True
    leaf = name.rsplit(".", 1)[-1]
    if leaf in _NO_DECAY_LEAF_NAMES:
        return True
    if "norm" in name:
        return True
    return False


def build_gpu_optimizer(
    model: OmniForCausalLM,
    lr: float,
    weight_decay: float = 0.1,
    use_8bit: bool = False,
) -> torch.optim.Optimizer:
    """Build GPU AdamW (or bitsandbytes ``AdamW8bit`` on CUDA) with strict weight-decay split.

    Applies ``weight_decay`` strictly to 2D GPU weight matrices. Biases, norms,
    ``loop_embed``, ``loop_gate``, ``beta``, scalars, and depthwise conv weights
    are placed in the ``weight_decay=0.0`` group.
    """
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    seen_ids: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        if _is_no_decay_param(name, param):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups: list[dict[str, object]] = []
    if decay_params:
        param_groups.append({"params": decay_params, "weight_decay": float(weight_decay)})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "weight_decay": 0.0})

    on_cuda = any(p.is_cuda for p in decay_params) or any(p.is_cuda for p in no_decay_params)
    if use_8bit and on_cuda:
        try:
            import bitsandbytes as bnb  # type: ignore[import-untyped]

            return bnb.optim.AdamW8bit(param_groups, lr=float(lr), betas=(0.9, 0.95), eps=1e-8)
        except ImportError:
            pass

    return torch.optim.AdamW(param_groups, lr=float(lr), betas=(0.9, 0.95), eps=1e-8)


def get_cosine_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Linear warmup followed by cosine decay from ``max_lr`` down to ``min_lr``."""
    max_lr_f = float(max_lr)
    min_lr_f = float(min_lr)
    total = int(total_steps)
    warmup = max(0, int(warmup_steps))
    cur = max(0, int(step))

    if total <= 0:
        return min_lr_f
    if warmup > 0 and cur < warmup:
        return max_lr_f * float(cur + 1) / float(warmup)
    if cur >= total:
        return min_lr_f

    decay_steps = max(1, total - warmup)
    progress = min(1.0, max(0.0, float(cur - warmup) / float(decay_steps)))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_f + coeff * (max_lr_f - min_lr_f))


def get_curriculum_loops(
    step: int,
    total_steps: int,
    schedule: Sequence[tuple[float, int]] = DEFAULT_LOOP_CURRICULUM,
) -> int:
    """Return the looped-core recurrence depth for ``step`` under ``schedule``."""
    if not schedule:
        raise ValueError("schedule must be non-empty")
    total = int(total_steps)
    if total <= 0:
        return int(schedule[-1][1])

    frac = float(step) / float(total)
    for until_frac, num_loops in schedule:
        if frac < float(until_frac):
            return int(num_loops)
    return int(schedule[-1][1])
