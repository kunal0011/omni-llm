"""Paired Sparse Mixture-of-Experts with per-loop aux-loss-free bias and router z-loss."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from omni_llm.model.configuration_omni import OmniConfig


class SwiGLUExpert(nn.Module):
    """Bias-free SwiGLU feed-forward expert."""

    def __init__(self, d_model: int, d_exp: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_exp = int(d_exp)
        self.gate_proj = nn.Linear(self.d_model, self.d_exp, bias=False)
        self.up_proj = nn.Linear(self.d_model, self.d_exp, bias=False)
        self.down_proj = nn.Linear(self.d_exp, self.d_model, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class PairedSparseMoE(nn.Module):
    """Sparse MoE layer supporting paired Group A/B routing and global top-k ablation.

    In ``paired`` mode, each token selects exactly one expert from Group A
    (``0 .. E/2 - 1``) and one from Group B (``E/2 .. E - 1``) using
    ``sigmoid(logits) + expert_bias``. Selected weights are initialized to exact
    unit weight ``1.0`` via ``1.0 + gate_scale * (2 * p - 1)`` with scalar
    ``gate_scale = 0.0`` so upcycled dense-MLP splits match identically at step 0.

    Load balancing uses a non-differentiable ``expert_bias`` buffer updated
    after each optimizer step via :meth:`update_expert_bias`. Looped core layers
    maintain one bias/counter slot per loop iteration; prelude and coda layers
    maintain a single slot.
    """

    expert_bias: Tensor
    _expert_counts: Tensor
    _token_counts: Tensor

    def __init__(self, config: OmniConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_core = config.is_core_layer(self.layer_idx)

        self.hidden_size = int(config.hidden_size)
        self.num_experts = int(config.num_experts)
        self.expert_intermediate_size = int(config.expert_intermediate_size)
        self.top_k = int(config.top_k)
        self.routing_mode = str(config.routing_mode)
        self.router_bias_gamma = float(config.router_bias_gamma)
        self.router_z_loss_coef = float(config.router_z_loss_coef)
        self.max_loops = int(config.max_loops)
        self.num_bias_slots = self.max_loops if self.is_core else 1

        if self.routing_mode == "paired":
            if self.num_experts % 2 != 0:
                raise ValueError(
                    f"paired routing_mode requires an even num_experts, got {self.num_experts}"
                )
            if self.top_k != 2:
                raise ValueError(f"paired routing_mode requires top_k == 2, got {self.top_k}")
        elif self.routing_mode != "global":
            raise ValueError(f"routing_mode must be 'paired' or 'global', got {self.routing_mode!r}")

        self.router = nn.Linear(self.hidden_size, self.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(self.hidden_size, self.expert_intermediate_size) for _ in range(self.num_experts)]
        )
        self.gate_scale = nn.Parameter(torch.zeros(()))

        # Non-differentiable per-loop (for core) or single-slot (for prelude/coda) bias and counters.
        self.register_buffer(
            "expert_bias",
            torch.zeros(self.num_bias_slots, self.num_experts, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "_expert_counts",
            torch.zeros(self.num_bias_slots, self.num_experts, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "_token_counts",
            torch.zeros(self.num_bias_slots, dtype=torch.int64),
            persistent=False,
        )

    def _apply(self, fn, recurse: bool = True):  # type: ignore[override]
        prev_bias = self.expert_bias
        super()._apply(fn, recurse=recurse)
        # Keep expert_bias pinned in fp32 across floating-point .to(dtype=...) casts
        # while still honoring any device transfer performed by fn.
        if self.expert_bias.dtype != torch.float32:
            self.expert_bias = prev_bias.to(device=self.expert_bias.device, dtype=torch.float32)
        return self

    def _resolve_bias_slot(self, loop_idx: int) -> int:
        if not self.is_core:
            return 0
        slot = int(loop_idx)
        if not (0 <= slot < self.max_loops):
            raise ValueError(f"loop_idx ({slot}) must be in [0, max_loops={self.max_loops})")
        return slot

    def _route(self, logits_f32: Tensor, slot: int) -> tuple[Tensor, Tensor]:
        scores = torch.sigmoid(logits_f32) + self.expert_bias[slot].float()

        if self.routing_mode == "paired":
            half = self.num_experts // 2
            idx_a = scores[:, :half].argmax(dim=-1)
            idx_b = scores[:, half:].argmax(dim=-1) + half
            selected_indices = torch.stack((idx_a, idx_b), dim=-1)
            selected_logits = logits_f32.gather(dim=-1, index=selected_indices)
            probs = torch.softmax(selected_logits, dim=-1)
            selected_weights = 1.0 + self.gate_scale.float() * (2.0 * probs - 1.0)
            return selected_indices, selected_weights

        selected_indices = torch.topk(scores, k=self.top_k, dim=-1).indices
        selected_logits = logits_f32.gather(dim=-1, index=selected_indices)
        probs = torch.softmax(selected_logits, dim=-1)
        selected_weights = 1.0 + self.gate_scale.float() * (float(self.top_k) * probs - 1.0)
        return selected_indices, selected_weights

    def forward(self, hidden_states: Tensor, loop_idx: int = 0) -> tuple[Tensor, Tensor]:
        slot = self._resolve_bias_slot(loop_idx)
        orig_shape = hidden_states.shape
        flat_x = hidden_states.reshape(-1, orig_shape[-1])
        num_tokens = flat_x.shape[0]

        logits = self.router(flat_x)
        logits_f32 = logits.float()

        if num_tokens == 0:
            z_loss = logits_f32.sum() * 0.0
            return hidden_states.clone(), z_loss

        z_loss = self.router_z_loss_coef * torch.logsumexp(logits_f32, dim=-1).pow(2).mean()
        selected_indices, selected_weights = self._route(logits_f32, slot)

        flat_experts = selected_indices.reshape(-1)
        flat_weights = selected_weights.reshape(-1)
        flat_tokens = torch.arange(num_tokens, device=flat_x.device).repeat_interleave(
            selected_indices.shape[1]
        )

        # Single sort + single bincount + single host split-size read (replaces 16 torch.nonzero syncs).
        order = torch.argsort(flat_experts, stable=False)
        sorted_experts = flat_experts.index_select(0, order)
        sorted_tokens = flat_tokens.index_select(0, order)
        sorted_weights = flat_weights.index_select(0, order)
        counts = torch.bincount(sorted_experts, minlength=self.num_experts)

        if self.training:
            with torch.no_grad():
                self._expert_counts[slot].add_(counts.to(self._expert_counts.dtype))
                self._token_counts[slot].add_(int(num_tokens))

        split_sizes = counts.tolist()
        sorted_x = flat_x.index_select(0, sorted_tokens)
        chunks_x = sorted_x.split(split_sizes, dim=0)
        chunks_w = sorted_weights.split(split_sizes, dim=0)

        out_chunks: list[Tensor] = []
        active_tokens: list[Tensor] = []
        token_chunks = sorted_tokens.split(split_sizes, dim=0)
        for expert_idx, count in enumerate(split_sizes):
            if count == 0:
                continue
            expert_out = self.experts[expert_idx](chunks_x[expert_idx])
            weights = chunks_w[expert_idx].to(expert_out.dtype).unsqueeze(-1)
            out_chunks.append((expert_out * weights).to(flat_x.dtype))
            active_tokens.append(token_chunks[expert_idx])

        out = torch.zeros_like(flat_x)
        if out_chunks:
            out.index_add_(0, torch.cat(active_tokens, dim=0), torch.cat(out_chunks, dim=0))

        return out.reshape(orig_shape), z_loss

    def update_expert_bias(self, gamma: float | None = None) -> None:
        """Apply sign-based aux-loss-free bias updates and reset accumulated counts."""
        step_gamma = self.router_bias_gamma if gamma is None else float(gamma)

        with torch.no_grad():
            for slot in range(self.num_bias_slots):
                token_count = int(self._token_counts[slot].item())
                if token_count <= 0:
                    continue

                tokens = torch.tensor(token_count, dtype=torch.float32, device=self.expert_bias.device)
                counts = self._expert_counts[slot].to(torch.float32)
                if self.routing_mode == "paired":
                    half = self.num_experts // 2
                    target_load = 1.0 / float(half)
                    actual_a = counts[:half] / tokens
                    actual_b = counts[half:] / tokens
                    self.expert_bias[slot, :half].add_(step_gamma * torch.sign(target_load - actual_a))
                    self.expert_bias[slot, half:].add_(step_gamma * torch.sign(target_load - actual_b))
                else:
                    target_load = float(self.top_k) / float(self.num_experts)
                    actual = counts / tokens
                    self.expert_bias[slot].add_(step_gamma * torch.sign(target_load - actual))

                self._expert_counts[slot].zero_()
                self._token_counts[slot].zero_()
