"""Hybrid local/global Grouped-Query Attention, QK-Norm, RoPE, and LogicalKVCache."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

if TYPE_CHECKING:
    from omni_llm.model.configuration_omni import OmniConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with fp32 variance accumulation."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.hidden_size))

    def forward(self, hidden_states: Tensor) -> Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        normed = x * torch.rsqrt(variance + self.eps)
        return normed.to(input_dtype) * self.weight.to(input_dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embedding (half-rotation convention)."""

    inv_freq: Tensor
    _cos_cached: Tensor
    _sin_cached: Tensor

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int,
        theta: float = 1_000_000.0,
    ) -> None:
        super().__init__()
        head_dim = int(head_dim)
        max_position_embeddings = int(max_position_embeddings)
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"head_dim must be a positive even integer, got {head_dim}")
        if max_position_embeddings < 1:
            raise ValueError(
                f"max_position_embeddings must be >= 1, got {max_position_embeddings}"
            )

        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.theta = float(theta)

        inv_freq, cos, sin = self._compute_cache(max_position_embeddings, device=torch.device("cpu"))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos_cached = cos
        self._sin_cached = sin

    def _compute_cache(self, seq_len: int, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
        inv_freq = 1.0 / (
            self.theta
            ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim)
        )
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return inv_freq, emb.cos(), emb.sin()

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        inv_freq, cos, sin = self._compute_cache(seq_len, device=device)
        if not self._same_device(self.inv_freq.device, device) or self.inv_freq.dtype != torch.float32:
            self._buffers["inv_freq"] = inv_freq
        self._cos_cached = cos
        self._sin_cached = sin

    def _apply(self, fn, recurse: bool = True):  # type: ignore[override]
        prev_inv_freq = self.inv_freq
        super()._apply(fn, recurse=recurse)
        target_device = self.inv_freq.device
        if self.inv_freq.dtype != torch.float32:
            self._buffers["inv_freq"] = prev_inv_freq.to(device=target_device, dtype=torch.float32)
        self._cos_cached = self._cos_cached.to(device=target_device, dtype=torch.float32)
        self._sin_cached = self._sin_cached.to(device=target_device, dtype=torch.float32)
        return self

    @staticmethod
    def _same_device(a: torch.device, b: torch.device) -> bool:
        if a.type != b.type:
            return False
        if a.type == "cuda":
            idx_a = a.index if a.index is not None else torch.cuda.current_device()
            idx_b = b.index if b.index is not None else torch.cuda.current_device()
            return idx_a == idx_b
        return True

    def forward(
        self,
        seq_len: int,
        offset: int = 0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[Tensor, Tensor]:
        if seq_len < 0 or offset < 0:
            raise ValueError(f"seq_len and offset must be non-negative, got ({seq_len}, {offset})")

        target_device = self.inv_freq.device if device is None else torch.device(device)
        target_dtype = self.inv_freq.dtype if dtype is None else dtype

        end = offset + seq_len
        if end > self._cos_cached.shape[0] or not self._same_device(self._cos_cached.device, target_device):
            new_len = max(end, self.max_position_embeddings, self._cos_cached.shape[0])
            self._build_cache(new_len, device=target_device)

        cos = self._cos_cached[offset:end].to(device=target_device, dtype=target_dtype)
        sin = self._sin_cached[offset:end].to(device=target_device, dtype=target_dtype)
        return cos, sin


def _rotate_half(x: Tensor) -> Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> tuple[Tensor, Tensor]:
    """Apply rotary embeddings ``(cos, sin)`` of shape ``[seq, head_dim]`` to Q and K."""
    cos_b = cos.unsqueeze(0).unsqueeze(0)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    q_embed = (q * cos_b) + (_rotate_half(q) * sin_b)
    k_embed = (k * cos_b) + (_rotate_half(k) * sin_b)
    return q_embed, k_embed


class LogicalKVCache:
    """Per-logical-layer KV cache so looped core passes never overwrite each other."""

    def __init__(self, num_logical_layers: int) -> None:
        num_logical_layers = int(num_logical_layers)
        if num_logical_layers < 0:
            raise ValueError(f"num_logical_layers must be >= 0, got {num_logical_layers}")
        self.num_logical_layers = num_logical_layers
        self._keys: list[Tensor | None] = [None] * num_logical_layers
        self._values: list[Tensor | None] = [None] * num_logical_layers

    def _validate_index(self, logical_idx: int) -> None:
        if not (0 <= logical_idx < self.num_logical_layers):
            raise IndexError(
                f"logical_idx {logical_idx} out of range for {self.num_logical_layers} logical layers"
            )

    def update(self, logical_idx: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        self._validate_index(logical_idx)
        if k.shape != v.shape:
            raise ValueError(f"k and v must have identical shapes, got {k.shape} vs {v.shape}")

        prev_k = self._keys[logical_idx]
        prev_v = self._values[logical_idx]
        if prev_k is None or prev_v is None:
            new_k = k
            new_v = v
        else:
            new_k = torch.cat((prev_k, k), dim=-2)
            new_v = torch.cat((prev_v, v), dim=-2)

        self._keys[logical_idx] = new_k
        self._values[logical_idx] = new_v
        return new_k, new_v

    def seq_len(self, logical_idx: int = 0) -> int:
        self._validate_index(logical_idx)
        k = self._keys[logical_idx]
        return 0 if k is None else int(k.shape[-2])

    def reset(self) -> None:
        for idx in range(self.num_logical_layers):
            self._keys[idx] = None
            self._values[idx] = None


def build_causal_swa_mask(
    q_len: int,
    kv_len: int,
    window_size: int | None,
    q_offset: int,
    device: torch.device | str | None,
    dtype: torch.dtype,
) -> Tensor:
    """Build a ``[1, 1, q_len, kv_len]`` causal + optional sliding-window attention mask.

    When ``window_size`` is set, query at absolute position ``q_pos = q_offset + i``
    attends only to keys ``k_pos = j`` satisfying ``0 <= q_pos - k_pos < window_size``.
    Returns a boolean mask when ``dtype == torch.bool``, or an additive float mask
    with ``0.0`` for allowed entries and ``torch.finfo(dtype).min`` for blocked entries.
    """
    if q_len < 0 or kv_len < 0 or q_offset < 0:
        raise ValueError(
            f"q_len, kv_len, and q_offset must be non-negative, got ({q_len}, {kv_len}, {q_offset})"
        )
    if window_size is not None and window_size <= 0:
        raise ValueError(f"window_size must be positive or None, got {window_size}")

    q_pos = torch.arange(q_offset, q_offset + q_len, device=device).unsqueeze(1)
    k_pos = torch.arange(kv_len, device=device).unsqueeze(0)
    allowed = k_pos <= q_pos
    if window_size is not None:
        allowed = allowed & ((q_pos - k_pos) < window_size)

    allowed = allowed.unsqueeze(0).unsqueeze(0)
    if dtype == torch.bool:
        return allowed

    mask = torch.full(
        (1, 1, q_len, kv_len),
        torch.finfo(dtype).min,
        device=device,
        dtype=dtype,
    )
    return mask.masked_fill(allowed, 0.0)


def _combine_attention_mask(
    causal_mask: Tensor,
    attention_mask: Tensor,
    bsz: int,
    q_len: int,
    kv_len: int,
    dtype: torch.dtype,
) -> Tensor:
    device = causal_mask.device
    if attention_mask.ndim == 2:
        if attention_mask.shape != (bsz, kv_len):
            raise ValueError(
                f"Expected 2D attention_mask of shape {(bsz, kv_len)}, got {tuple(attention_mask.shape)}"
            )
        valid = attention_mask.to(device=device).bool().view(bsz, 1, 1, kv_len)
        return causal_mask.expand(bsz, 1, q_len, kv_len).masked_fill(
            ~valid, torch.finfo(dtype).min
        )
    if attention_mask.ndim == 4:
        mask = attention_mask.to(device=device)
        if mask.dtype == torch.bool:
            return causal_mask.masked_fill(~mask, torch.finfo(dtype).min)
        return causal_mask + mask.to(dtype=dtype)
    raise ValueError(
        f"attention_mask must be 2D or 4D, got {attention_mask.ndim}D tensor"
    )


class HybridGQAAttention(nn.Module):
    """Grouped-Query Attention with QK-Norm, RoPE, and hybrid local/global windowing."""

    def __init__(self, config: OmniConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = int(layer_idx)
        self.is_global = config.is_global_attention(self.layer_idx)
        self.sliding_window_size = None if self.is_global else config.sliding_window_size

        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads

        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim

        self.q_proj = nn.Linear(self.hidden_size, q_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, self.hidden_size, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(
            head_dim=self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            theta=config.rope_theta,
        )

    def forward(
        self,
        hidden_states: Tensor,
        position_offset: int = 0,
        attention_mask: Tensor | None = None,
        kv_cache: LogicalKVCache | None = None,
        logical_layer_idx: int | None = None,
    ) -> Tensor:
        bsz, q_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_attention_heads, self.head_dim)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        cache_idx = self.layer_idx if logical_layer_idx is None else logical_layer_idx
        if kv_cache is not None and position_offset == 0:
            q_offset = kv_cache.seq_len(cache_idx)
        else:
            q_offset = int(position_offset)

        cos, sin = self.rotary_emb(q_len, offset=q_offset, device=q.device, dtype=q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(cache_idx, k, v)

        kv_len = k.shape[-2]
        if self.num_key_value_groups > 1:
            k = (
                k.unsqueeze(2)
                .expand(bsz, self.num_key_value_heads, self.num_key_value_groups, kv_len, self.head_dim)
                .reshape(bsz, self.num_attention_heads, kv_len, self.head_dim)
            )
            v = (
                v.unsqueeze(2)
                .expand(bsz, self.num_key_value_heads, self.num_key_value_groups, kv_len, self.head_dim)
                .reshape(bsz, self.num_attention_heads, kv_len, self.head_dim)
            )

        if (
            self.sliding_window_size is None
            and q_offset == 0
            and attention_mask is None
            and q_len == kv_len
        ):
            attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=True)
        elif (
            self.sliding_window_size is None
            and q_len == 1
            and q_offset == kv_len - 1
            and attention_mask is None
        ):
            attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False)
        else:
            causal_mask = build_causal_swa_mask(
                q_len=q_len,
                kv_len=kv_len,
                window_size=self.sliding_window_size,
                q_offset=q_offset,
                device=q.device,
                dtype=q.dtype,
            )
            if attention_mask is not None:
                causal_mask = _combine_attention_mask(
                    causal_mask=causal_mask,
                    attention_mask=attention_mask,
                    bsz=bsz,
                    q_len=q_len,
                    kv_len=kv_len,
                    dtype=q.dtype,
                )
            attn_output = F.scaled_dot_product_attention(
                q, k, v, attn_mask=causal_mask, is_causal=False
            )

        attn_output = (
            attn_output.transpose(1, 2)
            .contiguous()
            .view(bsz, q_len, self.num_attention_heads * self.head_dim)
        )
        return self.o_proj(attn_output)
