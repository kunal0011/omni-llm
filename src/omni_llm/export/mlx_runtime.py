"""Native Apple Silicon MLX runtime for Omni-7B (exact Looped MoE + SWA/Global GQA + Engram)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from safetensors.torch import load_file as pt_load_file

from omni_llm.model.configuration_omni import OmniConfig

_INT63_MASK = np.uint64(0x7FFFFFFFFFFFFFFF)
_STEP_MIX_PRIME = np.uint64(2862933555777941757)
_BOS_MIX_PRIME = np.uint64(7046029254386353131)


def compute_ngram_hashes_np(
    canonical_ids: np.ndarray,
    orders: list[int] | tuple[int, ...],
    table_sizes: list[int] | tuple[int, ...],
    multipliers: list[int] | tuple[int, ...],
    bos_canonical_id: int = 0,
) -> list[np.ndarray]:
    """Compute causal multi-head multiplicative XOR rolling N-gram hashes matching PyTorch bit-for-bit."""
    ids = np.asarray(canonical_ids, dtype=np.int64)
    if ids.ndim != 2:
        raise ValueError(f"Expected 2D canonical_ids [B, T], got shape {ids.shape}")
    orders_int = [int(n) for n in orders]
    primes = [int(p) for p in table_sizes]
    mults = [int(m) for m in multipliers]
    if len(primes) != len(mults) or len(primes) == 0 or len(primes) % len(orders_int) != 0:
        raise ValueError("table_sizes and multipliers must match and be a positive multiple of len(orders)")

    heads_per_order = len(primes) // len(orders_int)
    bsz, seq_len = ids.shape
    ids_u = ids.astype(np.uint64)
    bos_u = np.uint64(np.int64(bos_canonical_id))
    one_u = np.uint64(1)

    hashes: list[np.ndarray] = []
    with np.errstate(over="ignore"):
        for order_idx, n in enumerate(orders_int):
            for head_idx in range(heads_per_order):
                t_idx = order_idx * heads_per_order + head_idx
                prime = np.uint64(primes[t_idx])
                mult = np.uint64(mults[t_idx]) & _INT63_MASK
                if mult == 0:
                    mult = one_u

                acc = np.zeros((bsz, seq_len), dtype=np.uint64)
                for lag in range(n - 1, -1, -1):
                    if lag == 0:
                        tok = ids_u
                    else:
                        tok = np.full((bsz, seq_len), bos_u, dtype=np.uint64)
                        if lag < seq_len:
                            tok[:, lag:] = ids_u[:, :-lag]
                    lag_mult = ((_STEP_MIX_PRIME * np.uint64(lag + 1)) ^ _BOS_MIX_PRIME) & _INT63_MASK
                    mixed_tok = (tok + one_u) * lag_mult
                    acc = ((acc * mult) ^ mixed_tok) & _INT63_MASK

                hashes.append((acc % prime).astype(np.int32))
    return hashes


class MlxLinearOrQuantized(nn.Module):
    """Linear layer supporting dense float weights or MLX affine-quantized (w, scales, biases)."""

    def __init__(
        self,
        weight: mx.array,
        scales: mx.array | None = None,
        biases: mx.array | None = None,
        *,
        group_size: int = 64,
        bits: int = 4,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.is_quantized = scales is not None and biases is not None
        self.group_size = int(group_size)
        self.bits = int(bits)
        if self.is_quantized:
            self.scales = scales
            self.biases = biases
        else:
            self.scales = None
            self.biases = None

    def __call__(self, x: mx.array) -> mx.array:
        if self.is_quantized:
            return mx.quantized_matmul(
                x,
                self.weight,
                scales=self.scales,
                biases=self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
        w = self.weight.astype(x.dtype) if self.weight.dtype != x.dtype else self.weight
        return mx.matmul(x, w.T)


class MlxEmbeddingOrQuantized(nn.Module):
    """Token embedding supporting dense or quantized rows (and tied as_linear projection)."""

    def __init__(
        self,
        weight: mx.array,
        scales: mx.array | None = None,
        biases: mx.array | None = None,
        *,
        group_size: int = 64,
        bits: int = 4,
    ) -> None:
        super().__init__()
        self.weight = weight
        self.is_quantized = scales is not None and biases is not None
        self.group_size = int(group_size)
        self.bits = int(bits)
        if self.is_quantized:
            self.scales = scales
            self.biases = biases
        else:
            self.scales = None
            self.biases = None

    def __call__(self, input_ids: mx.array) -> mx.array:
        ids = mx.stop_gradient(input_ids)
        if self.is_quantized:
            w_rows = mx.take(self.weight, ids, axis=0)
            s_rows = mx.take(self.scales, ids, axis=0)
            b_rows = mx.take(self.biases, ids, axis=0)
            return mx.dequantize(
                w_rows,
                s_rows,
                b_rows,
                group_size=self.group_size,
                bits=self.bits,
            )
        return mx.take(self.weight, ids, axis=0)

    def as_linear(self, x: mx.array) -> mx.array:
        if self.is_quantized:
            return mx.quantized_matmul(
                x,
                self.weight,
                scales=self.scales,
                biases=self.biases,
                transpose=True,
                group_size=self.group_size,
                bits=self.bits,
            )
        w = self.weight.astype(x.dtype) if self.weight.dtype != x.dtype else self.weight
        return mx.matmul(x, w.T)


class MlxRMSNorm(nn.Module):
    """Root Mean Square LayerNorm with fp32 variance accumulation."""

    def __init__(self, weight: mx.array, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = weight
        self.eps = float(eps)

    def __call__(self, x: mx.array) -> mx.array:
        orig_dtype = x.dtype
        x_f32 = x.astype(mx.float32)
        variance = mx.mean(x_f32 * x_f32, axis=-1, keepdims=True)
        normed = (x_f32 * mx.rsqrt(variance + self.eps)).astype(orig_dtype)
        w = self.weight.astype(orig_dtype) if self.weight.dtype != orig_dtype else self.weight
        return normed * w


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _rope_cos_sin(
    head_dim: int,
    seq_len: int,
    offset: int,
    theta: float,
    dtype: mx.Dtype,
) -> tuple[mx.array, mx.array]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / float(head_dim)))
    positions = mx.arange(offset, offset + seq_len, dtype=mx.float32)
    freqs = mx.outer(positions, inv_freq)
    emb = mx.concatenate([freqs, freqs], axis=-1)
    return mx.cos(emb).astype(dtype), mx.sin(emb).astype(dtype)


def _apply_rotary_pos_emb(
    q: mx.array,
    k: mx.array,
    cos: mx.array,
    sin: mx.array,
) -> tuple[mx.array, mx.array]:
    cos_b = cos[None, None, :, :]
    sin_b = sin[None, None, :, :]
    q_embed = (q * cos_b) + (_rotate_half(q) * sin_b)
    k_embed = (k * cos_b) + (_rotate_half(k) * sin_b)
    return q_embed, k_embed


class MlxLogicalKVCache:
    """Per-logical-layer KV + Engram decode cache for exact looped generation."""

    def __init__(self, num_logical_layers: int) -> None:
        self.num_logical_layers = int(num_logical_layers)
        self._keys: list[mx.array | None] = [None] * self.num_logical_layers
        self._values: list[mx.array | None] = [None] * self.num_logical_layers
        self._engram_state: dict[int, tuple[np.ndarray | None, mx.array | None]] = {}

    def update(self, logical_idx: int, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        prev_k = self._keys[logical_idx]
        prev_v = self._values[logical_idx]
        if prev_k is None or prev_v is None:
            new_k, new_v = k, v
        else:
            new_k = mx.concatenate([prev_k, k], axis=-2)
            new_v = mx.concatenate([prev_v, v], axis=-2)
        self._keys[logical_idx] = new_k
        self._values[logical_idx] = new_v
        return new_k, new_v

    def seq_len(self, logical_idx: int = 0) -> int:
        k = self._keys[logical_idx]
        return 0 if k is None else int(k.shape[-2])

    def reset(self) -> None:
        for i in range(self.num_logical_layers):
            self._keys[i] = None
            self._values[i] = None
        self._engram_state.clear()


def _build_causal_swa_mask(
    q_len: int,
    kv_len: int,
    window_size: int | None,
    q_offset: int,
    dtype: mx.Dtype,
) -> mx.array:
    q_pos = np.arange(q_offset, q_offset + q_len)[:, None]
    k_pos = np.arange(kv_len)[None, :]
    allowed = k_pos <= q_pos
    if window_size is not None:
        allowed = allowed & ((q_pos - k_pos) < window_size)
    mask_np = np.where(allowed, 0.0, -1e9 if dtype == mx.float32 else -1e4)
    return mx.array(mask_np[None, None, :, :]).astype(dtype)


class MlxHybridGQAAttention(nn.Module):
    """Hybrid Sliding-Window + Global Grouped-Query Attention with QK-Norm and RoPE."""

    def __init__(
        self,
        config: OmniConfig,
        layer_idx: int,
        q_proj: MlxLinearOrQuantized,
        k_proj: MlxLinearOrQuantized,
        v_proj: MlxLinearOrQuantized,
        o_proj: MlxLinearOrQuantized,
        q_norm: MlxRMSNorm,
        k_norm: MlxRMSNorm,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_global = config.is_global_attention(self.layer_idx)
        self.sliding_window_size = None if self.is_global else int(config.sliding_window_size)
        self.num_attention_heads = int(config.num_attention_heads)
        self.num_key_value_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.num_kv_groups = self.num_attention_heads // self.num_key_value_heads
        self.rope_theta = float(config.rope_theta)
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.o_proj = o_proj
        self.q_norm = q_norm
        self.k_norm = k_norm

    def __call__(
        self,
        hidden_states: mx.array,
        position_offset: int = 0,
        attention_mask: mx.array | None = None,
        kv_cache: MlxLogicalKVCache | None = None,
        logical_layer_idx: int | None = None,
        *,
        training: bool = False,
    ) -> mx.array:
        bsz, q_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states).reshape(bsz, q_len, self.num_attention_heads, self.head_dim)
        k = self.k_proj(hidden_states).reshape(bsz, q_len, self.num_key_value_heads, self.head_dim)
        v = self.v_proj(hidden_states).reshape(bsz, q_len, self.num_key_value_heads, self.head_dim)

        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(k).transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        cache_idx = self.layer_idx if logical_layer_idx is None else logical_layer_idx
        q_offset = kv_cache.seq_len(cache_idx) if (kv_cache is not None and position_offset == 0) else int(position_offset)

        cos, sin = _rope_cos_sin(self.head_dim, q_len, q_offset, self.rope_theta, q.dtype)
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(cache_idx, k, v)

        kv_len = k.shape[-2]
        if training and (q_len < 64 or kv_len < 64):
            # MLX fast SDPA vector kernels do not emit logsumexp required for VJP on short seqs.
            if self.num_kv_groups > 1:
                k_rep = mx.repeat(k, self.num_kv_groups, axis=1)
                v_rep = mx.repeat(v, self.num_kv_groups, axis=1)
            else:
                k_rep, v_rep = k, v
            mask = _build_causal_swa_mask(
                q_len=q_len,
                kv_len=kv_len,
                window_size=self.sliding_window_size,
                q_offset=q_offset,
                dtype=q.dtype,
            )
            if attention_mask is not None:
                if attention_mask.ndim == 2:
                    valid = attention_mask.astype(mx.bool_)[:, None, None, :]
                    mask = mx.where(valid, mask, -1e9 if q.dtype == mx.float32 else -1e4)
                else:
                    mask = mask + attention_mask.astype(q.dtype)
            scores = mx.matmul(q, k_rep.swapaxes(-2, -1)) * self.scale + mask
            probs = mx.softmax(scores.astype(mx.float32), axis=-1).astype(q.dtype)
            attn_out = mx.matmul(probs, v_rep)
        elif self.sliding_window_size is None and q_offset == 0 and attention_mask is None and q_len == kv_len:
            attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        elif self.sliding_window_size is None and q_len == 1 and q_offset == kv_len - 1 and attention_mask is None:
            attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=None)
        else:
            mask = _build_causal_swa_mask(
                q_len=q_len,
                kv_len=kv_len,
                window_size=self.sliding_window_size,
                q_offset=q_offset,
                dtype=q.dtype,
            )
            if attention_mask is not None:
                if attention_mask.ndim == 2:
                    valid = attention_mask.astype(mx.bool_)[:, None, None, :]
                    mask = mx.where(valid, mask, -1e9 if q.dtype == mx.float32 else -1e4)
                else:
                    mask = mask + attention_mask.astype(q.dtype)
            attn_out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)

        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(bsz, q_len, self.num_attention_heads * self.head_dim)
        return self.o_proj(attn_out)


class MlxSwiGLUExpert(nn.Module):
    """Bias-free SwiGLU MoE expert."""

    def __init__(
        self,
        gate_proj: MlxLinearOrQuantized,
        up_proj: MlxLinearOrQuantized,
        down_proj: MlxLinearOrQuantized,
    ) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _StackedExpertCache:
    """Non-parameter holder for stacked MoE weights used by fused gather_qmm/gather_mm."""

    def __init__(self, experts: list[MlxSwiGLUExpert]) -> None:
        self.is_quantized = bool(experts[0].gate_proj.is_quantized)
        if self.is_quantized:
            self.group_size = int(experts[0].gate_proj.group_size)
            self.bits = int(experts[0].gate_proj.bits)
            self.gate_w = mx.stop_gradient(mx.stack([e.gate_proj.weight for e in experts], axis=0))
            self.gate_s = mx.stop_gradient(mx.stack([e.gate_proj.scales for e in experts], axis=0))
            self.gate_b = mx.stop_gradient(mx.stack([e.gate_proj.biases for e in experts], axis=0))
            self.up_w = mx.stop_gradient(mx.stack([e.up_proj.weight for e in experts], axis=0))
            self.up_s = mx.stop_gradient(mx.stack([e.up_proj.scales for e in experts], axis=0))
            self.up_b = mx.stop_gradient(mx.stack([e.up_proj.biases for e in experts], axis=0))
            self.down_w = mx.stop_gradient(mx.stack([e.down_proj.weight for e in experts], axis=0))
            self.down_s = mx.stop_gradient(mx.stack([e.down_proj.scales for e in experts], axis=0))
            self.down_b = mx.stop_gradient(mx.stack([e.down_proj.biases for e in experts], axis=0))
        else:
            self.gate_w_t = mx.stop_gradient(mx.stack([e.gate_proj.weight.T for e in experts], axis=0))
            self.up_w_t = mx.stop_gradient(mx.stack([e.up_proj.weight.T for e in experts], axis=0))
            self.down_w_t = mx.stop_gradient(mx.stack([e.down_proj.weight.T for e in experts], axis=0))


class MlxPairedSparseMoE(nn.Module):
    """Paired Group A/B (or global top-k) Sparse MoE with per-loop aux-loss-free bias."""

    def __init__(
        self,
        config: OmniConfig,
        layer_idx: int,
        router: MlxLinearOrQuantized,
        experts: list[MlxSwiGLUExpert],
        gate_scale: mx.array,
        expert_bias: mx.array,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_core = config.is_core_layer(self.layer_idx)
        self.num_experts = int(config.num_experts)
        self.top_k = int(config.top_k)
        self.routing_mode = str(config.routing_mode)
        self.router_z_loss_coef = float(config.router_z_loss_coef)
        self.max_loops = int(config.max_loops)

        self.router = router
        self.experts = experts
        self.gate_scale = gate_scale
        self.expert_bias = expert_bias
        self._cache_holder: list[_StackedExpertCache] = []

    def invalidate_expert_cache(self) -> None:
        self._cache_holder.clear()

    def _can_use_fused_gather(self) -> bool:
        if not self.experts:
            return False
        g0 = self.experts[0].gate_proj
        if not isinstance(g0, MlxLinearOrQuantized):
            return False
        q = g0.is_quantized
        return all(
            isinstance(e.gate_proj, MlxLinearOrQuantized)
            and isinstance(e.up_proj, MlxLinearOrQuantized)
            and isinstance(e.down_proj, MlxLinearOrQuantized)
            and e.gate_proj.is_quantized == q
            and e.up_proj.is_quantized == q
            and e.down_proj.is_quantized == q
            for e in self.experts
        )

    def _get_expert_cache(self) -> _StackedExpertCache:
        if not self._cache_holder:
            self._cache_holder.append(_StackedExpertCache(self.experts))
        return self._cache_holder[0]

    def __call__(
        self,
        hidden_states: mx.array,
        loop_idx: int = 0,
        *,
        training: bool = False,
    ) -> tuple[mx.array, mx.array]:
        slot = int(loop_idx) if self.is_core else 0
        orig_shape = hidden_states.shape
        flat_x = hidden_states.reshape(-1, orig_shape[-1])
        logits_f32 = self.router(flat_x).astype(mx.float32)

        lse = mx.logsumexp(logits_f32, axis=-1)
        z_loss = self.router_z_loss_coef * mx.mean(lse * lse)

        bias = mx.stop_gradient(self.expert_bias[slot].astype(mx.float32))
        scores = mx.sigmoid(logits_f32) + bias

        if self.routing_mode == "paired":
            half = self.num_experts // 2
            idx_a = mx.argmax(scores[:, :half], axis=-1)
            idx_b = mx.argmax(scores[:, half:], axis=-1) + half
            selected_indices = mx.stop_gradient(mx.stack([idx_a, idx_b], axis=-1))
            selected_logits = mx.take_along_axis(logits_f32, selected_indices, axis=-1)
            probs = mx.softmax(selected_logits, axis=-1)
            selected_weights = 1.0 + self.gate_scale.astype(mx.float32) * (2.0 * probs - 1.0)
        else:
            sorted_idx = mx.argsort(-scores, axis=-1)
            selected_indices = mx.stop_gradient(sorted_idx[:, : self.top_k])
            selected_logits = mx.take_along_axis(logits_f32, selected_indices, axis=-1)
            probs = mx.softmax(selected_logits, axis=-1)
            selected_weights = 1.0 + self.gate_scale.astype(mx.float32) * (
                float(self.top_k) * probs - 1.0
            )

        if self._can_use_fused_gather():
            cache = self._get_expert_cache()
            idx_u32 = mx.stop_gradient(selected_indices.astype(mx.uint32))
            x_in = flat_x[:, None, None, :]
            if cache.is_quantized:
                g = mx.gather_qmm(
                    x_in,
                    cache.gate_w,
                    cache.gate_s,
                    cache.gate_b,
                    rhs_indices=idx_u32,
                    transpose=True,
                    group_size=cache.group_size,
                    bits=cache.bits,
                )
                u = mx.gather_qmm(
                    x_in,
                    cache.up_w,
                    cache.up_s,
                    cache.up_b,
                    rhs_indices=idx_u32,
                    transpose=True,
                    group_size=cache.group_size,
                    bits=cache.bits,
                )
                y = mx.gather_qmm(
                    nn.silu(g) * u,
                    cache.down_w,
                    cache.down_s,
                    cache.down_b,
                    rhs_indices=idx_u32,
                    transpose=True,
                    group_size=cache.group_size,
                    bits=cache.bits,
                )
            else:
                dt = flat_x.dtype
                gw = cache.gate_w_t.astype(dt) if cache.gate_w_t.dtype != dt else cache.gate_w_t
                uw = cache.up_w_t.astype(dt) if cache.up_w_t.dtype != dt else cache.up_w_t
                dw = cache.down_w_t.astype(dt) if cache.down_w_t.dtype != dt else cache.down_w_t
                g = mx.gather_mm(x_in, gw, rhs_indices=idx_u32)
                u = mx.gather_mm(x_in, uw, rhs_indices=idx_u32)
                y = mx.gather_mm(nn.silu(g) * u, dw, rhs_indices=idx_u32)
            out = mx.sum(y.squeeze(2) * selected_weights[..., None].astype(y.dtype), axis=1).astype(flat_x.dtype)
            return out.reshape(orig_shape), z_loss

        out = mx.zeros_like(flat_x)
        if not training:
            sel_np = np.asarray(selected_indices)
            active_experts = np.unique(sel_np).tolist()
            for e_idx in active_experts:
                tok_mask = np.any(sel_np == e_idx, axis=-1)
                tok_idx = mx.array(np.nonzero(tok_mask)[0], dtype=mx.int32)
                x_e = mx.take(flat_x, tok_idx, axis=0)
                w_mat = mx.where(
                    mx.take(selected_indices, tok_idx, axis=0) == e_idx,
                    mx.take(selected_weights, tok_idx, axis=0),
                    0.0,
                )
                w_e = mx.sum(w_mat, axis=-1, keepdims=True).astype(flat_x.dtype)
                y_e = (self.experts[e_idx](x_e) * w_e).astype(flat_x.dtype)
                out = out.at[tok_idx].add(y_e)
        else:
            # Pure graph-traceable fallback when LoRA adapters are attached directly to experts.
            for e_idx in range(self.num_experts):
                mask_e = selected_indices == e_idx
                w_e = mx.sum(mx.where(mask_e, selected_weights, 0.0), axis=-1, keepdims=True).astype(flat_x.dtype)
                y_e = self.experts[e_idx](flat_x).astype(flat_x.dtype)
                out = out + y_e * w_e

        return out.reshape(orig_shape), z_loss


class MlxEngramMemoryModule(nn.Module):
    """Engram N-gram memory supporting on-the-fly INT8 or dense bf16/fp32 table gathers."""

    def __init__(
        self,
        config: OmniConfig,
        layer_idx: int,
        tables: list[tuple[mx.array, mx.array | None]],
        canonical_id: np.ndarray,
        w_k: MlxLinearOrQuantized,
        w_v: MlxLinearOrQuantized,
        h_norm: MlxRMSNorm,
        k_norm: MlxRMSNorm,
        conv_weight: mx.array,
        beta: mx.array,
        bos_canonical_id: int = 0,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.layer_pos = config.engram_layers.index(self.layer_idx)
        self.hidden_size = int(config.hidden_size)
        self.orders = [int(n) for n in config.engram_ngram_orders]
        self.heads_per_order = int(config.engram_heads_per_order)
        self.tables_per_layer = len(self.orders) * self.heads_per_order
        self.conv_kernel = int(config.engram_conv_kernel)
        self.bos_canonical_id = int(bos_canonical_id)

        start = self.layer_pos * self.tables_per_layer
        end = start + self.tables_per_layer
        self.table_sizes = [int(s) for s in config.engram_table_sizes[start:end]]
        self.hash_multipliers = [int(m) for m in config.engram_hash_multipliers[start:end]]

        # Keep large Engram tables outside trainable parameter tree (frozen lookup memory).
        self._table_q: list[mx.array] = [t[0] for t in tables]
        self._table_scales: list[mx.array | None] = [t[1] for t in tables]
        self._canonical_id_np = np.asarray(canonical_id, dtype=np.int32)

        self.w_k = w_k
        self.w_v = w_v
        self.h_norm = h_norm
        self.k_norm = k_norm
        self.conv_weight = conv_weight  # [C, K, 1] for MLX depthwise conv1d
        self.beta = beta

    def hash_ids_np(self, input_ids_np: np.ndarray) -> list[mx.array]:
        ids = np.asarray(input_ids_np, dtype=np.int64)
        canon = self._canonical_id_np[ids]
        hashes_np = compute_ngram_hashes_np(
            canon,
            orders=self.orders,
            table_sizes=self.table_sizes,
            multipliers=self.hash_multipliers,
            bos_canonical_id=self.bos_canonical_id,
        )
        return [mx.array(h, dtype=mx.int32) for h in hashes_np]

    def _gather_embeddings(self, hash_indices: list[mx.array], out_dtype: mx.Dtype) -> mx.array:
        chunks: list[mx.array] = []
        for t_idx, h_idx in enumerate(hash_indices):
            h_safe = mx.stop_gradient(h_idx)
            tbl = self._table_q[t_idx]
            scale = self._table_scales[t_idx]
            rows = mx.take(tbl, h_safe, axis=0)
            if scale is not None:
                s = mx.take(scale, h_safe, axis=0).astype(mx.float32)[..., None]
                rows = (rows.astype(mx.float32) * s).astype(out_dtype)
            else:
                rows = rows.astype(out_dtype)
            chunks.append(mx.stop_gradient(rows))
        return mx.concatenate(chunks, axis=-1)

    def _depthwise_conv(self, u: mx.array, pad_left: int) -> mx.array:
        u_in = mx.pad(u, [(0, 0), (pad_left, 0), (0, 0)]) if pad_left > 0 else u
        w = self.conv_weight.astype(u_in.dtype) if self.conv_weight.dtype != u_in.dtype else self.conv_weight
        return mx.conv1d(u_in, w, stride=1, padding=0, dilation=1, groups=self.hidden_size)

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array | None = None,
        *,
        precomputed_hashes: list[mx.array] | None = None,
        kv_cache: MlxLogicalKVCache | None = None,
        cache_idx: int | None = None,
        is_fresh_seq: bool = True,
    ) -> mx.array:
        if kv_cache is not None and cache_idx is not None:
            assert input_ids is not None
            ids_np = np.asarray(input_ids, dtype=np.int64)
            q_len = ids_np.shape[1]
            max_order = max(self.orders)
            prev_ids, prev_u = (None, None) if is_fresh_seq else kv_cache._engram_state.get(cache_idx, (None, None))
            full_ids = ids_np if prev_ids is None else np.concatenate([prev_ids, ids_np], axis=1)
            hash_indices = [h[:, -q_len:] for h in self.hash_ids_np(full_ids)]
            e_t = self._gather_embeddings(hash_indices, out_dtype=hidden_states.dtype)

            k = self.w_k(e_t)
            v = self.w_v(e_t)
            gate_logits = mx.sum(self.h_norm(hidden_states) * self.k_norm(k), axis=-1, keepdims=True) * (
                1.0 / math.sqrt(self.hidden_size)
            )
            u = mx.sigmoid(gate_logits) * v

            u_cat = u if prev_u is None else mx.concatenate([prev_u, u], axis=1)
            prev_u_len = 0 if prev_u is None else int(prev_u.shape[1])
            pad_needed = max(0, (self.conv_kernel - 1) - prev_u_len)
            conv_res = nn.silu(self._depthwise_conv(u_cat, pad_left=pad_needed))[:, -q_len:, :]
            conv_out = conv_res + u

            next_prev_ids = full_ids[:, -(max_order - 1) :] if max_order > 1 else None
            next_prev_u = u_cat[:, -(self.conv_kernel - 1) :] if self.conv_kernel > 1 else None
            kv_cache._engram_state[cache_idx] = (next_prev_ids, next_prev_u)
            return hidden_states + self.beta.astype(conv_out.dtype) * conv_out

        if precomputed_hashes is None:
            assert input_ids is not None
            precomputed_hashes = self.hash_ids_np(np.asarray(input_ids, dtype=np.int64))
        e_t = self._gather_embeddings(precomputed_hashes, out_dtype=hidden_states.dtype)
        k = self.w_k(e_t)
        v = self.w_v(e_t)
        gate_logits = mx.sum(self.h_norm(hidden_states) * self.k_norm(k), axis=-1, keepdims=True) * (
            1.0 / math.sqrt(self.hidden_size)
        )
        u = mx.sigmoid(gate_logits) * v
        conv_out = nn.silu(self._depthwise_conv(u, pad_left=max(0, self.conv_kernel - 1))) + u
        return hidden_states + self.beta.astype(conv_out.dtype) * conv_out


class MlxOmniDecoderLayer(nn.Module):
    """Single physical Omni-7B decoder layer."""

    def __init__(
        self,
        layer_idx: int,
        input_layernorm: MlxRMSNorm,
        post_attention_layernorm: MlxRMSNorm,
        self_attn: MlxHybridGQAAttention,
        mlp: MlxPairedSparseMoE,
        engram: MlxEngramMemoryModule | None = None,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.input_layernorm = input_layernorm
        self.post_attention_layernorm = post_attention_layernorm
        self.self_attn = self_attn
        self.mlp = mlp
        self.engram = engram

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array | None = None,
        *,
        precomputed_hashes: list[mx.array] | None = None,
        position_offset: int = 0,
        attention_mask: mx.array | None = None,
        kv_cache: MlxLogicalKVCache | None = None,
        logical_layer_idx: int | None = None,
        loop_idx: int = 0,
        training: bool = False,
    ) -> tuple[mx.array, mx.array]:
        cache_idx = self.layer_idx if logical_layer_idx is None else logical_layer_idx
        is_fresh_seq = kv_cache is not None and kv_cache.seq_len(cache_idx) == 0

        residual = hidden_states
        attn_out = self.self_attn(
            self.input_layernorm(hidden_states),
            position_offset=position_offset,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
            logical_layer_idx=logical_layer_idx,
            training=training,
        )
        hidden_states = residual + attn_out

        if self.engram is not None:
            hidden_states = self.engram(
                hidden_states,
                input_ids=input_ids,
                precomputed_hashes=precomputed_hashes,
                kv_cache=kv_cache,
                cache_idx=cache_idx,
                is_fresh_seq=is_fresh_seq,
            )

        residual = hidden_states
        moe_out, z_loss = self.mlp(self.post_attention_layernorm(hidden_states), loop_idx=loop_idx, training=training)
        hidden_states = residual + moe_out
        return hidden_states, z_loss


class MlxOmniForCausalLM(nn.Module):
    """Exact native MLX implementation of OmniForCausalLM."""

    def __init__(
        self,
        config: OmniConfig,
        embed_tokens: MlxEmbeddingOrQuantized,
        layers: list[MlxOmniDecoderLayer],
        norm: MlxRMSNorm,
        lm_head: MlxLinearOrQuantized | None,
        loop_embed: mx.array,
        loop_gate: mx.array,
        exit_gate: MlxLinearOrQuantized | None = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = embed_tokens
        self.layers = layers
        self.norm = norm
        self.lm_head = lm_head
        self.loop_embed = loop_embed
        self.loop_gate = loop_gate
        self.exit_gate = exit_gate
        self.gradient_checkpointing = bool(gradient_checkpointing)

    def precompute_engram_hashes(self, input_ids_np: np.ndarray) -> dict[int, list[mx.array]]:
        out: dict[int, list[mx.array]] = {}
        for layer in self.layers:
            if layer.engram is not None:
                out[layer.layer_idx] = layer.engram.hash_ids_np(input_ids_np)
        return out

    def forward_hidden(
        self,
        input_ids: mx.array,
        *,
        attention_mask: mx.array | None = None,
        num_loops: int | None = None,
        past_key_values: MlxLogicalKVCache | None = None,
        engram_hashes: dict[int, list[mx.array]] | None = None,
        training: bool = False,
    ) -> tuple[mx.array, mx.array]:
        loops = self.config.default_num_loops if num_loops is None else int(num_loops)
        position_offset = 0 if past_key_values is None else past_key_values.seq_len(0)
        hidden_states = self.embed_tokens(input_ids)
        total_z_loss = mx.array(0.0, dtype=mx.float32)

        n_prelude = self.config.num_prelude_layers
        n_core = self.config.num_core_layers
        n_coda = self.config.num_coda_layers
        use_ckpt = self.gradient_checkpointing and training and past_key_values is None

        def _exec_layer(
            layer: MlxOmniDecoderLayer,
            h: mx.array,
            l_idx: int,
            k_idx: int,
        ) -> tuple[mx.array, mx.array]:
            layer_hashes = None if engram_hashes is None else engram_hashes.get(layer.layer_idx)
            if use_ckpt:
                def _wrapped(params: dict[str, Any], h_in: mx.array) -> tuple[mx.array, mx.array]:
                    layer.update(params)
                    return layer(
                        h_in,
                        input_ids=None,
                        precomputed_hashes=layer_hashes,
                        position_offset=position_offset,
                        attention_mask=attention_mask,
                        kv_cache=None,
                        logical_layer_idx=l_idx,
                        loop_idx=k_idx,
                        training=True,
                    )
                return mx.checkpoint(_wrapped)(layer.trainable_parameters(), h)
            return layer(
                h,
                input_ids=input_ids if past_key_values is not None or layer_hashes is None else None,
                precomputed_hashes=layer_hashes,
                position_offset=position_offset,
                attention_mask=attention_mask,
                kv_cache=past_key_values,
                logical_layer_idx=l_idx,
                loop_idx=k_idx,
                training=training,
            )

        logical_idx = 0
        for i in range(n_prelude):
            hidden_states, z_loss = _exec_layer(self.layers[i], hidden_states, logical_idx, 0)
            total_z_loss = total_z_loss + z_loss
            logical_idx += 1

        for k in range(loops):
            hidden_states = hidden_states + self.loop_embed[k].astype(hidden_states.dtype)
            for i in range(n_core):
                layer_out, z_loss = _exec_layer(self.layers[n_prelude + i], hidden_states, logical_idx, k)
                if k == 0:
                    hidden_states = layer_out
                else:
                    gate = mx.tanh(self.loop_gate[k, i].astype(mx.float32)).astype(hidden_states.dtype)
                    hidden_states = hidden_states + gate * (layer_out - hidden_states)
                total_z_loss = total_z_loss + z_loss
                logical_idx += 1

        coda_start = n_prelude + n_core
        coda_logical_start = n_prelude + (loops * n_core)
        for i in range(n_coda):
            hidden_states, z_loss = _exec_layer(self.layers[coda_start + i], hidden_states, coda_logical_start + i, 0)
            total_z_loss = total_z_loss + z_loss

        return self.norm(hidden_states), total_z_loss

    def project_logits(self, hidden_states: mx.array) -> mx.array:
        if self.lm_head is not None:
            return self.lm_head(hidden_states)
        return self.embed_tokens.as_linear(hidden_states)

    def __call__(
        self,
        input_ids: mx.array,
        *,
        attention_mask: mx.array | None = None,
        num_loops: int | None = None,
        past_key_values: MlxLogicalKVCache | None = None,
        engram_hashes: dict[int, list[mx.array]] | None = None,
        training: bool = False,
    ) -> tuple[mx.array, mx.array]:
        hidden_states, total_z_loss = self.forward_hidden(
            input_ids,
            attention_mask=attention_mask,
            num_loops=num_loops,
            past_key_values=past_key_values,
            engram_hashes=engram_hashes,
            training=training,
        )
        return self.project_logits(hidden_states), total_z_loss

    def generate_tokens(
        self,
        input_ids: np.ndarray | mx.array,
        max_new_tokens: int,
        num_loops: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
    ) -> np.ndarray:
        """Autoregressively generate up to ``max_new_tokens`` using MlxLogicalKVCache."""
        ids_np = np.asarray(input_ids, dtype=np.int64)
        if ids_np.ndim == 1:
            ids_np = ids_np[None, :]
        if max_new_tokens <= 0:
            return ids_np.copy()

        loops = self.config.default_num_loops if num_loops is None else int(num_loops)
        kv_cache = MlxLogicalKVCache(self.config.logical_layer_count(loops))
        generated = ids_np.copy()
        bsz = generated.shape[0]
        finished = np.zeros((bsz,), dtype=bool)

        for step in range(int(max_new_tokens)):
            cur_ids = generated if step == 0 else generated[:, -1:]
            logits, _ = self.__call__(
                mx.array(cur_ids, dtype=mx.int32),
                num_loops=loops,
                past_key_values=kv_cache,
                training=False,
            )
            next_logits = np.asarray(logits[:, -1, :].astype(mx.float32))
            if temperature <= 0.0:
                next_tok = np.argmax(next_logits, axis=-1, keepdims=True)
            else:
                scaled = next_logits / float(temperature)
                scaled -= np.max(scaled, axis=-1, keepdims=True)
                probs = np.exp(scaled)
                probs /= np.sum(probs, axis=-1, keepdims=True)
                next_tok = np.zeros((bsz, 1), dtype=np.int64)
                for b in range(bsz):
                    p = probs[b]
                    if top_p < 1.0:
                        order = np.argsort(-p)
                        sorted_p = p[order]
                        cdf = np.cumsum(sorted_p)
                        keep = cdf <= float(top_p)
                        keep[0] = True
                        if not np.all(keep):
                            # Include the token that crosses top_p matching PyTorch mask shift.
                            first_false = int(np.argmax(~keep))
                            keep[first_false] = True
                        filtered = np.zeros_like(p)
                        filtered[order[keep]] = p[order[keep]]
                        p = filtered / np.sum(filtered)
                    next_tok[b, 0] = int(np.random.choice(p.shape[0], p=p))

            if eos_token_id is not None:
                next_tok = np.where(finished[:, None], int(eos_token_id), next_tok)
                finished = finished | (next_tok[:, 0] == int(eos_token_id))
            generated = np.concatenate([generated, next_tok], axis=1)
            if eos_token_id is not None and bool(np.all(finished)):
                break

        return generated

    @classmethod
    def _build_from_weights(
        cls,
        config: OmniConfig,
        weights: dict[str, mx.array],
        engram_tables_by_layer: dict[int, list[tuple[mx.array, mx.array | None]]],
        *,
        group_size: int = 64,
        bits: int = 4,
        gradient_checkpointing: bool = False,
    ) -> MlxOmniForCausalLM:
        def _lin(prefix: str) -> MlxLinearOrQuantized:
            w = weights[f"{prefix}.weight"]
            s = weights.get(f"{prefix}.scales")
            b = weights.get(f"{prefix}.biases")
            return MlxLinearOrQuantized(w, s, b, group_size=group_size, bits=bits)

        def _emb(prefix: str) -> MlxEmbeddingOrQuantized:
            w = weights[f"{prefix}.weight"]
            s = weights.get(f"{prefix}.scales")
            b = weights.get(f"{prefix}.biases")
            return MlxEmbeddingOrQuantized(w, s, b, group_size=group_size, bits=bits)

        embed_tokens = _emb("embed_tokens")
        lm_head = None if config.tie_word_embeddings or "lm_head.weight" not in weights else _lin("lm_head")

        layers: list[MlxOmniDecoderLayer] = []
        for idx in range(config.num_physical_layers):
            p = f"layers.{idx}"
            attn = MlxHybridGQAAttention(
                config=config,
                layer_idx=idx,
                q_proj=_lin(f"{p}.self_attn.q_proj"),
                k_proj=_lin(f"{p}.self_attn.k_proj"),
                v_proj=_lin(f"{p}.self_attn.v_proj"),
                o_proj=_lin(f"{p}.self_attn.o_proj"),
                q_norm=MlxRMSNorm(weights[f"{p}.self_attn.q_norm.weight"], eps=config.rms_norm_eps),
                k_norm=MlxRMSNorm(weights[f"{p}.self_attn.k_norm.weight"], eps=config.rms_norm_eps),
            )
            experts = [
                MlxSwiGLUExpert(
                    gate_proj=_lin(f"{p}.mlp.experts.{e}.gate_proj"),
                    up_proj=_lin(f"{p}.mlp.experts.{e}.up_proj"),
                    down_proj=_lin(f"{p}.mlp.experts.{e}.down_proj"),
                )
                for e in range(config.num_experts)
            ]
            mlp = MlxPairedSparseMoE(
                config=config,
                layer_idx=idx,
                router=_lin(f"{p}.mlp.router"),
                experts=experts,
                gate_scale=weights[f"{p}.mlp.gate_scale"],
                expert_bias=weights[f"{p}.mlp.expert_bias"].astype(mx.float32),
            )
            engram_mod: MlxEngramMemoryModule | None = None
            if idx in config.engram_layers:
                canon_key = f"{p}.engram.canonical_id"
                canon_np = (
                    np.asarray(weights[canon_key], dtype=np.int32)
                    if canon_key in weights
                    else np.arange(config.vocab_size, dtype=np.int32)
                )
                conv_w_raw = weights[f"{p}.engram.conv.weight"]
                # PyTorch Conv1d [C, 1, K] -> MLX depthwise conv1d [C, K, 1].
                conv_w = mx.transpose(conv_w_raw, (0, 2, 1))
                engram_mod = MlxEngramMemoryModule(
                    config=config,
                    layer_idx=idx,
                    tables=engram_tables_by_layer[idx],
                    canonical_id=canon_np,
                    w_k=_lin(f"{p}.engram.w_k"),
                    w_v=_lin(f"{p}.engram.w_v"),
                    h_norm=MlxRMSNorm(weights[f"{p}.engram.h_norm.weight"], eps=config.rms_norm_eps),
                    k_norm=MlxRMSNorm(weights[f"{p}.engram.k_norm.weight"], eps=config.rms_norm_eps),
                    conv_weight=conv_w,
                    beta=weights[f"{p}.engram.beta"],
                )
            layers.append(
                MlxOmniDecoderLayer(
                    layer_idx=idx,
                    input_layernorm=MlxRMSNorm(weights[f"{p}.input_layernorm.weight"], eps=config.rms_norm_eps),
                    post_attention_layernorm=MlxRMSNorm(
                        weights[f"{p}.post_attention_layernorm.weight"], eps=config.rms_norm_eps
                    ),
                    self_attn=attn,
                    mlp=mlp,
                    engram=engram_mod,
                )
            )

        exit_gate = _lin("exit_gate") if "exit_gate.weight" in weights else None
        return cls(
            config=config,
            embed_tokens=embed_tokens,
            layers=layers,
            norm=MlxRMSNorm(weights["norm.weight"], eps=config.rms_norm_eps),
            lm_head=lm_head,
            loop_embed=weights["loop_embed"],
            loop_gate=weights["loop_gate"],
            exit_gate=exit_gate,
            gradient_checkpointing=gradient_checkpointing,
        )

    @classmethod
    def from_mlx_bundle(
        cls,
        bundle_dir: Path | str,
        *,
        gradient_checkpointing: bool = False,
    ) -> MlxOmniForCausalLM:
        """Load a quantized MLX bundle (4/8-bit backbone + per-row INT8 Engram tables)."""
        bdir = Path(bundle_dir)
        manifest = json.loads((bdir / "mlx_manifest.json").read_text(encoding="utf-8"))
        cfg_file = bdir / "config.json"
        if cfg_file.is_file():
            config = OmniConfig.from_dict(json.loads(cfg_file.read_text(encoding="utf-8")))
        else:
            config = OmniConfig.from_dict(manifest["architecture"])

        bq = manifest.get("backbone_quantize", {})
        backbone_file = bdir / bq["backbone_file"]
        group_size = int(bq.get("group_size", 64))
        bits = int(manifest.get("backbone_bits", 4))
        weights = mx.load(str(backbone_file))

        engram_raw = mx.load(str(bdir / manifest["engram_file"]))
        tables_per_layer = len(config.engram_ngram_orders) * config.engram_heads_per_order
        engram_by_layer: dict[int, list[tuple[mx.array, mx.array | None]]] = {}
        for l_idx in config.engram_layers:
            engram_by_layer[l_idx] = [
                (
                    engram_raw[f"layer_{l_idx}.table_{t}.q"],
                    engram_raw[f"layer_{l_idx}.table_{t}.scale"],
                )
                for t in range(tables_per_layer)
            ]

        return cls._build_from_weights(
            config=config,
            weights=weights,
            engram_tables_by_layer=engram_by_layer,
            group_size=group_size,
            bits=bits,
            gradient_checkpointing=gradient_checkpointing,
        )

    @classmethod
    def from_pytorch_checkpoint(
        cls,
        ckpt_dir: Path | str,
        *,
        dtype: str = "float32",
        gradient_checkpointing: bool = False,
    ) -> MlxOmniForCausalLM:
        """Load an unquantized PyTorch safetensors checkpoint directly into MLX (for parity/eval)."""
        import torch

        cdir = Path(ckpt_dir)
        config = OmniConfig.from_dict(json.loads((cdir / "config.json").read_text(encoding="utf-8")))
        target_mx = {"float32": mx.float32, "bfloat16": mx.bfloat16, "float16": mx.float16}[dtype]
        target_pt = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]

        raw_pt = pt_load_file(str(cdir / "model.safetensors"), device="cpu")
        weights: dict[str, mx.array] = {}
        for k, v in raw_pt.items():
            if v.dtype in (torch.int32, torch.int64):
                weights[k] = mx.array(v.numpy())
            elif k.endswith("expert_bias"):
                weights[k] = mx.array(v.float().numpy(), dtype=mx.float32)
            elif v.dtype == torch.bfloat16 and target_pt == torch.float32:
                weights[k] = mx.array(v.float().numpy(), dtype=mx.float32)
            else:
                weights[k] = mx.array(v.to(target_pt).float().numpy() if target_pt == torch.bfloat16 else v.to(target_pt).numpy()).astype(target_mx)

        engram_by_layer: dict[int, list[tuple[mx.array, mx.array | None]]] = {}
        engram_file = cdir / "engram_tables.safetensors"
        if config.engram_layers and engram_file.is_file():
            eng_pt = pt_load_file(str(engram_file), device="cpu")
            tables_per_layer = len(config.engram_ngram_orders) * config.engram_heads_per_order
            for l_idx in config.engram_layers:
                lst: list[tuple[mx.array, mx.array | None]] = []
                for t in range(tables_per_layer):
                    src = eng_pt[f"layer_{l_idx}.table_{t}"]
                    arr = mx.array(src.float().numpy()).astype(target_mx)
                    lst.append((arr, None))
                engram_by_layer[l_idx] = lst

        return cls._build_from_weights(
            config=config,
            weights=weights,
            engram_tables_by_layer=engram_by_layer,
            gradient_checkpointing=gradient_checkpointing,
        )


__all__ = [
    "MlxEmbeddingOrQuantized",
    "MlxEngramMemoryModule",
    "MlxHybridGQAAttention",
    "MlxLinearOrQuantized",
    "MlxLogicalKVCache",
    "MlxOmniDecoderLayer",
    "MlxOmniForCausalLM",
    "MlxPairedSparseMoE",
    "MlxRMSNorm",
    "MlxSwiGLUExpert",
    "compute_ngram_hashes_np",
]
