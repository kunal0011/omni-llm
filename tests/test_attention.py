from __future__ import annotations

import torch

from omni_llm.model.attention import (
    HybridGQAAttention,
    LogicalKVCache,
    RMSNorm,
    RotaryEmbedding,
    build_causal_swa_mask,
)
from omni_llm.model.configuration_omni import OmniConfig


def _make_config() -> OmniConfig:
    return OmniConfig(
        vocab_size=256,
        hidden_size=64,
        num_prelude_layers=1,
        num_core_layers=2,
        num_coda_layers=1,
        max_loops=3,
        default_num_loops=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        max_position_embeddings=128,
        sliding_window_size=4,
        global_attn_stride=4,
        num_experts=4,
        expert_intermediate_size=32,
        top_k=2,
        routing_mode="paired",
        engram_layers=[0],
        engram_ngram_orders=[2, 3],
        engram_heads_per_order=4,
        engram_dim=8,
    )


def test_qk_norm_and_no_bias() -> None:
    cfg = _make_config()
    attn = HybridGQAAttention(cfg, layer_idx=0)

    for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        proj = getattr(attn, proj_name)
        assert proj.bias is None, f"{proj_name} must be bias-free"

    assert isinstance(attn.q_norm, RMSNorm)
    assert isinstance(attn.k_norm, RMSNorm)
    assert attn.q_norm.weight.shape == (cfg.head_dim,)
    assert attn.k_norm.weight.shape == (cfg.head_dim,)
    assert isinstance(attn.rotary_emb, RotaryEmbedding)


def test_causal_invariance() -> None:
    torch.manual_seed(0)
    cfg = _make_config()
    x = torch.randn(2, 10, cfg.hidden_size)
    x_perturbed = x.clone()
    t = 5
    x_perturbed[:, t + 1 :, :] += 10.0

    for layer_idx in (0, 3):  # local SWA and global
        attn = HybridGQAAttention(cfg, layer_idx=layer_idx).eval()
        with torch.no_grad():
            y = attn(x)
            y_perturbed = attn(x_perturbed)
        assert torch.allclose(y[:, : t + 1, :], y_perturbed[:, : t + 1, :], atol=1e-6)
        assert not torch.allclose(y[:, t + 1 :, :], y_perturbed[:, t + 1 :, :], atol=1e-4)


def test_swa_mask_blocks_tokens_beyond_window() -> None:
    torch.manual_seed(1)
    cfg = _make_config()
    assert cfg.sliding_window_size == 4
    assert not cfg.is_global_attention(0)
    assert cfg.is_global_attention(3)

    x = torch.randn(2, 8, cfg.hidden_size)
    x_perturbed = x.clone()
    x_perturbed[:, 0, :] += 25.0

    local_attn = HybridGQAAttention(cfg, layer_idx=0).eval()
    global_attn = HybridGQAAttention(cfg, layer_idx=3).eval()

    with torch.no_grad():
        y_local = local_attn(x)
        y_local_p = local_attn(x_perturbed)
        y_global = global_attn(x)
        y_global_p = global_attn(x_perturbed)

    # With window_size=4, position 5 attends only to [2, 3, 4, 5], not position 0.
    assert torch.allclose(y_local[:, 5, :], y_local_p[:, 5, :], atol=1e-6)
    # Global layer attends across all causal positions including position 0.
    assert not torch.allclose(y_global[:, 5, :], y_global_p[:, 5, :], atol=1e-4)

    mask = build_causal_swa_mask(
        q_len=6, kv_len=6, window_size=4, q_offset=0, device=x.device, dtype=x.dtype
    )
    assert mask.shape == (1, 1, 6, 6)
    assert mask[0, 0, 5, 0].item() < 0
    assert mask[0, 0, 5, 1].item() < 0
    assert mask[0, 0, 5, 2].item() == 0.0
    assert mask[0, 0, 5, 5].item() == 0.0


def test_logical_kv_cache_isolation_and_decode_parity() -> None:
    torch.manual_seed(2)
    cfg = _make_config()
    total_len = 18
    prefill_len = 12
    x = torch.randn(2, total_len, cfg.hidden_size)

    # Verify logical cache isolation across distinct logical layers.
    isolation_cache = LogicalKVCache(num_logical_layers=cfg.logical_layer_count())
    k0 = torch.randn(2, cfg.num_key_value_heads, 3, cfg.head_dim)
    v0 = torch.randn(2, cfg.num_key_value_heads, 3, cfg.head_dim)
    k1 = torch.randn(2, cfg.num_key_value_heads, 5, cfg.head_dim)
    v1 = torch.randn(2, cfg.num_key_value_heads, 5, cfg.head_dim)

    out_k0, out_v0 = isolation_cache.update(0, k0, v0)
    k0_snapshot = out_k0.clone()
    v0_snapshot = out_v0.clone()

    isolation_cache.update(1, k1, v1)
    assert isolation_cache.seq_len(0) == 3
    assert isolation_cache.seq_len(1) == 5
    assert isolation_cache.seq_len(2) == 0

    check_k0, check_v0 = isolation_cache.update(
        0,
        torch.empty(2, cfg.num_key_value_heads, 0, cfg.head_dim),
        torch.empty(2, cfg.num_key_value_heads, 0, cfg.head_dim),
    )
    assert torch.equal(check_k0, k0_snapshot)
    assert torch.equal(check_v0, v0_snapshot)

    isolation_cache.reset()
    assert isolation_cache.seq_len(0) == 0
    assert isolation_cache.seq_len(1) == 0

    # Verify prefill [0..11] + token-by-token decode past window_size=4 matches full forward.
    local_attn = HybridGQAAttention(cfg, layer_idx=0).eval()
    global_attn = HybridGQAAttention(cfg, layer_idx=3).eval()

    for attn, logical_idx in ((local_attn, 0), (global_attn, 5)):
        cache = LogicalKVCache(num_logical_layers=cfg.logical_layer_count())
        with torch.no_grad():
            full_out = attn(x)
            prefill_out = attn(
                x[:, :prefill_len, :],
                position_offset=0,
                kv_cache=cache,
                logical_layer_idx=logical_idx,
            )
            assert cache.seq_len(logical_idx) == prefill_len
            # Confirm other logical slots remain untouched.
            other_idx = logical_idx + 1
            assert cache.seq_len(other_idx) == 0

            decoded = [prefill_out]
            for pos in range(prefill_len, total_len):
                step_out = attn(
                    x[:, pos : pos + 1, :],
                    position_offset=pos,
                    kv_cache=cache,
                    logical_layer_idx=logical_idx,
                )
                decoded.append(step_out)
                assert cache.seq_len(logical_idx) == pos + 1
                assert cache.seq_len(other_idx) == 0

            cat_out = torch.cat(decoded, dim=1)
        assert torch.allclose(cat_out, full_out, atol=1e-4)


def test_rotary_embedding_preserves_fp32_and_no_register_buffer_in_forward(monkeypatch) -> None:
    rope = RotaryEmbedding(head_dim=16, max_position_embeddings=32, theta=1_000_000.0)
    rope = rope.to(dtype=torch.bfloat16)

    assert rope.inv_freq.dtype == torch.float32
    assert rope._cos_cached.dtype == torch.float32
    assert rope._sin_cached.dtype == torch.float32

    def _forbid_register_buffer(*args, **kwargs):
        raise AssertionError("register_buffer must not be called inside RotaryEmbedding.forward")

    monkeypatch.setattr(rope, "register_buffer", _forbid_register_buffer)

    cos, sin = rope(seq_len=48, offset=0, device="cpu", dtype=torch.bfloat16)
    assert cos.shape == (48, 16)
    assert sin.shape == (48, 16)
    assert cos.dtype == torch.bfloat16
    assert rope.inv_freq.dtype == torch.float32
    assert rope._cos_cached.shape[0] >= 48
