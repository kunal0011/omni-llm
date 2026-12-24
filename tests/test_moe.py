from __future__ import annotations

import torch

from omni_llm.model.configuration_omni import OmniConfig
from omni_llm.model.moe import PairedSparseMoE, SwiGLUExpert


def _make_config(
    *,
    num_experts: int = 8,
    hidden_size: int = 16,
    expert_intermediate_size: int = 12,
    top_k: int = 2,
    routing_mode: str = "paired",
    router_bias_gamma: float = 1e-3,
    router_z_loss_coef: float = 1e-4,
    max_loops: int = 3,
) -> OmniConfig:
    return OmniConfig(
        vocab_size=128,
        hidden_size=hidden_size,
        num_prelude_layers=1,
        num_core_layers=2,
        num_coda_layers=1,
        max_loops=max_loops,
        default_num_loops=max_loops,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        max_position_embeddings=64,
        sliding_window_size=8,
        global_attn_stride=4,
        num_experts=num_experts,
        expert_intermediate_size=expert_intermediate_size,
        top_k=top_k,
        routing_mode=routing_mode,
        router_bias_gamma=router_bias_gamma,
        router_z_loss_coef=router_z_loss_coef,
        engram_layers=[0],
        engram_ngram_orders=[2, 3],
        engram_heads_per_order=2,
        engram_dim=4,
    )


def _set_one_hot_experts(moe: PairedSparseMoE) -> None:
    """Configure each expert i to emit the basis vector e_i for any input with x[..., 0] > 0."""
    with torch.no_grad():
        for i, expert in enumerate(moe.experts):
            expert.gate_proj.weight.zero_()
            expert.up_proj.weight.zero_()
            expert.down_proj.weight.zero_()
            # silu(1.0) * 1.0 = silu(1.0); scale down_proj so output[i] == 1.0
            expert.gate_proj.weight[0, 0] = 1.0
            expert.up_proj.weight[0, 0] = 1.0
            expert.down_proj.weight[i, 0] = 1.0 / torch.nn.functional.silu(torch.tensor(1.0))


def test_paired_routing_selects_one_per_group() -> None:
    torch.manual_seed(0)
    cfg = _make_config(num_experts=8, hidden_size=16, routing_mode="paired")
    half = cfg.num_experts // 2
    moe = PairedSparseMoE(cfg, layer_idx=1)

    assert moe.router.bias is None
    for expert in moe.experts:
        assert isinstance(expert, SwiGLUExpert)
        assert expert.gate_proj.bias is None
        assert expert.up_proj.bias is None
        assert expert.down_proj.bias is None

    _set_one_hot_experts(moe)
    x = torch.randn(3, 10, cfg.hidden_size)
    x[..., 0] = 1.0  # ensure each selected expert emits exact basis vector e_i

    out, _ = moe(x, loop_idx=0)
    assert out.shape == x.shape

    # With gate_scale=0 and one-hot experts, every token output has exact count 1 in A and 1 in B.
    group_a_counts = (out[..., :half] > 0.5).sum(dim=-1)
    group_b_counts = (out[..., half : cfg.num_experts] > 0.5).sum(dim=-1)
    assert torch.all(group_a_counts == 1)
    assert torch.all(group_b_counts == 1)
    assert torch.allclose(out[..., : cfg.num_experts].sum(dim=-1), torch.full((3, 10), 2.0), atol=1e-5)
    assert torch.allclose(out[..., cfg.num_experts :], torch.zeros(3, 10, cfg.hidden_size - cfg.num_experts))


def test_zero_gate_scale_gives_exact_unit_weights() -> None:
    torch.manual_seed(1)
    cfg = _make_config(num_experts=6, hidden_size=16, expert_intermediate_size=12, routing_mode="paired")
    half = cfg.num_experts // 2
    moe = PairedSparseMoE(cfg, layer_idx=0)

    assert moe.gate_scale.shape == ()
    assert moe.gate_scale.item() == 0.0

    expert_a_ref = SwiGLUExpert(cfg.hidden_size, cfg.expert_intermediate_size)
    expert_b_ref = SwiGLUExpert(cfg.hidden_size, cfg.expert_intermediate_size)

    with torch.no_grad():
        for i in range(half):
            moe.experts[i].load_state_dict(expert_a_ref.state_dict())
        for i in range(half, cfg.num_experts):
            moe.experts[i].load_state_dict(expert_b_ref.state_dict())

    x = torch.randn(2, 7, cfg.hidden_size)
    with torch.no_grad():
        out, _ = moe(x)
        expected = expert_a_ref(x) + expert_b_ref(x)

    assert torch.allclose(out, expected, atol=1e-5)


def test_per_loop_bias_buffer_isolation() -> None:
    torch.manual_seed(2)
    cfg = _make_config(num_experts=8, hidden_size=16, max_loops=3, router_bias_gamma=1e-2)

    prelude_moe = PairedSparseMoE(cfg, layer_idx=0)
    assert prelude_moe.expert_bias.shape == (1, cfg.num_experts)
    assert not prelude_moe.expert_bias.requires_grad

    core_moe = PairedSparseMoE(cfg, layer_idx=1)
    assert cfg.is_core_layer(1)
    assert core_moe.expert_bias.shape == (cfg.max_loops, cfg.num_experts)
    assert not core_moe.expert_bias.requires_grad
    assert "expert_bias" in dict(core_moe.named_buffers())
    assert "expert_bias" not in dict(core_moe.named_parameters())

    # Force imbalanced routing: tokens strongly prefer expert 0 in Group A and expert 4 in Group B.
    with torch.no_grad():
        core_moe.router.weight.zero_()
        core_moe.router.weight[0, 0] = 10.0
        core_moe.router.weight[4, 0] = 10.0

    initial_bias = core_moe.expert_bias.clone()
    x = torch.ones(2, 8, cfg.hidden_size)
    core_moe(x, loop_idx=1)
    core_moe.update_expert_bias()

    # Loop 1 changed with expected signs: overloaded experts decrease, unused increase.
    assert not torch.equal(core_moe.expert_bias[1], initial_bias[1])
    assert core_moe.expert_bias[1, 0] < 0.0
    assert torch.all(core_moe.expert_bias[1, 1:4] > 0.0)
    assert core_moe.expert_bias[1, 4] < 0.0
    assert torch.all(core_moe.expert_bias[1, 5:8] > 0.0)
    assert torch.allclose(core_moe.expert_bias[1].abs(), torch.full((8,), cfg.router_bias_gamma))

    # Other loop slots remain untouched.
    assert torch.equal(core_moe.expert_bias[0], initial_bias[0])
    assert torch.equal(core_moe.expert_bias[2], initial_bias[2])

    # Counts were reset: calling update_expert_bias again without forward is a no-op.
    after_update = core_moe.expert_bias.clone()
    core_moe.update_expert_bias()
    assert torch.equal(core_moe.expert_bias, after_update)


def test_z_loss_positive_and_differentiable() -> None:
    torch.manual_seed(3)
    cfg = _make_config(num_experts=8, hidden_size=16, router_z_loss_coef=1e-4)
    moe = PairedSparseMoE(cfg, layer_idx=1)

    x = torch.randn(2, 6, cfg.hidden_size)
    _, z_loss = moe(x, loop_idx=0)

    assert z_loss.ndim == 0
    assert z_loss.item() > 0.0
    assert moe.router.weight.grad is None

    z_loss.backward()
    assert moe.router.weight.grad is not None
    assert torch.isfinite(moe.router.weight.grad).all()
    assert moe.router.weight.grad.abs().sum().item() > 0.0


def test_global_routing_ablation_mode() -> None:
    torch.manual_seed(4)
    cfg = _make_config(num_experts=8, hidden_size=16, top_k=2, routing_mode="global")
    moe = PairedSparseMoE(cfg, layer_idx=1)
    _set_one_hot_experts(moe)

    x = torch.randn(2, 9, cfg.hidden_size)
    x[..., 0] = 1.0
    out, z_loss = moe(x, loop_idx=2)

    assert out.shape == x.shape
    assert z_loss.item() > 0.0
    # Every token activates exactly top_k=2 experts with unit weights at init.
    active_counts = (out[..., : cfg.num_experts] > 0.5).sum(dim=-1)
    assert torch.all(active_counts == cfg.top_k)
    assert torch.allclose(out[..., : cfg.num_experts].sum(dim=-1), torch.full((2, 9), 2.0), atol=1e-5)

    # Bias update works cleanly in global mode and isolates loop_idx=2.
    before = moe.expert_bias.clone()
    moe.update_expert_bias(gamma=1e-2)
    assert torch.equal(moe.expert_bias[0], before[0])
    assert torch.equal(moe.expert_bias[1], before[1])


def test_bf16_cast_preserves_fp32_bias_and_int64_counters() -> None:
    torch.manual_seed(5)
    cfg = _make_config(num_experts=8, hidden_size=16, max_loops=3, router_bias_gamma=1e-3)
    moe = PairedSparseMoE(cfg, layer_idx=1)

    # Set non-trivial fp32 bias near 0.5 where bf16 rounding would stall +/-1e-3 updates.
    init_bias = torch.full((cfg.num_experts,), 0.501, dtype=torch.float32)
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[0, 0] = 10.0  # force expert 0 overloaded in Group A
        moe.router.weight[4, 0] = 10.0  # force expert 4 overloaded in Group B
        moe.expert_bias[1].copy_(init_bias)

    moe.to(dtype=torch.bfloat16)

    assert moe.router.weight.dtype == torch.bfloat16
    assert moe.expert_bias.dtype == torch.float32
    assert moe._expert_counts.dtype == torch.int64
    assert moe._token_counts.dtype == torch.int64
    assert "expert_bias" in moe.state_dict()
    assert torch.allclose(moe.expert_bias[1], init_bias, atol=0.0)

    # Run repeated batches totaling > 256 tokens (where bf16 counters would stall at 256).
    x = torch.ones(4, 16, cfg.hidden_size, dtype=torch.bfloat16)
    num_batches = 5  # 5 * 64 = 320 tokens
    expected_tokens = num_batches * 64
    for _ in range(num_batches):
        out, z_loss = moe(x, loop_idx=1)
        assert out.dtype == torch.bfloat16
        assert z_loss.dtype == torch.float32

    assert moe._token_counts[1].item() == expected_tokens
    assert moe._expert_counts[1, 0].item() == expected_tokens
    assert moe._expert_counts[1, 4].item() == expected_tokens
    assert moe._expert_counts[1, 1:4].sum().item() == 0
    assert moe._expert_counts[1, 5:8].sum().item() == 0

    moe.update_expert_bias()

    expected_signs = torch.tensor([-1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    expected_bias = init_bias + cfg.router_bias_gamma * expected_signs
    assert moe.expert_bias.dtype == torch.float32
    assert torch.equal(moe.expert_bias[1], expected_bias)
    assert torch.equal(moe.expert_bias[0], torch.zeros(cfg.num_experts, dtype=torch.float32))
    assert torch.equal(moe.expert_bias[2], torch.zeros(cfg.num_experts, dtype=torch.float32))
    assert moe._token_counts[1].item() == 0
    assert moe._expert_counts[1].sum().item() == 0

