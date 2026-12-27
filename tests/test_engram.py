"""Tests for host-offloaded Engram N-gram memory, sparse autograd, and CPU row-wise Adagrad."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from omni_llm.model.configuration_omni import OmniConfig
from omni_llm.model.engram import (
    EngramMemoryModule,
    HostOffloadedEmbeddingFn,
    RowWiseCPUAdagrad,
    build_canonical_vocab_map,
    compute_ngram_hashes,
)


def _tiny_engram_config(engram_master_dtype: str = "fp32") -> OmniConfig:
    return OmniConfig(
        vocab_size=256,
        hidden_size=32,
        num_prelude_layers=1,
        num_core_layers=2,
        num_coda_layers=1,
        max_loops=3,
        default_num_loops=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        sliding_window_size=16,
        global_attn_stride=4,
        num_experts=4,
        expert_intermediate_size=16,
        top_k=2,
        routing_mode="paired",
        engram_layers=[0],
        engram_ngram_orders=[2, 3],
        engram_heads_per_order=2,
        engram_dim=8,
        engram_table_sizes=[257, 263, 269, 271],
        engram_hash_multipliers=[
            3888144303861332309,
            9016591009773780679,
            3342872050095601351,
            2447723695350234533,
        ],
        engram_conv_kernel=4,
        engram_master_dtype=engram_master_dtype,
    )


def test_canonical_map_collapses_case_and_whitespace() -> None:
    vocab = {
        "<pad>": 0,
        " Apple": 1,
        "apple": 2,
        "  APPLE\t": 3,
        "\uff21\uff50\uff50\uff4c\uff45": 4,  # full-width NFKC "Apple"
        "banana": 5,
        "\u0120Apple": 6,  # GPT-style space marker
        "\u2581apple": 7,  # SentencePiece space marker
    }
    cmap = build_canonical_vocab_map(vocab, pad_id=0)
    assert cmap.dtype == torch.int32
    assert cmap.shape == (8,)

    apple_id = cmap[1].item()
    for tid in (1, 2, 3, 4, 6, 7):
        assert cmap[tid].item() == apple_id
    assert cmap[5].item() != apple_id
    assert cmap[0].item() != apple_id


def test_ngram_hashes_in_prime_range_and_causal() -> None:
    orders = [2, 3]
    primes = [257, 263, 269, 271]
    mults = [
        3888144303861332309,
        9016591009773780679,
        3342872050095601351,
        2447723695350234533,
    ]
    torch.manual_seed(0)
    ids = torch.randint(0, 200, (3, 12), dtype=torch.int32)
    hashes = compute_ngram_hashes(ids, orders=orders, table_sizes=primes, multipliers=mults, bos_canonical_id=0)

    assert len(hashes) == len(primes)
    for h, prime in zip(hashes, primes):
        assert h.dtype == torch.int64
        assert h.shape == ids.shape
        assert int(h.min().item()) >= 0
        assert int(h.max().item()) < prime

    # Changing token at t+1 must not affect hashes at positions <= t.
    for split_t in (0, 5, 10):
        ids_mod = ids.clone()
        ids_mod[:, split_t + 1 :] = (ids_mod[:, split_t + 1 :] + 37) % 200
        hashes_mod = compute_ngram_hashes(
            ids_mod, orders=orders, table_sizes=primes, multipliers=mults, bos_canonical_id=0
        )
        for h_orig, h_mod in zip(hashes, hashes_mod):
            assert torch.equal(h_orig[:, : split_t + 1], h_mod[:, : split_t + 1])


def test_zero_init_beta_identity() -> None:
    torch.manual_seed(42)
    cfg = _tiny_engram_config()
    module = EngramMemoryModule(cfg, layer_idx=0)

    assert float(module.beta.item()) == 0.0
    h = torch.randn(2, 10, cfg.hidden_size)
    ids = torch.randint(0, cfg.vocab_size, (2, 10))
    out = module(h, ids)

    assert out.shape == h.shape
    assert torch.allclose(out, h, atol=0.0, rtol=0.0)


def test_duplicate_token_sparse_grad_matches_dense() -> None:
    torch.manual_seed(123)
    vocab_size, dim = 64, 16
    table_master = torch.randn(vocab_size, dim, dtype=torch.float32)

    # Deliberately repeat indices across batch and time positions.
    indices = torch.tensor(
        [
            [3, 3, 7, 12, 3, 7],
            [7, 12, 12, 3, 0, 0],
        ],
        dtype=torch.int64,
    )
    upstream = torch.randn(2, 6, dim, dtype=torch.float32)

    # Dense reference gradient using nn.Embedding.
    dense_emb = nn.Embedding(vocab_size, dim)
    with torch.no_grad():
        dense_emb.weight.copy_(table_master)
    dense_out = dense_emb(indices)
    (dense_out * upstream).sum().backward()
    dense_grad = dense_emb.weight.grad
    assert dense_grad is not None

    # Sparse HostOffloadedEmbeddingFn gradient via grad_queue and grad_buffer.
    anchor = torch.zeros((), dtype=torch.float32, requires_grad=True)
    grad_queue: list[tuple[torch.Tensor, torch.Tensor]] = []
    grad_buffer = torch.zeros_like(table_master)
    sparse_out = HostOffloadedEmbeddingFn.apply(
        anchor, indices, table_master, grad_queue, torch.float32, grad_buffer
    )
    assert torch.allclose(sparse_out, dense_out, atol=1e-6)
    (sparse_out * upstream).sum().backward()

    assert len(grad_queue) == 1
    u_idx, u_grad = grad_queue[0]
    reconstructed = torch.zeros_like(table_master)
    reconstructed.index_add_(0, u_idx, u_grad)

    assert torch.allclose(grad_buffer, dense_grad, atol=1e-5)
    assert torch.allclose(reconstructed, dense_grad, atol=1e-5)


def test_fp32_master_persists_tiny_adagrad_updates() -> None:
    torch.manual_seed(7)
    cfg = _tiny_engram_config(engram_master_dtype="fp32")
    module = EngramMemoryModule(cfg, layer_idx=0)

    # Set table 0 row 5 to 1.0 so bf16 would round a 1e-5 update completely to zero.
    module.master_tables[0].fill_(1.0)
    before = module.master_tables[0][5].clone()

    opt = RowWiseCPUAdagrad()
    grad_vec = torch.ones(cfg.engram_dim, dtype=torch.float32)
    module.sparse_grad_queues[0].append(
        (torch.tensor([5], dtype=torch.int64), grad_vec.unsqueeze(0))
    )
    opt.attach_queues(module.sparse_grad_queues)
    opt.step(module.master_tables, lr=1e-5, eps=1e-8)

    after = module.master_tables[0][5]
    delta = (before - after).abs()
    assert module.master_tables[0].dtype == torch.float32
    assert torch.allclose(delta, torch.full_like(delta, 1e-5), atol=1e-7)
    assert torch.all(after != before)

    # Untouched row remains exact 1.0.
    assert torch.equal(module.master_tables[0][6], torch.ones(cfg.engram_dim))

    # export_bf16_tables() returns bf16 tensors, and load_bf16_tables() restores master dtype.
    exported = module.export_bf16_tables()
    assert len(exported) == len(module.master_tables)
    for k, t in exported.items():
        assert isinstance(k, str)
        assert t.dtype == torch.bfloat16
        assert t.device.type == "cpu"

    orig_ptrs = [tbl.data_ptr() for tbl in module.master_tables]
    module.master_tables[0].zero_()
    module.load_bf16_tables(exported)
    assert [tbl.data_ptr() for tbl in module.master_tables] == orig_ptrs
    assert module.master_tables[0].dtype == torch.float32
    assert torch.allclose(module.master_tables[0][5], torch.ones(cfg.engram_dim), atol=1e-2)


def test_adagrad_state_roundtrip() -> None:
    torch.manual_seed(99)
    tables_a = [torch.randn(32, 8, dtype=torch.float32), torch.randn(40, 8, dtype=torch.float32)]
    tables_b = [t.clone() for t in tables_a]

    grad_a0 = torch.randn_like(tables_a[0])
    grad_a1 = torch.randn_like(tables_a[1])
    tables_a[0].grad = grad_a0.clone()
    tables_a[1].grad = grad_a1.clone()

    opt_a = RowWiseCPUAdagrad()
    opt_a.step(tables_a, lr=1e-2, eps=1e-8)

    state = opt_a.state_dict()
    tables_b[0].copy_(tables_a[0])
    tables_b[1].copy_(tables_a[1])

    opt_b = RowWiseCPUAdagrad()
    opt_b.load_state_dict(state)

    # Second step with identical new gradients must produce identical updates.
    next_g0 = torch.randn_like(tables_a[0]) * 0.5
    next_g1 = torch.randn_like(tables_a[1]) * 0.5
    tables_a[0].grad = next_g0.clone()
    tables_a[1].grad = next_g1.clone()
    tables_b[0].grad = next_g0.clone()
    tables_b[1].grad = next_g1.clone()

    opt_a.step(tables_a, lr=5e-3, eps=1e-8)
    opt_b.step(tables_b, lr=5e-3, eps=1e-8)

    for ta, tb in zip(tables_a, tables_b):
        assert torch.allclose(ta, tb, atol=0.0, rtol=0.0)


def test_module_to_bfloat16_preserves_fp32_master_and_int32_canonical() -> None:
    cfg = _tiny_engram_config(engram_master_dtype="fp32")
    module = EngramMemoryModule(cfg, layer_idx=0)
    module_param_ids = {id(p) for p in module.parameters()}
    for tbl in module.master_tables:
        assert id(tbl) not in module_param_ids
        assert tbl.dtype == torch.float32
        assert tbl.device.type == "cpu"

    module = module.to(dtype=torch.bfloat16)

    # GPU fusion parameters are cast to bfloat16.
    assert module.w_k.weight.dtype == torch.bfloat16
    assert module.w_v.weight.dtype == torch.bfloat16
    assert module.beta.dtype == torch.bfloat16

    # CPU master tables stay fp32 on CPU, and canonical_id stays int32.
    for tbl in module.master_tables:
        assert tbl.dtype == torch.float32
        assert tbl.device.type == "cpu"
    assert module.canonical_id.dtype == torch.int32

    # Forward still runs cleanly under bf16 hidden states.
    h = torch.randn(2, 8, cfg.hidden_size, dtype=torch.bfloat16)
    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    out = module(h, ids)
    assert out.dtype == torch.bfloat16
    assert torch.allclose(out, h, atol=0.0, rtol=0.0)


def test_engram_backward_accumulates_sparse_queues_and_steps_adagrad() -> None:
    torch.manual_seed(11)
    cfg = _tiny_engram_config(engram_master_dtype="fp32")
    module = EngramMemoryModule(cfg, layer_idx=0)
    module.train()

    with torch.no_grad():
        module.beta.fill_(0.5)

    before_tables = [t.clone() for t in module.master_tables]
    h = torch.randn(2, 6, cfg.hidden_size, requires_grad=True)
    ids = torch.randint(0, cfg.vocab_size, (2, 6))
    out = module(h, ids)
    loss = out.pow(2).mean()
    loss.backward()

    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert module.beta.grad is not None and math.isfinite(float(module.beta.grad.item()))
    assert all(len(q) == 1 for q in module.sparse_grad_queues)

    opt = RowWiseCPUAdagrad(sparse_queues=module.sparse_grad_queues)
    opt.step(module.master_tables, lr=1e-2, eps=1e-8)

    # Active rows changed, queues drained.
    assert all(len(q) == 0 for q in module.sparse_grad_queues)
    assert any(not torch.equal(t, b) for t, b in zip(module.master_tables, before_tables))


def test_sparse_grad_queues_populate_when_hidden_requires_grad_false() -> None:
    torch.manual_seed(17)
    cfg = _tiny_engram_config(engram_master_dtype="fp32")
    module = EngramMemoryModule(cfg, layer_idx=0)
    module.train()

    with torch.no_grad():
        module.beta.fill_(0.5)

    h = torch.randn(2, 6, cfg.hidden_size, requires_grad=False)
    ids = torch.randint(0, cfg.vocab_size, (2, 6))
    out = module(h, ids)
    assert out.requires_grad
    out.pow(2).mean().backward()

    assert h.grad is None
    assert all(len(q) == 1 for q in module.sparse_grad_queues)
    assert all(q[0][1].dtype == torch.float32 and torch.isfinite(q[0][1]).all() for q in module.sparse_grad_queues)


def test_install_canonical_vocab_map_clones_per_engram_layer_for_safetensors(tmp_path) -> None:
    from safetensors.torch import save_file
    from omni_llm.model.engram import install_canonical_vocab_map
    from omni_llm.model.modeling_omni import OmniForCausalLM

    cfg = _tiny_engram_config()
    cfg.num_prelude_layers = 2
    cfg.engram_layers = [0, 1]
    cfg.engram_table_sizes = [257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347, 349]
    cfg.engram_hash_multipliers = [2 * i + 101 for i in range(16)]
    model = OmniForCausalLM(cfg)

    class _FakeTokenizer:
        pad_token_id = 0

        def get_vocab(self):
            return {"hello": 1, " Hello": 2, "world": 3}

    assert install_canonical_vocab_map(model, _FakeTokenizer()) is True
    mods = model.engram_modules()
    assert len(mods) == 2
    assert mods[0].canonical_id.data_ptr() != mods[1].canonical_id.data_ptr()
    assert torch.equal(mods[0].canonical_id, mods[1].canonical_id)
    save_file(
        {
            "layers.0.engram.canonical_id": mods[0].canonical_id,
            "layers.1.engram.canonical_id": mods[1].canonical_id,
        },
        str(tmp_path / "canon.safetensors"),
        metadata={"format": "pt"},
    )
