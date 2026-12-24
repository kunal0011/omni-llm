from __future__ import annotations

import warnings
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoConfig, AutoModelForCausalLM

from omni_llm.model.attention import LogicalKVCache
from omni_llm.model.configuration_omni import OmniConfig
from omni_llm.model.engram import EngramMemoryModule
from omni_llm.model.modeling_omni import (
    OmniCausalLMOutput,
    OmniDecoderLayer,
    OmniForCausalLM,
    OmniGenerationConfig,
)

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def _make_tiny_config(**overrides) -> OmniConfig:
    cfg = OmniConfig.from_yaml(CONFIGS_DIR / "tiny.yaml")
    for key, value in overrides.items():
        setattr(cfg, key, value)
    cfg._validate()
    return cfg


def _activate_all_branches(model: OmniForCausalLM, seed: int = 123) -> None:
    """Set non-zero loop, gate, Engram, and MoE scale parameters for rigorous parity tests."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.loop_embed.copy_(
            torch.randn(model.loop_embed.shape, generator=gen, dtype=model.loop_embed.dtype) * 0.05
        )
        model.loop_gate.copy_(
            torch.randn(model.loop_gate.shape, generator=gen, dtype=model.loop_gate.dtype) * 0.5
        )
        for layer in model.layers:
            layer.mlp.gate_scale.fill_(0.35)
            if layer.engram is not None:
                layer.engram.beta.fill_(0.25)


def test_forward_shapes_and_loss_all_loop_counts() -> None:
    torch.manual_seed(0)
    cfg = _make_tiny_config()
    model = OmniForCausalLM(cfg)
    model.eval()

    bsz, seq_len = 2, 16
    input_ids = torch.randint(0, cfg.vocab_size, (bsz, seq_len))
    labels = input_ids.clone()
    labels[:, :3] = -100

    for loops in (1, 2, 3):
        out = model(input_ids=input_ids, labels=labels, num_loops=loops)
        assert isinstance(out, OmniCausalLMOutput)
        assert out.logits is not None
        assert out.logits.shape == (bsz, seq_len, cfg.vocab_size)
        assert torch.isfinite(out.logits).all()

        assert out.loss is not None and out.loss.ndim == 0
        assert out.lm_loss is not None and out.lm_loss.ndim == 0
        assert out.aux_z_loss is not None and out.aux_z_loss.ndim == 0
        assert torch.isfinite(out.loss)
        assert torch.isfinite(out.lm_loss)
        assert torch.isfinite(out.aux_z_loss)
        assert torch.allclose(out.loss, out.lm_loss + out.aux_z_loss, atol=1e-6)
        assert out.loops_executed == loops

        tuple_out = model(input_ids=input_ids, labels=labels, num_loops=loops, return_dict=False)
        assert isinstance(tuple_out, tuple)
        assert torch.allclose(tuple_out[0], out.loss, atol=1e-6)
        assert torch.allclose(tuple_out[1], out.logits, atol=1e-6)

    # Confirm tied embeddings contract
    assert model.lm_head.weight is model.embed_tokens.weight
    # Confirm decoder layer type and Engram placement
    assert all(isinstance(layer, OmniDecoderLayer) for layer in model.layers)
    assert isinstance(model.layers[0].engram, EngramMemoryModule)
    assert model.layers[1].engram is None
    assert len(model.engram_modules()) == len(cfg.engram_layers)


def test_zero_init_extra_loops_match_1x() -> None:
    torch.manual_seed(1)
    cfg = _make_tiny_config()
    model = OmniForCausalLM(cfg)
    model.eval()

    assert torch.equal(model.loop_embed, torch.zeros_like(model.loop_embed))
    assert torch.equal(model.loop_gate[1:], torch.zeros_like(model.loop_gate[1:]))

    input_ids = torch.randint(0, cfg.vocab_size, (2, 12))
    out_1 = model(input_ids=input_ids, num_loops=1)
    out_2 = model(input_ids=input_ids, num_loops=2)
    out_3 = model(input_ids=input_ids, num_loops=3)

    assert torch.allclose(out_1.logits, out_2.logits, atol=1e-5)
    assert torch.allclose(out_1.logits, out_3.logits, atol=1e-5)

    # Mutating loop_gate[0] must NOT affect pass k=0 because k=0 uses exact 1.0 bypass.
    with torch.no_grad():
        model.loop_gate[0].fill_(5.0)
    out_1_after = model(input_ids=input_ids, num_loops=1)
    assert torch.equal(out_1.logits, out_1_after.logits)


def test_gradient_checkpointing_matches_eager() -> None:
    torch.manual_seed(2)
    cfg = _make_tiny_config()
    model_eager = OmniForCausalLM(cfg)
    _activate_all_branches(model_eager, seed=42)
    model_eager.gradient_checkpointing = False
    model_eager.train()

    model_ckpt = OmniForCausalLM(cfg)
    model_ckpt.load_state_dict(model_eager.state_dict())
    for e_src, e_dst in zip(model_eager.engram_modules(), model_ckpt.engram_modules()):
        for t_src, t_dst in zip(e_src.master_tables, e_dst.master_tables):
            t_dst.copy_(t_src)
    model_ckpt.gradient_checkpointing = True
    model_ckpt.train()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 14))
    labels = input_ids.clone()

    out_eager = model_eager(input_ids=input_ids, labels=labels, num_loops=3)
    out_eager.loss.backward()

    out_ckpt = model_ckpt(input_ids=input_ids, labels=labels, num_loops=3)
    out_ckpt.loss.backward()

    assert torch.allclose(out_eager.logits, out_ckpt.logits, atol=1e-5)
    assert torch.allclose(out_eager.loss, out_ckpt.loss, atol=1e-5)

    for (name_e, p_e), (name_c, p_c) in zip(
        model_eager.named_parameters(), model_ckpt.named_parameters()
    ):
        assert name_e == name_c
        if p_e.grad is None:
            assert p_c.grad is None, f"Unexpected grad for {name_c}"
        else:
            assert p_c.grad is not None, f"Missing grad for {name_c}"
            assert torch.allclose(p_e.grad, p_c.grad, atol=1e-4), (
                f"Grad mismatch for {name_e}: max diff {(p_e.grad - p_c.grad).abs().max().item()}"
            )

    # Check sparse CPU Engram gradient queues are populated once per table (not duplicated on recompute)
    for e_eager, e_ckpt in zip(model_eager.engram_modules(), model_ckpt.engram_modules()):
        for t_idx in range(e_eager.tables_per_layer):
            q_e = e_eager.sparse_grad_queues[t_idx]
            q_c = e_ckpt.sparse_grad_queues[t_idx]
            assert len(q_e) == len(q_c) == 1
            assert torch.equal(q_e[0][0], q_c[0][0])
            assert torch.allclose(q_e[0][1], q_c[0][1], atol=1e-4)

    # Ensure router bias update clears counters without error
    model_eager.update_all_router_biases()
    assert any(layer.mlp.expert_bias.abs().sum().item() > 0.0 for layer in model_eager.layers)


def test_kv_cache_decode_matches_full_forward_3x_loops() -> None:
    torch.manual_seed(3)
    # Use a small sliding_window_size so prefill + 6 decode steps genuinely crosses window_size.
    cfg = _make_tiny_config(sliding_window_size=8, max_position_embeddings=64)
    model = OmniForCausalLM(cfg)
    _activate_all_branches(model, seed=77)
    model.eval()

    prefill_len = 6
    decode_steps = 6  # total = 12 > sliding_window_size (8)
    total_len = prefill_len + decode_steps
    full_ids = torch.randint(0, cfg.vocab_size, (2, total_len))

    with torch.no_grad():
        full_out = model(input_ids=full_ids, num_loops=3, use_cache=False)

        cache = LogicalKVCache(cfg.logical_layer_count(3))
        prefill_out = model(
            input_ids=full_ids[:, :prefill_len],
            num_loops=3,
            past_key_values=cache,
            use_cache=True,
        )
        assert prefill_out.past_key_values is cache
        assert torch.allclose(
            prefill_out.logits, full_out.logits[:, :prefill_len, :], atol=1e-4
        )

        step_logits = []
        for step in range(decode_steps):
            tok = full_ids[:, prefill_len + step : prefill_len + step + 1]
            out_step = model(
                input_ids=tok,
                num_loops=3,
                past_key_values=cache,
                use_cache=True,
            )
            step_logits.append(out_step.logits)

        decoded_tail = torch.cat(step_logits, dim=1)
        assert cache.seq_len(0) == total_len
        assert cache.seq_len(cfg.logical_layer_count(3) - 1) == total_len
        assert torch.allclose(
            decoded_tail, full_out.logits[:, prefill_len:, :], atol=1e-4
        ), f"Max diff: {(decoded_tail - full_out.logits[:, prefill_len:, :]).abs().max().item()}"

        # Verify generate_tokens greedy parity matches manual argmax decode.
        prompt = full_ids[:1, :4]
        gen_cached = model.generate_tokens(prompt, max_new_tokens=6, num_loops=3, temperature=0.0)
        assert gen_cached.shape == (1, 10)
        gen_manual = prompt.clone()
        for _ in range(6):
            next_tok = model(input_ids=gen_manual, num_loops=3).logits[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_manual = torch.cat([gen_manual, next_tok], dim=1)
        assert torch.equal(gen_cached, gen_manual)


def test_early_exit_gate_stops_when_threshold_met() -> None:
    torch.manual_seed(4)
    cfg = _make_tiny_config(enable_early_exit=True, early_exit_threshold=0.0)
    model = OmniForCausalLM(cfg)
    _activate_all_branches(model, seed=19)
    model.eval()

    core_calls = 0
    hooks = []
    for i in range(cfg.num_prelude_layers, cfg.num_prelude_layers + cfg.num_core_layers):
        def _hook(_mod, _inp, _out):
            nonlocal core_calls
            core_calls += 1
        hooks.append(model.layers[i].register_forward_hook(_hook))

    try:
        input_ids = torch.randint(0, cfg.vocab_size, (1, 8))
        out = model(input_ids=input_ids, num_loops=3)
    finally:
        for h in hooks:
            h.remove()

    assert out.loops_executed == 1
    assert out.loops_executed < cfg.max_loops
    assert core_calls == cfg.num_core_layers

    # Also verify early_exit_threshold override on generate_tokens and EOS stopping.
    gen_ee = model.generate_tokens(
        input_ids,
        max_new_tokens=3,
        num_loops=3,
        temperature=0.0,
        early_exit_threshold=0.0,
    )
    assert gen_ee.shape == (1, 11)

    # Confirm top_p sampling path produces valid token IDs.
    gen_sample = model.generate_tokens(
        input_ids,
        max_new_tokens=4,
        num_loops=2,
        temperature=0.8,
        top_p=0.9,
        early_exit_threshold=None,
    )
    assert gen_sample.shape == (1, 12)
    assert int(gen_sample.min().item()) >= 0
    assert int(gen_sample.max().item()) < cfg.vocab_size


def test_save_and_load_with_engram_tables(tmp_path: Path) -> None:
    torch.manual_seed(5)
    cfg = _make_tiny_config()
    model = OmniForCausalLM(cfg)
    _activate_all_branches(model, seed=31)
    model.eval()

    # Roundtrip master tables through bf16 first so bf16 export comparison checks exact reload.
    engram_path = tmp_path / "engram_tables.safetensors"
    bf16_tables = model.export_engram_bf16()
    assert len(bf16_tables) == cfg.engram_table_count
    assert all(t.device.type == "cpu" and t.dtype == torch.bfloat16 for t in bf16_tables.values())
    for mod in model.engram_modules():
        mod.load_bf16_tables(bf16_tables)

    model.to("cpu")
    for mod in model.engram_modules():
        assert all(tbl.device.type == "cpu" and tbl.dtype == torch.float32 for tbl in mod.master_tables)

    model.save_pretrained(tmp_path)
    save_file(bf16_tables, str(engram_path))

    assert (tmp_path / "config.json").is_file()
    assert (tmp_path / "model.safetensors").is_file()
    assert engram_path.is_file()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 10))
    with torch.no_grad():
        ref_logits = model(input_ids=input_ids, num_loops=3).logits

    loaded_cfg = AutoConfig.from_pretrained(tmp_path)
    assert isinstance(loaded_cfg, OmniConfig)
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path)
    assert isinstance(reloaded, OmniForCausalLM)
    assert reloaded.lm_head.weight is reloaded.embed_tokens.weight

    loaded_engram = load_file(str(engram_path), device="cpu")
    reloaded.load_engram_tables(loaded_engram)
    reloaded.eval()

    with torch.no_grad():
        reloaded_logits = reloaded(input_ids=input_ids, num_loops=3).logits

    assert torch.allclose(ref_logits, reloaded_logits, atol=1e-5), (
        f"Max diff: {(ref_logits - reloaded_logits).abs().max().item()}"
    )


def test_generation_config_no_warning_and_top_k_none() -> None:
    cfg = _make_tiny_config()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = OmniForCausalLM(cfg)

    assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert model.generation_config_class is OmniGenerationConfig
    assert isinstance(model.generation_config, OmniGenerationConfig)
    assert model.generation_config.top_k is None


def test_to_bfloat16_preserves_cpu_fp32_engram_and_router_dtypes() -> None:
    torch.manual_seed(6)
    cfg = _make_tiny_config()
    model = OmniForCausalLM(cfg)
    _activate_all_branches(model, seed=11)

    model.to(dtype=torch.bfloat16)

    assert model.embed_tokens.weight.dtype == torch.bfloat16
    assert model.lm_head.weight.dtype == torch.bfloat16
    assert model.loop_embed.dtype == torch.bfloat16
    assert model.loop_gate.dtype == torch.bfloat16

    for mod in model.engram_modules():
        assert mod.canonical_id.dtype == torch.int32
        assert all(tbl.device.type == "cpu" and tbl.dtype == torch.float32 for tbl in mod.master_tables)

    for layer in model.layers:
        assert layer.mlp.expert_bias.dtype == torch.float32
        assert layer.mlp._expert_counts.dtype == torch.int64
        assert layer.mlp._token_counts.dtype == torch.int64

    input_ids = torch.randint(0, cfg.vocab_size, (2, 10))
    model.eval()
    with torch.no_grad():
        out = model(input_ids=input_ids, num_loops=3)
    assert out.logits.dtype == torch.bfloat16
    assert torch.isfinite(out.logits).all()


def test_forward_rejects_early_exit_with_kv_cache() -> None:
    torch.manual_seed(7)
    cfg = _make_tiny_config()
    model = OmniForCausalLM(cfg)
    model.eval()
    input_ids = torch.randint(0, cfg.vocab_size, (1, 6))
    cache = LogicalKVCache(cfg.logical_layer_count(3))

    with pytest.raises(ValueError, match="early exit.*LogicalKVCache"):
        model(input_ids=input_ids, num_loops=3, use_cache=True, early_exit_threshold=0.5)

    with pytest.raises(ValueError, match="early exit.*LogicalKVCache"):
        model(
            input_ids=input_ids,
            num_loops=3,
            past_key_values=cache,
            use_cache=False,
            early_exit_threshold=0.5,
        )

    cfg_ee = _make_tiny_config(enable_early_exit=True, early_exit_threshold=0.0)
    model_ee = OmniForCausalLM(cfg_ee)
    model_ee.eval()
    with pytest.raises(ValueError, match="early exit.*LogicalKVCache"):
        model_ee(input_ids=input_ids, num_loops=3, use_cache=True)


def test_core_layer_engram_kv_cache_isolation_across_loops() -> None:
    torch.manual_seed(8)
    cfg = _make_tiny_config(
        engram_layers=[1],  # core layer (prelude=1, core=[1, 2], coda=3)
        sliding_window_size=8,
        max_position_embeddings=64,
    )
    model = OmniForCausalLM(cfg)
    _activate_all_branches(model, seed=99)
    model.eval()

    prefill_len = 6
    decode_steps = 6
    full_ids = torch.randint(0, cfg.vocab_size, (2, prefill_len + decode_steps))

    with torch.no_grad():
        full_out = model(input_ids=full_ids, num_loops=3, use_cache=False)

        cache = LogicalKVCache(cfg.logical_layer_count(3))
        prefill_out = model(
            input_ids=full_ids[:, :prefill_len],
            num_loops=3,
            past_key_values=cache,
            use_cache=True,
        )
        assert torch.allclose(prefill_out.logits, full_out.logits[:, :prefill_len, :], atol=1e-4)

        # Logical indices for physical core layer 1 across 3 loop passes: 1, 3, 5.
        assert set(cache._engram_state.keys()) == {1, 3, 5}
        assert not torch.allclose(cache._engram_state[1][1], cache._engram_state[3][1], atol=1e-5)

        step_logits = []
        for step in range(decode_steps):
            tok = full_ids[:, prefill_len + step : prefill_len + step + 1]
            out_step = model(input_ids=tok, num_loops=3, past_key_values=cache, use_cache=True)
            step_logits.append(out_step.logits)

        decoded_tail = torch.cat(step_logits, dim=1)
        assert torch.allclose(decoded_tail, full_out.logits[:, prefill_len:, :], atol=1e-4), (
            f"Max diff: {(decoded_tail - full_out.logits[:, prefill_len:, :]).abs().max().item()}"
        )


def test_forward_all_ignore_labels_returns_zero_lm_loss_no_nan() -> None:
    torch.manual_seed(42)
    cfg = _make_tiny_config()
    model = OmniForCausalLM(cfg)
    _activate_all_branches(model, seed=17)
    model.train()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 10))
    all_masked_labels = torch.full_like(input_ids, -100)
    out = model(input_ids=input_ids, labels=all_masked_labels, num_loops=2)

    assert out.lm_loss is not None
    assert out.loss is not None
    assert float(out.lm_loss.item()) == 0.0
    assert torch.isfinite(out.loss).item()

    out.loss.backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"
