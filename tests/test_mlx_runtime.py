"""Tests for native Apple Silicon MLX runtime, QLoRA trainer, and PyTorch parity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

mx = pytest.importorskip("mlx.core")

from omni_llm.cli import build_parser
from omni_llm.export.export_mlx import export_mlx_bundle
from omni_llm.export.mlx_runtime import MlxOmniForCausalLM, compute_ngram_hashes_np
from omni_llm.model.configuration_omni import OmniConfig
from omni_llm.model.engram import compute_ngram_hashes
from omni_llm.model.modeling_omni import OmniForCausalLM
from omni_llm.training.checkpoint import save_atomic_checkpoint
from omni_llm.training.mlx_train import (
    apply_lora,
    load_lora_adapters,
    merge_lora_to_pytorch_checkpoint,
    run_mlx_dpo,
    run_mlx_grpo,
    run_mlx_lm_train,
)
from omni_llm.training.optim import build_gpu_optimizer

TINY_CFG = Path(__file__).resolve().parent.parent / "configs" / "tiny.yaml"


def _make_tiny_pt_ckpt(tmp_path: Path, *, tie: bool = True, seed: int = 7) -> tuple[OmniForCausalLM, Path]:
    torch.manual_seed(seed)
    cfg = OmniConfig.from_yaml(TINY_CFG)
    cfg.tie_word_embeddings = tie
    model = OmniForCausalLM(cfg).eval()
    # Non-zero loop_embed/loop_gate/beta/gate_scale so looped & Engram & MoE paths are all exercised.
    with torch.no_grad():
        model.loop_embed.normal_(0.0, 0.05)
        model.loop_gate.normal_(0.0, 0.2)
        for mod in model.engram_modules():
            mod.beta.fill_(0.25)
        for layer in model.layers:
            layer.mlp.gate_scale.fill_(0.35)
            layer.mlp.expert_bias.normal_(0.0, 0.05)

    opt = build_gpu_optimizer(model, lr=1e-4, weight_decay=0.0, use_8bit=False)
    ckpt_dir = save_atomic_checkpoint(
        output_root=tmp_path / "pt_ckpts",
        step=1,
        model=model,
        optimizer_gpu=opt,
        optimizer_engram=None,
        trainer_state={"step": 1, "stage": "test"},
        save_engram_master=False,
    )
    return model, ckpt_dir


def test_ngram_hash_bit_exact_parity() -> None:
    cfg = OmniConfig.from_yaml(TINY_CFG)
    ids = np.array([[1, 23, 5, 199, 0, 12], [7, 8, 9, 10, 11, 12]], dtype=np.int64)
    n_tables = len(cfg.engram_ngram_orders) * cfg.engram_heads_per_order

    pt_hashes = compute_ngram_hashes(
        torch.from_numpy(ids),
        orders=cfg.engram_ngram_orders,
        table_sizes=cfg.engram_table_sizes[:n_tables],
        multipliers=cfg.engram_hash_multipliers[:n_tables],
        bos_canonical_id=0,
    )
    np_hashes = compute_ngram_hashes_np(
        ids,
        orders=cfg.engram_ngram_orders,
        table_sizes=cfg.engram_table_sizes[:n_tables],
        multipliers=cfg.engram_hash_multipliers[:n_tables],
        bos_canonical_id=0,
    )

    assert len(pt_hashes) == len(np_hashes)
    for pt_h, np_h in zip(pt_hashes, np_hashes):
        assert np.array_equal(pt_h.numpy(), np_h.astype(np.int64))


@pytest.mark.parametrize("num_loops", [1, 2, 3])
def test_pytorch_vs_mlx_forward_parity(tmp_path: Path, num_loops: int) -> None:
    pt_model, ckpt_dir = _make_tiny_pt_ckpt(tmp_path)
    mlx_model = MlxOmniForCausalLM.from_pytorch_checkpoint(ckpt_dir, dtype="float32")

    ids_np = np.array([[2, 17, 45, 3, 88, 12, 6, 91], [9, 14, 15, 16, 17, 18, 19, 20]], dtype=np.int64)
    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(ids_np), num_loops=num_loops)
        pt_logits = pt_out.logits.float().numpy()
        pt_z = float(pt_out.aux_z_loss.item())

    mlx_logits_arr, mlx_z_arr = mlx_model(mx.array(ids_np, dtype=mx.int32), num_loops=num_loops, training=False)
    mx.eval(mlx_logits_arr, mlx_z_arr)
    mlx_logits = np.asarray(mlx_logits_arr)
    mlx_z = float(mlx_z_arr.item())

    max_diff = float(np.max(np.abs(pt_logits - mlx_logits)))
    assert max_diff < 1e-3, f"num_loops={num_loops} max_abs_diff={max_diff}"
    assert abs(pt_z - mlx_z) < 1e-5, f"num_loops={num_loops} z_diff={abs(pt_z - mlx_z)}"


def test_pytorch_vs_mlx_kv_cached_generation_parity(tmp_path: Path) -> None:
    pt_model, ckpt_dir = _make_tiny_pt_ckpt(tmp_path)
    mlx_model = MlxOmniForCausalLM.from_pytorch_checkpoint(ckpt_dir, dtype="float32")

    prompt_np = np.array([[3, 12, 7, 44, 19]], dtype=np.int64)
    pt_gen = pt_model.generate_tokens(
        torch.from_numpy(prompt_np),
        max_new_tokens=6,
        num_loops=3,
        temperature=0.0,
    ).numpy()
    mlx_gen = mlx_model.generate_tokens(
        prompt_np,
        max_new_tokens=6,
        num_loops=3,
        temperature=0.0,
    )
    assert np.array_equal(pt_gen, mlx_gen), f"PT={pt_gen.tolist()} vs MLX={mlx_gen.tolist()}"


def test_mlx_bundle_export_and_quantized_roundtrip(tmp_path: Path) -> None:
    _, ckpt_dir = _make_tiny_pt_ckpt(tmp_path)
    bundle_dir = export_mlx_bundle(ckpt_dir, tmp_path / "mlx_bundle", bits=4, engram_bits=8)

    assert (bundle_dir / "config.json").is_file()
    assert (bundle_dir / "mlx_manifest.json").is_file()
    assert (bundle_dir / "engram_int8.safetensors").is_file()
    manifest = json.loads((bundle_dir / "mlx_manifest.json").read_text(encoding="utf-8"))
    assert "engram_hash_multipliers" in manifest["architecture"]
    assert manifest["backbone_quantize"]["backbone_quantized"] is True

    mlx_model = MlxOmniForCausalLM.from_mlx_bundle(bundle_dir, gradient_checkpointing=True)
    ids_np = np.array([[1, 5, 9, 13, 2]], dtype=np.int64)
    logits, z_loss = mlx_model(mx.array(ids_np, dtype=mx.int32), num_loops=2, training=False)
    mx.eval(logits, z_loss)
    assert logits.shape == (1, 5, mlx_model.config.vocab_size)
    assert bool(np.isfinite(np.asarray(logits)).all())
    gen = mlx_model.generate_tokens(ids_np, max_new_tokens=4, num_loops=2, temperature=0.0)
    assert gen.shape == (1, 9)


def test_mlx_qlora_identity_train_sft_resume_and_merge(tmp_path: Path) -> None:
    pt_model, ckpt_dir = _make_tiny_pt_ckpt(tmp_path)
    mlx_model = MlxOmniForCausalLM.from_pytorch_checkpoint(ckpt_dir, dtype="float32", gradient_checkpointing=True)

    probe_ids = np.array([[4, 15, 22, 8, 31, 6]], dtype=np.int64)
    base_logits, _ = mlx_model(mx.array(probe_ids, dtype=mx.int32), num_loops=2, training=False)
    mx.eval(base_logits)
    base_logits_np = np.asarray(base_logits)
    orig_q_weight = np.asarray(mlx_model.layers[0].self_attn.q_proj.weight).copy()

    lora_meta = apply_lora(mlx_model, rank=4, alpha=8.0, train_loop_and_router=True)
    assert lora_meta["trainable_params"] > 0

    # Step-0 exact identity (lora_b initialized to zeros).
    step0_logits, _ = mlx_model(mx.array(probe_ids, dtype=mx.int32), num_loops=2, training=False)
    mx.eval(step0_logits)
    assert float(np.max(np.abs(np.asarray(step0_logits) - base_logits_np))) < 1e-5

    # Run SFT with assistant-only -100 masking on synthetic batches.
    batches = [
        {"input_ids": [4, 15, 22, 8, 31, 6, 11, 2], "labels": [-100, -100, -100, 8, 31, 6, 11, 2]}
        for _ in range(4)
    ]
    adapter_dir = tmp_path / "sft_adapter"
    summary = run_mlx_lm_train(
        mlx_model,
        batches,
        adapter_dir,
        max_steps=4,
        stage="sft",
        num_loops=2,
        lr=5e-3,
        save_every=2,
        log_every=0,
        chunk_size=4,
        lora_meta=lora_meta,
    )
    assert summary["step"] == 4
    assert len(summary["loss_history"]) == 4
    assert all(np.isfinite(x) for x in summary["loss_history"])
    assert summary["loss_history"][-1] < summary["loss_history"][0]

    # Base weights remain untouched while adapters trained.
    after_q_weight = np.asarray(mlx_model.layers[0].self_attn.q_proj.base.weight)
    assert np.array_equal(orig_q_weight, after_q_weight)

    # Save/load round-trip matches trained logits.
    trained_logits, _ = mlx_model(mx.array(probe_ids, dtype=mx.int32), num_loops=2, training=False)
    mx.eval(trained_logits)
    trained_logits_np = np.asarray(trained_logits)

    mlx_reloaded = MlxOmniForCausalLM.from_pytorch_checkpoint(ckpt_dir, dtype="float32")
    apply_lora(mlx_reloaded, rank=4, alpha=8.0, train_loop_and_router=True)
    load_lora_adapters(mlx_reloaded, adapter_dir)
    reloaded_logits, _ = mlx_reloaded(mx.array(probe_ids, dtype=mx.int32), num_loops=2, training=False)
    mx.eval(reloaded_logits)
    assert float(np.max(np.abs(np.asarray(reloaded_logits) - trained_logits_np))) < 1e-5

    # Merge adapters back into full PyTorch checkpoint and verify parity!
    merged_dir = merge_lora_to_pytorch_checkpoint(ckpt_dir, adapter_dir, tmp_path / "merged_pt")
    merged_pt = OmniForCausalLM.from_pretrained(merged_dir, torch_dtype=torch.float32).eval()
    with torch.no_grad():
        merged_logits = merged_pt(torch.from_numpy(probe_ids), num_loops=2).logits.float().numpy()
    diff = float(np.max(np.abs(merged_logits - trained_logits_np)))
    assert diff < 1e-3, f"Merged PyTorch vs MLX LoRA diff={diff}"


def test_mlx_dpo_and_grpo_smoke(tmp_path: Path) -> None:
    _, ckpt_dir = _make_tiny_pt_ckpt(tmp_path)
    mlx_model = MlxOmniForCausalLM.from_pytorch_checkpoint(ckpt_dir, dtype="float32")
    lora_meta = apply_lora(mlx_model, rank=4, alpha=8.0, train_loop_and_router=False)

    dpo_pairs = [
        {
            "chosen_input_ids": [1, 2, 3, 4, 5],
            "chosen_labels": [-100, -100, 3, 4, 5],
            "rejected_input_ids": [1, 2, 6, 7, 8],
            "rejected_labels": [-100, -100, 6, 7, 8],
        }
        for _ in range(2)
    ]
    dpo_res = run_mlx_dpo(
        mlx_model, dpo_pairs, tmp_path / "dpo_adapter", max_steps=2, num_loops=2, lr=1e-3, log_every=0, lora_meta=lora_meta
    )
    assert dpo_res["step"] == 2
    assert all(np.isfinite(x) for x in dpo_res["loss_history"])

    grpo_prompts = [
        {
            "input_ids": [1, 5, 9],
            "task": "math",
            "gold_answer": "42",
            "decode_fn": lambda ids: "The answer is #### 42" if (ids and ids[0] % 2 == 0) else "#### 0",
        }
        for _ in range(2)
    ]
    grpo_res = run_mlx_grpo(
        mlx_model,
        grpo_prompts,
        tmp_path / "grpo_adapter",
        max_steps=2,
        group_size=2,
        num_loops=2,
        max_new_tokens=4,
        lr=1e-3,
        log_every=0,
        lora_meta=lora_meta,
    )
    assert grpo_res["step"] == 2
    assert all(np.isfinite(x) for x in grpo_res["loss_history"])


def test_mlx_cli_subcommands_parse() -> None:
    parser = build_parser()
    a1 = parser.parse_args(
        ["mlx-train", "--bundle-dir", "/tmp/b", "--stage", "sft", "--tokenizer", "/tmp/t", "--output-dir", "/tmp/o", "--max-steps", "5"]
    )
    assert a1.command == "mlx-train" and a1.stage == "sft" and a1.max_steps == 5
    a2 = parser.parse_args(
        ["mlx-merge", "--base-ckpt-dir", "/tmp/base", "--adapter-dir", "/tmp/ad", "--output-dir", "/tmp/out"]
    )
    assert a2.command == "mlx-merge"
    a3 = parser.parse_args(
        ["mlx-generate", "--bundle-dir", "/tmp/b", "--tokenizer", "/tmp/t", "--prompt", "hello", "--num-loops", "3"]
    )
    assert a3.command == "mlx-generate" and a3.num_loops == 3


@pytest.mark.parametrize("seq_len", [8, 64])
def test_mlx_quantized_checkpointed_lora_all_adapters_receive_grads(tmp_path: Path, seq_len: int) -> None:
    """Regression test: every trainable lora_b must become nonzero with 4-bit bundle + mx.checkpoint."""
    _, ckpt_dir = _make_tiny_pt_ckpt(tmp_path)
    bundle_dir = export_mlx_bundle(ckpt_dir, tmp_path / "mlx_q4_bundle", bits=4, engram_bits=8)

    mlx_model = MlxOmniForCausalLM.from_mlx_bundle(bundle_dir, gradient_checkpointing=True)
    lora_meta = apply_lora(mlx_model, rank=4, alpha=8.0, train_loop_and_router=True)
    assert lora_meta["trainable_params"] > 0

    ids = [(i * 7 + 3) % mlx_model.config.vocab_size for i in range(seq_len)]
    batches = [{"input_ids": ids, "labels": ids} for _ in range(2)]
    adapter_dir = tmp_path / "q4_adapter"
    summary = run_mlx_lm_train(
        mlx_model,
        batches,
        adapter_dir,
        max_steps=2,
        stage="sft",
        num_loops=3,
        lr=1e-2,
        log_every=0,
        chunk_size=16,
        lora_meta=lora_meta,
    )
    assert summary["step"] == 2
    assert all(np.isfinite(x) for x in summary["loss_history"])

    saved = mx.load(str(adapter_dir / "adapters.safetensors"))
    lora_b_keys = sorted(k for k in saved.keys() if k.endswith(".lora_b"))
    assert len(lora_b_keys) > 0
    zero_keys = [k for k in lora_b_keys if float(mx.max(mx.abs(saved[k])).item()) == 0.0]
    assert not zero_keys, f"Zero lora_b tensors after checkpointed QLoRA training: {zero_keys}"
