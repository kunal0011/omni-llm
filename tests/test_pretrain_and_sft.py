"""Tests for Task 10: GPU optimizer split, schedules, Stage 1 pretrain, and Stage 2 SFT."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch

from omni_llm.model.configuration_omni import OmniConfig
from omni_llm.model.modeling_omni import OmniForCausalLM
from omni_llm.training.checkpoint import find_latest_checkpoint, load_checkpoint
from omni_llm.training.optim import (
    build_gpu_optimizer,
    get_cosine_lr,
    get_curriculum_loops,
)
from omni_llm.training.pretrain import run_pretrain
from omni_llm.training.sft import run_sft

_TINY_YAML = Path(__file__).resolve().parent.parent / "configs" / "tiny.yaml"


def _make_tiny_model(seed: int = 42, engram_layers: list[int] | None = None) -> OmniForCausalLM:
    torch.manual_seed(seed)
    config = OmniConfig.from_yaml(_TINY_YAML)
    if engram_layers is not None:
        config = OmniConfig(
            **{
                **config.to_dict(),
                "engram_layers": engram_layers,
                "engram_table_sizes": None,
                "engram_hash_multipliers": None,
            }
        )
    model = OmniForCausalLM(config)
    return model


class _ResumableSyntheticStream:
    """Deterministic resumable batch stream exposing ``state_dict`` / ``load_state_dict``."""

    def __init__(self, batches: list[dict[str, torch.Tensor]]) -> None:
        self._batches = batches
        self._cursor = 0

    def state_dict(self) -> dict[str, Any]:
        return {"cursor": self._cursor}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._cursor = int(state["cursor"])

    def __iter__(self):
        while True:
            batch = self._batches[self._cursor % len(self._batches)]
            self._cursor += 1
            yield {k: v.clone() for k, v in batch.items()}


def test_weight_decay_param_groups_exclude_norms_and_loop_params() -> None:
    model = _make_tiny_model(seed=0)
    optimizer = build_gpu_optimizer(model, lr=1e-3, weight_decay=0.1, use_8bit=True)

    # On CPU, use_8bit gracefully falls back to standard AdamW.
    assert isinstance(optimizer, torch.optim.AdamW)

    decay_ids: set[int] = set()
    no_decay_ids: set[int] = set()
    for group in optimizer.param_groups:
        if math.isclose(group["weight_decay"], 0.1):
            decay_ids.update(id(p) for p in group["params"])
        elif math.isclose(group["weight_decay"], 0.0):
            no_decay_ids.update(id(p) for p in group["params"])
        else:
            raise AssertionError(f"Unexpected weight_decay={group['weight_decay']}")

    assert decay_ids, "Expected at least one parameter in weight_decay group"
    assert no_decay_ids, "Expected at least one parameter in no-decay group"
    assert decay_ids.isdisjoint(no_decay_ids)

    seen_special = set()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        pid = id(param)
        leaf = name.rsplit(".", 1)[-1]
        must_exclude = (
            param.ndim != 2
            or leaf in {"bias", "loop_embed", "loop_gate", "beta"}
            or "norm" in name
        )
        if must_exclude:
            assert pid in no_decay_ids, f"Expected {name} (shape={tuple(param.shape)}) in weight_decay=0.0"
            if leaf in {"loop_embed", "loop_gate", "beta"}:
                seen_special.add(leaf)
            if "norm" in name:
                seen_special.add("norm")
            if leaf == "bias":
                seen_special.add("bias")
        else:
            assert pid in decay_ids, f"Expected {name} (shape={tuple(param.shape)}) in weight_decay=0.1"

    assert seen_special == {"loop_embed", "loop_gate", "beta", "norm", "bias"}


def test_loop_curriculum_schedule() -> None:
    total = 100
    assert get_curriculum_loops(10, total) == 1
    assert get_curriculum_loops(25, total) == 2
    assert get_curriculum_loops(60, total) == 3

    # Also verify cosine LR helper boundaries and warmup.
    lr_start = get_cosine_lr(0, total_steps=100, warmup_steps=10, max_lr=1e-3, min_lr=1e-4)
    lr_peak = get_cosine_lr(10, total_steps=100, warmup_steps=10, max_lr=1e-3, min_lr=1e-4)
    lr_mid = get_cosine_lr(55, total_steps=100, warmup_steps=10, max_lr=1e-3, min_lr=1e-4)
    lr_end = get_cosine_lr(100, total_steps=100, warmup_steps=10, max_lr=1e-3, min_lr=1e-4)
    assert 0.0 < lr_start < lr_peak
    assert math.isclose(lr_peak, 1e-3, rel_tol=1e-6)
    assert math.isclose(lr_mid, 0.5 * (1e-3 + 1e-4), rel_tol=1e-6)
    assert math.isclose(lr_end, 1e-4, rel_tol=1e-6)


def test_pretrain_runs_and_decreases_loss_with_resume(tmp_path: Path) -> None:
    torch.manual_seed(7)
    model = _make_tiny_model(seed=7)
    vocab = model.config.vocab_size
    fixed_ids = torch.randint(0, vocab, (2, 16))
    batches = [{"input_ids": fixed_ids, "labels": fixed_ids.clone()}]
    stream = _ResumableSyntheticStream(batches)

    init_bias = [layer.mlp.expert_bias.detach().clone() for layer in model.layers]
    init_engram = [
        tbl.detach().clone()
        for mod in model.engram_modules()
        for tbl in mod.master_tables
    ]

    # Enable Engram contribution from step 0 so gradients flow into master tables.
    with torch.no_grad():
        for mod in model.engram_modules():
            mod.beta.fill_(0.5)

    config = {
        "learning_rate": 5e-3,
        "min_lr_ratio": 0.2,
        "engram_lr": 5e-2,
        "weight_decay": 0.1,
        "warmup_ratio": 0.0,
        "max_grad_norm": 1.0,
        "grad_accum_steps": 1,
        "save_every": 2,
        "keep_last_checkpoints": 2,
        "target_tokens": 1024,
        "compute_units_per_hour": 11.7,
    }

    out_dir = tmp_path / "pretrain_run"
    res1 = run_pretrain(
        model=model,
        train_iter=stream,
        config=config,
        output_dir=out_dir,
        max_steps=2,
        smoke_benchmark=True,
    )
    assert res1["step"] == 2
    assert res1["steps_run"] == 2
    assert len(res1["loss_history"]) == 2
    assert all(math.isfinite(x) for x in res1["loss_history"])
    assert res1["tokens_per_sec"] > 0.0
    assert res1["projected_cu"] > 0.0
    assert res1["cu_cap"] == 500.0
    assert res1["within_budget"] is (res1["projected_cu"] <= res1["cu_cap"])
    assert res1["fallback_steps"] == []

    ckpt_2 = find_latest_checkpoint(out_dir)
    assert ckpt_2 is not None and ckpt_2.name == "ckpt_step_2"

    # Verify steps 0->2 updated both buffers and capture exact step-2 snapshots from ckpt_step_2.
    step2_probe = _make_tiny_model(seed=123)
    load_checkpoint(ckpt_2, model=step2_probe, prefer_fp32_master=True)
    step2_bias = [layer.mlp.expert_bias.detach().clone() for layer in step2_probe.layers]
    step2_engram = [
        tbl.detach().clone()
        for mod in step2_probe.engram_modules()
        for tbl in mod.master_tables
    ]
    assert any(
        not torch.equal(cur, prev) for cur, prev in zip(step2_bias, init_bias)
    ), "Expected router expert_bias to update during steps 0->2"
    assert any(
        not torch.equal(cur, prev) for cur, prev in zip(step2_engram, init_engram)
    ), "Expected Engram fp32 master tables to update during steps 0->2"

    # Resume into a fresh model and stream from checkpoint step 2 -> step 4.
    model_resumed = _make_tiny_model(seed=999)
    stream_resumed = _ResumableSyntheticStream(batches)
    res2 = run_pretrain(
        model=model_resumed,
        train_iter=stream_resumed,
        config=config,
        output_dir=out_dir,
        max_steps=4,
        smoke_benchmark=True,
    )
    assert res2["start_step"] == 2
    assert res2["step"] == 4
    assert res2["steps_run"] == 2
    assert res2["resumed_from"] == str(ckpt_2)
    assert stream_resumed.state_dict()["cursor"] == 4
    assert len(res2["loss_history"]) == 2
    assert all(math.isfinite(x) for x in res2["loss_history"])
    assert res2["tokens_per_sec"] > 0.0
    assert res2["projected_cu"] > 0.0

    full_losses = res1["loss_history"] + res2["loss_history"]
    assert full_losses[-1] < full_losses[0], f"Expected loss decrease, got {full_losses}"

    # Router expert_bias must have updated specifically during resumed steps 2->4.
    assert any(
        not torch.equal(layer.mlp.expert_bias, prev)
        for layer, prev in zip(model_resumed.layers, step2_bias)
    ), "Expected router expert_bias to update after resumed optimizer steps 2->4"

    # Host fp32 Engram master tables must have updated specifically during resumed steps 2->4.
    cur_engram = [
        tbl.detach()
        for mod in model_resumed.engram_modules()
        for tbl in mod.master_tables
    ]
    assert cur_engram, "Expected Engram modules in tiny model"
    assert any(
        not torch.equal(cur, prev) for cur, prev in zip(cur_engram, step2_engram)
    ), "Expected Engram fp32 master tables to update during resumed steps 2->4"


def test_sft_masks_non_assistant_labels_and_decreases_loss(tmp_path: Path) -> None:
    torch.manual_seed(13)
    model = _make_tiny_model(seed=13)
    vocab = model.config.vocab_size
    input_ids = torch.randint(0, vocab, (2, 16))
    labels = input_ids.clone()
    labels[:, :8] = -100  # mask prompt tokens
    stream = _ResumableSyntheticStream([{"input_ids": input_ids, "labels": labels}])

    # Check that outputs.loss already equals lm_loss + aux_z_loss and is only evaluated on assistant tokens.
    model.eval()
    with torch.no_grad():
        out_masked = model(input_ids=input_ids, labels=labels, num_loops=model.config.default_num_loops)
        assert out_masked.lm_loss is not None
        assert out_masked.aux_z_loss is not None
        assert torch.allclose(out_masked.loss, out_masked.lm_loss + out_masked.aux_z_loss, atol=1e-6)

    config = {
        "learning_rate": 5e-3,
        "min_lr_ratio": 0.2,
        "engram_lr": 2e-2,
        "weight_decay": 0.05,
        "warmup_ratio": 0.0,
        "max_grad_norm": 1.0,
        "grad_accum_steps": 1,
        "save_every": 4,
    }

    res = run_sft(
        model=model,
        train_iter=stream,
        config=config,
        output_dir=tmp_path / "sft_run",
        max_steps=4,
    )
    assert res["step"] == 4
    assert res["steps_run"] == 4
    assert len(res["loss_history"]) == 4
    assert all(math.isfinite(x) for x in res["loss_history"])
    assert res["loss_history"][-1] < res["loss_history"][0], (
        f"Expected SFT loss to decrease, got {res['loss_history']}"
    )
    # Confirm lm_loss + aux_z_loss == loss without double-counting aux_z_loss.
    assert math.isclose(
        res["loss_history"][-1],
        res["lm_loss_history"][-1] + res["aux_z_loss_history"][-1],
        rel_tol=1e-5,
        abs_tol=1e-5,
    )


def test_max_wall_minutes_triggers_clean_checkpoint(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=21)
    fixed_ids = torch.randint(0, model.config.vocab_size, (1, 8))
    stream = _ResumableSyntheticStream([{"input_ids": fixed_ids, "labels": fixed_ids.clone()}])

    out_dir = tmp_path / "wall_limit_run"
    res = run_pretrain(
        model=model,
        train_iter=stream,
        config={"learning_rate": 1e-3, "engram_lr": 1e-2},
        output_dir=out_dir,
        max_steps=10,
        max_wall_minutes=0.0,
    )
    assert res["stopped_reason"] == "max_wall_minutes"
    assert res["steps_run"] == 0
    assert res["step"] == 0
    latest = find_latest_checkpoint(out_dir)
    assert latest is not None and latest.name == "ckpt_step_0"

    # Also verify SFT honors max_wall_minutes=0.0 cleanly.
    sft_dir = tmp_path / "sft_wall_limit_run"
    res_sft = run_sft(
        model=model,
        train_iter=stream,
        config={"learning_rate": 1e-3, "engram_lr": 1e-2},
        output_dir=sft_dir,
        max_steps=10,
        max_wall_minutes=0.0,
    )
    assert res_sft["stopped_reason"] == "max_wall_minutes"
    assert res_sft["steps_run"] == 0
    assert find_latest_checkpoint(sft_dir) is not None


def test_smoke_benchmark_cu_cap_and_enforce(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=31)
    fixed_ids = torch.randint(0, model.config.vocab_size, (1, 8))
    stream = _ResumableSyntheticStream([{"input_ids": fixed_ids, "labels": fixed_ids.clone()}])

    # Tiny cap with large target_tokens forces over-budget projection.
    over_cfg = {
        "learning_rate": 1e-3,
        "engram_lr": 1e-2,
        "target_tokens": 10**12,
        "compute_units_per_hour": 11.7,
        "cu_cap": 500.0,
    }
    res = run_pretrain(
        model=model,
        train_iter=stream,
        config=over_cfg,
        output_dir=tmp_path / "cu_flag",
        max_steps=1,
        smoke_benchmark=True,
    )
    assert res["cu_cap"] == 500.0
    assert res["within_budget"] is False
    assert len(res["fallback_steps"]) == 4

    with pytest.raises(RuntimeError, match=r"projected|Projected") as exc_info:
        run_pretrain(
            model=model,
            train_iter=stream,
            config={**over_cfg, "enforce_cu_cap": True},
            output_dir=tmp_path / "cu_enforce",
            max_steps=1,
            smoke_benchmark=True,
        )
    msg = str(exc_info.value)
    assert "500.00 CU" in msg
    assert "CU" in msg


def test_partial_grad_accum_rescales_engram_gradients(tmp_path: Path) -> None:
    batch = {"input_ids": torch.randint(0, 512, (2, 12))}
    batch["labels"] = batch["input_ids"].clone()

    def _run_once(grad_accum_steps: int, subdir: str) -> list[torch.Tensor]:
        model = _make_tiny_model(seed=77)
        with torch.no_grad():
            for mod in model.engram_modules():
                mod.beta.fill_(0.5)
        # Single-batch list exhausts after 1 microbatch.
        single_batch = [{k: v.clone() for k, v in batch.items()}]
        res = run_pretrain(
            model=model,
            train_iter=single_batch,
            config={
                "learning_rate": 1e-3,
                "engram_lr": 5e-2,
                "grad_accum_steps": grad_accum_steps,
                "warmup_ratio": 0.0,
            },
            output_dir=tmp_path / subdir,
            max_steps=2,
        )
        assert res["stopped_reason"] == "data_exhausted"
        assert res["step"] == 1
        return [
            tbl.detach().clone()
            for mod in model.engram_modules()
            for tbl in mod.master_tables
        ]

    tables_full = _run_once(grad_accum_steps=1, subdir="accum_1")
    tables_partial = _run_once(grad_accum_steps=3, subdir="accum_3")
    assert tables_full and len(tables_full) == len(tables_partial)
    for t_full, t_partial in zip(tables_full, tables_partial):
        assert torch.allclose(t_full, t_partial, atol=1e-6, rtol=1e-5)


def test_pretrain_saves_final_checkpoint_when_not_multiple_of_save_every(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=55)
    fixed_ids = torch.randint(0, model.config.vocab_size, (1, 10))
    stream = _ResumableSyntheticStream([{"input_ids": fixed_ids, "labels": fixed_ids.clone()}])

    out_dir = tmp_path / "final_save_out"
    drive_dir = tmp_path / "final_save_drive"
    res = run_pretrain(
        model=model,
        train_iter=stream,
        config={
            "learning_rate": 1e-3,
            "engram_lr": 1e-2,
            "save_every": 2,
            "keep_last_checkpoints": 2,
            "drive_dir": str(drive_dir),
        },
        output_dir=out_dir,
        max_steps=5,
    )
    assert res["step"] == 5
    assert res["stopped_reason"] == "completed"
    assert res["checkpoint_path"] == str(out_dir / "ckpt_step_5")
    assert (out_dir / "ckpt_step_5").is_dir()
    assert (drive_dir / "ckpt_step_5").is_dir()
    latest = find_latest_checkpoint(out_dir)
    assert latest is not None and latest.name == "ckpt_step_5"
