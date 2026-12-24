from __future__ import annotations

import json
import random
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from safetensors.torch import load_file

from omni_llm.model.configuration_omni import OmniConfig
from omni_llm.model.engram import RowWiseCPUAdagrad
from omni_llm.model.modeling_omni import OmniForCausalLM
from omni_llm.training.checkpoint import (
    find_latest_checkpoint,
    load_checkpoint,
    save_atomic_checkpoint,
    sync_checkpoint,
)

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def _make_tiny_model(seed: int = 0) -> OmniForCausalLM:
    torch.manual_seed(seed)
    cfg = OmniConfig.from_yaml(CONFIGS_DIR / "tiny.yaml")
    model = OmniForCausalLM(cfg)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(seed + 100)
        model.loop_embed.copy_(torch.randn(model.loop_embed.shape, generator=gen) * 0.05)
        model.loop_gate.copy_(torch.randn(model.loop_gate.shape, generator=gen) * 0.25)
        for layer in model.layers:
            layer.mlp.gate_scale.fill_(0.3)
            if layer.engram is not None:
                layer.engram.beta.fill_(0.2)
    return model


def _collect_engram_tables(model: OmniForCausalLM) -> list[torch.Tensor]:
    tables: list[torch.Tensor] = []
    for mod in model.engram_modules():
        tables.extend(mod.master_tables)
    return tables


def _run_one_training_step(
    model: OmniForCausalLM,
    opt_gpu: torch.optim.Optimizer,
    opt_engram: RowWiseCPUAdagrad,
    input_ids: torch.Tensor,
) -> None:
    model.train()
    opt_gpu.zero_grad(set_to_none=True)
    for mod in model.engram_modules():
        mod.clear_grad_queues()

    out = model(input_ids=input_ids, labels=input_ids, num_loops=2)
    assert out.loss is not None
    out.loss.backward()

    opt_gpu.step()
    all_queues = [q for mod in model.engram_modules() for q in mod.sparse_grad_queues]
    opt_engram.attach_queues(all_queues)
    opt_engram.step(_collect_engram_tables(model), lr=1e-2)


def test_atomic_save_and_exact_resume(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=42)
    opt_gpu = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt_engram = RowWiseCPUAdagrad()

    input_ids = torch.randint(0, model.config.vocab_size, (2, 12))
    _run_one_training_step(model, opt_gpu, opt_engram, input_ids)

    random.seed(1234)
    _ = random.random()
    rng_torch = torch.get_rng_state().clone()
    rng_python = random.getstate()

    trainer_state = {
        "step": 10,
        "stream_cursor": {"dataset": "mix_a", "shard_idx": 3, "row_idx": 127},
        "rng_torch": rng_torch,
        "rng_python": rng_python,
    }

    # Snapshot exact pre-save tensors and optimizer states.
    ref_params = {k: v.detach().clone() for k, v in model.state_dict().items()}
    ref_master = [tbl.detach().clone() for tbl in _collect_engram_tables(model)]
    ref_opt_gpu = {
        k: {sk: sv.detach().clone() if isinstance(sv, torch.Tensor) else sv for sk, sv in v.items()}
        for k, v in opt_gpu.state_dict()["state"].items()
    }
    ref_opt_engram = opt_engram.state_dict()
    ref_engram_accs = [acc.detach().clone() for acc in ref_opt_engram["accumulators"]]

    ckpt_dir = save_atomic_checkpoint(
        output_root=tmp_path,
        step=10,
        model=model,
        optimizer_gpu=opt_gpu,
        optimizer_engram=opt_engram,
        trainer_state=trainer_state,
        save_engram_master=True,
        keep_last=2,
    )

    assert ckpt_dir == tmp_path / "ckpt_step_10"
    assert not (tmp_path / ".tmp_ckpt_step_10").exists()
    expected_files = {
        "config.json",
        "model.safetensors",
        "engram_tables.safetensors",
        "engram_master_fp32.pt",
        "optimizer_gpu.pt",
        "optimizer_engram_adagrad.pt",
        "trainer_state.json",
    }
    assert expected_files.issubset({p.name for p in ckpt_dir.iterdir()})

    # Verify Engram bf16 export and fp32 master precision on disk.
    bf16_disk = load_file(str(ckpt_dir / "engram_tables.safetensors"), device="cpu")
    assert all(t.dtype == torch.bfloat16 for t in bf16_disk.values())
    fp32_disk = torch.load(ckpt_dir / "engram_master_fp32.pt", map_location="cpu", weights_only=True)
    assert all(t.dtype == torch.float32 for t in fp32_disk.values())

    # Verify trainer_state.json is valid JSON.
    raw_json = json.loads((ckpt_dir / "trainer_state.json").read_text(encoding="utf-8"))
    assert raw_json["stream_cursor"] == {"dataset": "mix_a", "shard_idx": 3, "row_idx": 127}

    # Record data_ptr() before mutation and reload to verify in-place copy into master_tables.
    master_ptrs_before = [tbl.data_ptr() for tbl in _collect_engram_tables(model)]

    # Mutate weights, master tables, both optimizers, and RNG state.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.5)
        for tbl in _collect_engram_tables(model):
            tbl.add_(2.5)
    _run_one_training_step(model, opt_gpu, opt_engram, input_ids)
    torch.manual_seed(9999)
    random.seed(9999)

    loaded_state = load_checkpoint(
        ckpt_dir=ckpt_dir,
        model=model,
        optimizer_gpu=opt_gpu,
        optimizer_engram=opt_engram,
        prefer_fp32_master=True,
    )

    # Bitwise-identical model weights and preserved tied embedding.
    assert model.lm_head.weight is model.embed_tokens.weight
    for k, ref_v in ref_params.items():
        cur_v = model.state_dict()[k]
        assert torch.equal(cur_v, ref_v), f"Mismatch in {k}"

    # Bitwise-identical fp32 Engram master tables with preserved data_ptr().
    reloaded_tables = _collect_engram_tables(model)
    assert [tbl.data_ptr() for tbl in reloaded_tables] == master_ptrs_before
    for idx, (cur_t, ref_t) in enumerate(zip(reloaded_tables, ref_master)):
        assert cur_t.dtype == torch.float32
        assert cur_t.device.type == "cpu"
        assert torch.equal(cur_t, ref_t), f"Mismatch in master table {idx}"

    # Bitwise-identical GPU optimizer state.
    loaded_opt_gpu = opt_gpu.state_dict()["state"]
    assert set(loaded_opt_gpu.keys()) == set(ref_opt_gpu.keys())
    for param_id, ref_entry in ref_opt_gpu.items():
        cur_entry = loaded_opt_gpu[param_id]
        assert set(cur_entry.keys()) == set(ref_entry.keys())
        for sk, ref_sv in ref_entry.items():
            cur_sv = cur_entry[sk]
            if isinstance(ref_sv, torch.Tensor):
                assert torch.equal(cur_sv, ref_sv)
            else:
                assert cur_sv == ref_sv

    # Bitwise-identical CPU RowWiseAdagrad state.
    loaded_opt_engram = opt_engram.state_dict()
    assert loaded_opt_engram["step"] == ref_opt_engram["step"]
    for cur_acc, ref_acc in zip(loaded_opt_engram["accumulators"], ref_engram_accs):
        assert torch.equal(cur_acc, ref_acc)

    # Exact trainer state, cursor, and RNG states.
    assert loaded_state["step"] == 10
    assert loaded_state["stream_cursor"] == {"dataset": "mix_a", "shard_idx": 3, "row_idx": 127}
    assert torch.equal(loaded_state["rng_torch"], rng_torch)
    assert loaded_state["rng_python"] == rng_python


def test_find_latest_ignores_stale_tmp_dirs(tmp_path: Path) -> None:
    assert find_latest_checkpoint(tmp_path / "missing") is None
    assert find_latest_checkpoint(tmp_path) is None

    (tmp_path / "ckpt_step_2").mkdir()
    (tmp_path / "ckpt_step_5").mkdir()
    (tmp_path / ".tmp_ckpt_step_10").mkdir()
    (tmp_path / ".stale_ckpt_step_20_1234").mkdir()
    (tmp_path / "ckpt_step_99").write_text("not a dir", encoding="utf-8")

    assert find_latest_checkpoint(tmp_path) == tmp_path / "ckpt_step_5"

    # Verify numeric (not lexicographic) ordering: 10 > 5.
    (tmp_path / "ckpt_step_10").mkdir()
    assert find_latest_checkpoint(tmp_path) == tmp_path / "ckpt_step_10"


def test_keep_last_prunes_older_checkpoints(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=7)
    opt_gpu = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt_engram = RowWiseCPUAdagrad()

    for step in (1, 2, 3):
        save_atomic_checkpoint(
            output_root=tmp_path,
            step=step,
            model=model,
            optimizer_gpu=opt_gpu,
            optimizer_engram=opt_engram,
            trainer_state={"step": step},
            save_engram_master=False,
            keep_last=2,
        )

    remaining = sorted(p.name for p in tmp_path.iterdir() if p.is_dir())
    assert remaining == ["ckpt_step_2", "ckpt_step_3"]
    assert find_latest_checkpoint(tmp_path) == tmp_path / "ckpt_step_3"


def test_sync_checkpoint_copies_to_drive_dir(tmp_path: Path) -> None:
    src_root = tmp_path / "local"
    drive_root = tmp_path / "drive"
    model = _make_tiny_model(seed=11)
    opt_gpu = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt_engram = RowWiseCPUAdagrad()

    ckpt_dir = save_atomic_checkpoint(
        output_root=src_root,
        step=5,
        model=model,
        optimizer_gpu=opt_gpu,
        optimizer_engram=opt_engram,
        trainer_state={"step": 5, "stream_cursor": {"row_idx": 9}},
        save_engram_master=True,
        keep_last=2,
    )

    sync_checkpoint(ckpt_dir=ckpt_dir, drive_dir=drive_root)

    dst_dir = drive_root / ckpt_dir.name
    assert dst_dir.is_dir()
    assert not (drive_root / f".tmp_{ckpt_dir.name}").exists()

    src_files = {p.name: p.read_bytes() for p in ckpt_dir.iterdir() if p.is_file()}
    dst_files = {p.name: p.read_bytes() for p in dst_dir.iterdir() if p.is_file()}
    assert src_files.keys() == dst_files.keys()
    for name, content in src_files.items():
        assert dst_files[name] == content, f"Corrupted copy for {name}"


def test_load_checkpoint_falls_back_to_bf16_engram_tables(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=13)
    ckpt_dir = save_atomic_checkpoint(
        output_root=tmp_path,
        step=1,
        model=model,
        optimizer_gpu=None,
        optimizer_engram=None,
        trainer_state={"step": 1},
        save_engram_master=False,
        keep_last=2,
    )
    assert not (ckpt_dir / "engram_master_fp32.pt").exists()
    assert (ckpt_dir / "engram_tables.safetensors").is_file()

    expected_bf16_as_fp32 = [
        tbl.detach().to(torch.bfloat16).to(torch.float32).clone()
        for tbl in _collect_engram_tables(model)
    ]
    master_ptrs_before = [tbl.data_ptr() for tbl in _collect_engram_tables(model)]

    with torch.no_grad():
        for tbl in _collect_engram_tables(model):
            tbl.zero_()

    load_checkpoint(ckpt_dir, model, prefer_fp32_master=True)

    reloaded = _collect_engram_tables(model)
    assert [tbl.data_ptr() for tbl in reloaded] == master_ptrs_before
    for cur_t, exp_t in zip(reloaded, expected_bf16_as_fp32):
        assert cur_t.dtype == torch.float32
        assert torch.equal(cur_t, exp_t)


def test_sync_checkpoint_hf_excludes_optimizer_files_and_hides_token(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = _make_tiny_model(seed=19)
    opt_gpu = torch.optim.AdamW(model.parameters(), lr=1e-3)
    opt_engram = RowWiseCPUAdagrad()
    ckpt_dir = save_atomic_checkpoint(
        output_root=tmp_path,
        step=4,
        model=model,
        optimizer_gpu=opt_gpu,
        optimizer_engram=opt_engram,
        trainer_state={"step": 4},
        save_engram_master=True,
        keep_last=2,
    )

    secret_token = "hf_super_secret_token_value_do_not_leak"
    mock_api = MagicMock()
    with patch("huggingface_hub.HfApi", return_value=mock_api) as mock_cls:
        sync_checkpoint(
            ckpt_dir=ckpt_dir,
            drive_dir=None,
            hf_repo_id="org/omni-test",
            token=secret_token,
        )

    mock_cls.assert_called_once_with(token=secret_token)
    mock_api.upload_folder.assert_called_once()
    kwargs = mock_api.upload_folder.call_args.kwargs
    assert kwargs["repo_id"] == "org/omni-test"
    assert Path(kwargs["folder_path"]) == ckpt_dir
    patterns = kwargs["ignore_patterns"]
    assert any("optimizer" in p for p in patterns)
    assert "engram_master_fp32.pt" in patterns

    captured = capsys.readouterr()
    assert secret_token not in captured.out
    assert secret_token not in captured.err


def test_checkpoint_encodes_0d_scalar_tensors_and_ignores_trainer_state_on_hf_sync(
    tmp_path: Path,
) -> None:
    from omni_llm.training.checkpoint import HF_RELEASE_IGNORE_PATTERNS

    assert "trainer_state.json" in HF_RELEASE_IGNORE_PATTERNS

    model = _make_tiny_model(seed=23)
    scalar_int = torch.tensor(42, dtype=torch.int64)
    scalar_float = torch.tensor(3.14159, dtype=torch.float32)

    ckpt_dir = save_atomic_checkpoint(
        output_root=tmp_path,
        step=3,
        model=model,
        optimizer_gpu=None,
        optimizer_engram=None,
        trainer_state={
            "step": 3,
            "scalar_int": scalar_int,
            "scalar_float": scalar_float,
        },
        save_engram_master=True,
        keep_last=2,
    )

    loaded = load_checkpoint(ckpt_dir, model=model, prefer_fp32_master=True)
    assert loaded["scalar_int"].shape == ()
    assert loaded["scalar_int"].dtype == torch.int64
    assert int(loaded["scalar_int"].item()) == 42
    assert loaded["scalar_float"].shape == ()
    assert torch.allclose(loaded["scalar_float"], scalar_float)
