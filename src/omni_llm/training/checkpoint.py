"""Atomic checkpointing, crash recovery, and Drive/HF Hub sync helpers."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from omni_llm.model.engram import RowWiseCPUAdagrad
from omni_llm.model.modeling_omni import OmniForCausalLM

_CKPT_DIR_RE = re.compile(r"^ckpt_step_(\d+)$")
_TYPE_TAG = "__omni_type__"

_DTYPE_BY_NAME: dict[str, torch.dtype] = {
    "torch.uint8": torch.uint8,
    "torch.int8": torch.int8,
    "torch.int16": torch.int16,
    "torch.int32": torch.int32,
    "torch.int64": torch.int64,
    "torch.float16": torch.float16,
    "torch.bfloat16": torch.bfloat16,
    "torch.float32": torch.float32,
    "torch.float64": torch.float64,
    "torch.bool": torch.bool,
}

HF_RELEASE_IGNORE_PATTERNS: tuple[str, ...] = (
    "optimizer_*.pt",
    "optimizer_*.bin",
    "engram_master_fp32.pt",
    "trainer_state.json",
    ".tmp_*",
    ".stale_*",
    "*.tmp",
)


def _fsync_file(path: Path) -> None:
    with open(path, "rb") as fh:
        os.fsync(fh.fileno())


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_replace_dir(src: Path, dst: Path) -> None:
    """Atomically promote directory ``src`` to ``dst``, replacing existing ``dst`` if needed."""
    if not dst.exists():
        os.replace(src, dst)
        _fsync_dir(dst.parent)
        return

    backup = dst.parent / f".stale_{dst.name}_{os.getpid()}_{id(src)}"
    if backup.exists():
        shutil.rmtree(backup)

    os.replace(dst, backup)
    try:
        os.replace(src, dst)
    except Exception:
        os.replace(backup, dst)
        raise
    else:
        shutil.rmtree(backup, ignore_errors=True)
    _fsync_dir(dst.parent)


def _encode_state(value: Any) -> Any:
    if isinstance(value, Tensor):
        t = value.detach().to(device="cpu").contiguous()
        dtype_name = str(t.dtype)
        raw_bytes = t.reshape(-1).view(torch.uint8).numpy().tobytes()
        return {
            _TYPE_TAG: "torch_tensor",
            "dtype": dtype_name,
            "shape": list(t.shape),
            "data_b64": base64.b64encode(raw_bytes).decode("ascii"),
        }
    if isinstance(value, bytes):
        return {
            _TYPE_TAG: "bytes",
            "data_b64": base64.b64encode(value).decode("ascii"),
        }
    if isinstance(value, tuple):
        return {
            _TYPE_TAG: "tuple",
            "items": [_encode_state(item) for item in value],
        }
    if isinstance(value, list):
        return [_encode_state(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _encode_state(v) for k, v in value.items()}
    return value


def _decode_state(value: Any) -> Any:
    if isinstance(value, dict):
        tag = value.get(_TYPE_TAG)
        if tag == "torch_tensor":
            dtype = _DTYPE_BY_NAME[value["dtype"]]
            shape = tuple(int(dim) for dim in value["shape"])
            raw = bytearray(base64.b64decode(value["data_b64"]))
            if not raw:
                return torch.empty(shape, dtype=dtype)
            return torch.frombuffer(raw, dtype=torch.uint8).view(dtype).reshape(shape).clone()
        if tag == "bytes":
            return base64.b64decode(value["data_b64"])
        if tag == "tuple":
            return tuple(_decode_state(item) for item in value["items"])
        return {k: _decode_state(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_state(item) for item in value]
    return value


def _collect_tied_skip_keys(model: OmniForCausalLM, state_dict: dict[str, Tensor]) -> set[str]:
    tied_keys = getattr(model, "_tied_weights_keys", None)
    if not isinstance(tied_keys, dict):
        return set()
    skip: set[str] = set()
    for dst, src in tied_keys.items():
        if dst in state_dict and src in state_dict:
            dst_t = state_dict[dst]
            src_t = state_dict[src]
            if dst_t.numel() > 0 and dst_t.data_ptr() == src_t.data_ptr():
                skip.add(dst)
    return skip


def _collect_engram_master_fp32(model: OmniForCausalLM) -> dict[str, Tensor]:
    exported: dict[str, Tensor] = {}
    for mod in model.engram_modules():
        for t_idx, tbl in enumerate(mod.master_tables):
            exported[f"layer_{mod.layer_idx}.table_{t_idx}"] = (
                tbl.detach().to(device="cpu", dtype=torch.float32).contiguous()
            )
    return exported


def _load_engram_master_inplace(model: OmniForCausalLM, tensors: dict[str, Tensor]) -> None:
    with torch.no_grad():
        for mod in model.engram_modules():
            for t_idx in range(mod.tables_per_layer):
                key = f"layer_{mod.layer_idx}.table_{t_idx}"
                if key not in tensors:
                    raise KeyError(f"Missing Engram master table key {key!r}")
                src = tensors[key]
                dst = mod.master_tables[t_idx]
                if src.shape != dst.shape:
                    raise ValueError(
                        f"Shape mismatch for {key!r}: expected {tuple(dst.shape)}, got {tuple(src.shape)}"
                    )
                dst.copy_(src.detach().to(device="cpu", dtype=dst.dtype))


def _list_completed_checkpoints(output_root: Path) -> list[tuple[int, Path]]:
    if not output_root.exists() or not output_root.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for entry in output_root.iterdir():
        if not entry.is_dir():
            continue
        match = _CKPT_DIR_RE.match(entry.name)
        if match is not None:
            found.append((int(match.group(1)), entry))
    found.sort(key=lambda item: item[0])
    return found


def find_latest_checkpoint(output_root: str | Path) -> Path | None:
    """Return the highest-step completed ``ckpt_step_<N>`` directory, ignoring temp dirs."""
    checkpoints = _list_completed_checkpoints(Path(output_root))
    if not checkpoints:
        return None
    return checkpoints[-1][1]


def save_atomic_checkpoint(
    output_root: str | Path,
    step: int,
    model: OmniForCausalLM,
    optimizer_gpu: Any,
    optimizer_engram: RowWiseCPUAdagrad | None,
    trainer_state: dict[str, Any],
    save_engram_master: bool = True,
    keep_last: int = 2,
) -> Path:
    """Atomically write a full training checkpoint to ``ckpt_step_<step>`` and prune old ones."""
    step_int = int(step)
    if step_int < 0:
        raise ValueError(f"step must be non-negative, got {step}")
    keep_last_int = int(keep_last)
    if keep_last_int < 0:
        raise ValueError(f"keep_last must be non-negative, got {keep_last}")

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    tmp_dir = root / f".tmp_ckpt_step_{step_int}"
    final_dir = root / f"ckpt_step_{step_int}"

    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Config JSON.
        config_path = tmp_dir / "config.json"
        model.config.to_json_file(str(config_path))
        _fsync_file(config_path)

        # 2. Model weights (deduplicate tied weights so safetensors accepts them cleanly).
        raw_state = model.state_dict()
        skip_tied = _collect_tied_skip_keys(model, raw_state)
        model_tensors = {
            k: v.detach().to(device="cpu").contiguous()
            for k, v in raw_state.items()
            if k not in skip_tied
        }
        model_path = tmp_dir / "model.safetensors"
        save_file(model_tensors, str(model_path), metadata={"format": "pt"})
        _fsync_file(model_path)

        # 3. Engram bf16 export tables.
        engram_bf16 = model.export_engram_bf16()
        if engram_bf16:
            engram_bf16_path = tmp_dir / "engram_tables.safetensors"
            save_file(engram_bf16, str(engram_bf16_path), metadata={"format": "pt"})
            _fsync_file(engram_bf16_path)

        # 4. Optional fp32 CPU master Engram tables for exact training resume.
        if save_engram_master:
            engram_master_path = tmp_dir / "engram_master_fp32.pt"
            torch.save(_collect_engram_master_fp32(model), engram_master_path)
            _fsync_file(engram_master_path)

        # 5. GPU optimizer state.
        if optimizer_gpu is not None:
            opt_gpu_path = tmp_dir / "optimizer_gpu.pt"
            torch.save(optimizer_gpu.state_dict(), opt_gpu_path)
            _fsync_file(opt_gpu_path)

        # 6. Host CPU RowWiseCPUAdagrad optimizer state.
        if optimizer_engram is not None:
            opt_engram_path = tmp_dir / "optimizer_engram_adagrad.pt"
            torch.save(optimizer_engram.state_dict(), opt_engram_path)
            _fsync_file(opt_engram_path)

        # 7. Trainer state JSON (step, cursor, RNG states, metadata).
        state_payload = dict(trainer_state)
        state_payload.setdefault("step", step_int)
        encoded = _encode_state(state_payload)
        state_path = tmp_dir / "trainer_state.json"
        with open(state_path, "w", encoding="utf-8") as fh:
            json.dump(encoded, fh, indent=2)
            fh.flush()
            os.fsync(fh.fileno())

        _fsync_dir(tmp_dir)
        _atomic_replace_dir(tmp_dir, final_dir)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    if keep_last_int > 0:
        checkpoints = _list_completed_checkpoints(root)
        if len(checkpoints) > keep_last_int:
            for _, old_dir in checkpoints[:-keep_last_int]:
                shutil.rmtree(old_dir)
            _fsync_dir(root)

    return final_dir


def load_checkpoint(
    ckpt_dir: str | Path,
    model: OmniForCausalLM,
    optimizer_gpu: Any = None,
    optimizer_engram: RowWiseCPUAdagrad | None = None,
    prefer_fp32_master: bool = True,
) -> dict[str, Any]:
    """Restore model weights, Engram tables, optimizer states, and trainer state."""
    ckpt_path = Path(ckpt_dir)
    if not ckpt_path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_path}")

    # 1. Model weights.
    model_path = ckpt_path / "model.safetensors"
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing model weights file: {model_path}")
    state_dict = load_file(str(model_path), device="cpu")
    incompatible = model.load_state_dict(state_dict, strict=False)
    tied_keys = getattr(model, "_tied_weights_keys", None)
    allowed_missing = set(tied_keys.keys()) if isinstance(tied_keys, dict) else set()
    unexpected_missing = [k for k in incompatible.missing_keys if k not in allowed_missing]
    if unexpected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"Incompatible model checkpoint at {ckpt_path}: "
            f"missing={unexpected_missing}, unexpected={incompatible.unexpected_keys}"
        )
    model.tie_weights()

    # 2. Engram host tables (prefer exact fp32 master copy when available).
    engram_mods = model.engram_modules()
    if engram_mods:
        master_path = ckpt_path / "engram_master_fp32.pt"
        bf16_path = ckpt_path / "engram_tables.safetensors"
        if prefer_fp32_master and master_path.is_file():
            master_tensors = torch.load(master_path, map_location="cpu", weights_only=True)
            _load_engram_master_inplace(model, master_tensors)
        elif bf16_path.is_file():
            bf16_tensors = load_file(str(bf16_path), device="cpu")
            model.load_engram_tables(bf16_tensors)
        else:
            raise FileNotFoundError(
                f"Missing Engram table files in {ckpt_path}: expected "
                f"{master_path.name} or {bf16_path.name}"
            )

    # 3. GPU optimizer state.
    if optimizer_gpu is not None:
        opt_gpu_path = ckpt_path / "optimizer_gpu.pt"
        if not opt_gpu_path.is_file():
            raise FileNotFoundError(f"Missing GPU optimizer state: {opt_gpu_path}")
        gpu_state = torch.load(opt_gpu_path, map_location="cpu", weights_only=True)
        optimizer_gpu.load_state_dict(gpu_state)

    # 4. CPU Engram Adagrad state.
    if optimizer_engram is not None:
        opt_engram_path = ckpt_path / "optimizer_engram_adagrad.pt"
        if not opt_engram_path.is_file():
            raise FileNotFoundError(f"Missing Engram optimizer state: {opt_engram_path}")
        engram_state = torch.load(opt_engram_path, map_location="cpu", weights_only=True)
        optimizer_engram.load_state_dict(engram_state)

    # 5. Trainer state JSON.
    state_path = ckpt_path / "trainer_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"Missing trainer state file: {state_path}")
    with open(state_path, "r", encoding="utf-8") as fh:
        raw_state = json.load(fh)
    return _decode_state(raw_state)


def sync_checkpoint(
    ckpt_dir: Path,
    drive_dir: Path | None = None,
    hf_repo_id: str | None = None,
    token: str | None = None,
) -> None:
    """Atomically mirror a checkpoint to ``drive_dir`` and/or push release weights to HF Hub."""
    ckpt_path = Path(ckpt_dir)
    if not ckpt_path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_path}")

    if drive_dir is not None:
        drive_root = Path(drive_dir)
        drive_root.mkdir(parents=True, exist_ok=True)
        target_dir = drive_root / ckpt_path.name
        tmp_target = drive_root / f".tmp_{ckpt_path.name}"
        if tmp_target.exists():
            shutil.rmtree(tmp_target)
        try:
            shutil.copytree(ckpt_path, tmp_target)
            for copied in tmp_target.rglob("*"):
                if copied.is_file():
                    _fsync_file(copied)
            _fsync_dir(tmp_target)
            _atomic_replace_dir(tmp_target, target_dir)
        except Exception:
            if tmp_target.exists():
                shutil.rmtree(tmp_target, ignore_errors=True)
            raise

    if hf_repo_id is not None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.upload_folder(
            repo_id=hf_repo_id,
            folder_path=str(ckpt_path),
            repo_type="model",
            ignore_patterns=list(HF_RELEASE_IGNORE_PATTERNS),
        )
