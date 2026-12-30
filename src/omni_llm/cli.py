"""Unified CLI for Omni-7B preflight, upcycling, training, evaluation, and export."""

from __future__ import annotations

import argparse
import heapq
import json
import os
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

_ENGRAM_TABLE_KEY_RE = re.compile(r"^layer_\d+\.table_\d+$")
_TOKENIZER_MARKER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "tokenizer.model",
)


def _load_yaml_config(path: str | Path) -> dict[str, Any]:
    import yaml

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    return raw


def _apply_profile(config: dict[str, Any], profile: str | None) -> dict[str, Any]:
    """Merge a named hardware profile into ``config['training']``."""
    merged = dict(config)
    training = dict(config.get("training") or {})
    if profile:
        profiles = config.get("profiles") or {}
        if profile not in profiles:
            available = ", ".join(sorted(profiles.keys())) or "none"
            raise ValueError(f"Unknown profile {profile!r}; available: {available}")
        training.update(profiles[profile])
    merged["training"] = training
    return merged


def _resolve_device(device_arg: str) -> Any:
    import torch

    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_arg)


def _resolve_dtype(dtype_name: str, device: Any) -> Any:
    import torch

    low = str(dtype_name).lower()
    if device.type == "cpu":
        return torch.float32
    if low in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if low in {"fp16", "float16"}:
        return torch.float16
    return torch.float32


def _sync_drive_latest_if_needed(output_dir: Path, drive_dir: Path | None) -> Path | None:
    """Copy the latest checkpoint from ``drive_dir`` into ``output_dir`` when newer/missing."""
    if drive_dir is None or not drive_dir.is_dir():
        return None
    from omni_llm.training.checkpoint import find_latest_checkpoint

    drive_ckpt = find_latest_checkpoint(drive_dir)
    if drive_ckpt is None:
        return None
    local_ckpt = find_latest_checkpoint(output_dir)
    if local_ckpt is not None:
        local_step = int(local_ckpt.name.rsplit("_", 1)[-1])
        drive_step = int(drive_ckpt.name.rsplit("_", 1)[-1])
        if local_step >= drive_step:
            return local_ckpt

    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / drive_ckpt.name
    if not target.exists():
        tmp = output_dir / f".tmp_{drive_ckpt.name}"
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(drive_ckpt, tmp)
        os.replace(tmp, target)
    return target


def _load_model_dir(model_dir: str | Path, device: Any, dtype: Any) -> Any:
    import torch
    from safetensors.torch import load_file

    from omni_llm.model.configuration_omni import OmniConfig
    from omni_llm.model.modeling_omni import OmniForCausalLM
    from omni_llm.training.checkpoint import _load_engram_master_inplace

    path = Path(model_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Model directory not found: {path}")

    cfg = OmniConfig.from_pretrained(str(path))
    model = OmniForCausalLM(cfg)

    weights_path = path / "model.safetensors"
    index_path = path / "model.safetensors.index.json"
    if weights_path.is_file():
        state = load_file(str(weights_path), device="cpu")
    elif index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid or empty weight_map in {index_path}")
        state = {}
        for shard_name in sorted(set(weight_map.values())):
            shard_path = path / shard_name
            if not shard_path.is_file():
                raise FileNotFoundError(f"Missing weight shard referenced by index: {shard_path}")
            state.update(load_file(str(shard_path), device="cpu"))
    else:
        raise FileNotFoundError(
            f"Missing model weights in {path}: expected model.safetensors or model.safetensors.index.json"
        )

    incompatible = model.load_state_dict(state, strict=False)
    tied_keys = getattr(model, "_tied_weights_keys", None)
    allowed_missing = set(tied_keys.keys()) if isinstance(tied_keys, dict) else set()
    unexpected_missing = [k for k in incompatible.missing_keys if k not in allowed_missing]
    unexpected_extra = [k for k in incompatible.unexpected_keys if not _ENGRAM_TABLE_KEY_RE.match(k)]
    if unexpected_missing or unexpected_extra:
        raise RuntimeError(
            f"Incompatible model weights at {path}: "
            f"missing={unexpected_missing}, unexpected={unexpected_extra}"
        )
    model.tie_weights()

    if model.engram_modules():
        master_path = path / "engram_master_fp32.pt"
        engram_path = path / "engram_tables.safetensors"
        if master_path.is_file():
            master_tensors = torch.load(master_path, map_location="cpu", weights_only=True)
            _load_engram_master_inplace(model, master_tensors)
        elif engram_path.is_file():
            model.load_engram_tables(load_file(str(engram_path), device="cpu"))
        else:
            raise FileNotFoundError(
                f"Missing Engram table files in {path}: expected "
                f"{master_path.name} or {engram_path.name}"
            )

    return model.to(device=device, dtype=dtype)


def _extract_prompt_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return leading messages strictly before the first assistant turn."""
    prompt_msgs: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "assistant":
            break
        prompt_msgs.append(msg)
    return prompt_msgs


def _has_tokenizer_files(directory: Path) -> bool:
    return directory.is_dir() and any((directory / name).is_file() for name in _TOKENIZER_MARKER_FILES)


def _load_tokenizer(tokenizer_ref: str) -> Any:
    from transformers import AutoTokenizer

    from omni_llm.data.templates import NON_THINKING_CHAT_TEMPLATE

    tok = AutoTokenizer.from_pretrained(tokenizer_ref, trust_remote_code=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    if not getattr(tok, "chat_template", None):
        tok.chat_template = NON_THINKING_CHAT_TEMPLATE
    return tok


class _BatchedStream:
    """Groups 1D loader samples into micro-batches while preserving stream checkpoint state."""

    def __init__(self, loader: Any, micro_batch_size: int) -> None:
        self.loader = loader
        self.micro_batch_size = max(1, int(micro_batch_size))

    def state_dict(self) -> dict[str, Any]:
        if hasattr(self.loader, "state_dict"):
            return dict(self.loader.state_dict())
        return {}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if hasattr(self.loader, "load_state_dict"):
            self.loader.load_state_dict(state)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        import torch

        buf_ids: list[Any] = []
        buf_labels: list[Any] = []
        buf_masks: list[Any] = []
        for sample in self.loader:
            buf_ids.append(sample["input_ids"])
            if "labels" in sample:
                buf_labels.append(sample["labels"])
            if "attention_mask" in sample:
                buf_masks.append(sample["attention_mask"])
            if len(buf_ids) >= self.micro_batch_size:
                batch: dict[str, Any] = {"input_ids": torch.stack(buf_ids, dim=0)}
                if len(buf_labels) == len(buf_ids):
                    batch["labels"] = torch.stack(buf_labels, dim=0)
                if len(buf_masks) == len(buf_ids):
                    batch["attention_mask"] = torch.stack(buf_masks, dim=0)
                buf_ids.clear()
                buf_labels.clear()
                buf_masks.clear()
                yield batch


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Subcommand handlers (all heavy imports stay lazy inside each handler)
# ---------------------------------------------------------------------------


def _cmd_preflight(args: argparse.Namespace) -> int:
    from omni_llm.data.preflight import format_preflight_report, validate_stage

    try:
        results = validate_stage(
            stage=args.stage,
            samples=args.samples,
            timeout=args.timeout,
            max_retries=args.max_retries,
            exclude_sources=args.exclude_source,
        )
    except ValueError as exc:
        print(f"Preflight error: {exc}", file=sys.stderr)
        return 1

    print(format_preflight_report(results))
    if not results or not all(r.ok for r in results):
        return 1
    return 0


def _cmd_upcycle(args: argparse.Namespace) -> int:
    from omni_llm.model.configuration_omni import OmniConfig
    from omni_llm.model.upcycle import upcycle_from_hf

    cfg = OmniConfig.from_yaml(args.config)
    out_path = upcycle_from_hf(
        seed_model_id=args.seed_model,
        target_config=cfg,
        output_dir=args.output_dir,
        noise_std=args.noise_std,
        seed=args.seed,
    )
    print(f"Upcycled model saved to {out_path}")
    return 0


def _cmd_train_pretrain(args: argparse.Namespace) -> int:
    from omni_llm.data.streaming import MixedStreamingLoader, get_stage_specs
    from omni_llm.model.configuration_omni import OmniConfig
    from omni_llm.model.engram import install_canonical_vocab_map
    from omni_llm.model.modeling_omni import OmniForCausalLM
    from omni_llm.training.checkpoint import find_latest_checkpoint
    from omni_llm.training.pretrain import run_pretrain

    raw_cfg = _apply_profile(_load_yaml_config(args.config), args.profile)
    t_cfg = raw_cfg["training"]
    if args.drive_dir:
        t_cfg["drive_dir"] = args.drive_dir
    if args.save_every is not None:
        t_cfg["save_every"] = args.save_every
    if args.enforce_cu_cap:
        t_cfg["enforce_cu_cap"] = True
    if args.cu_cap is not None:
        t_cfg["cu_cap"] = args.cu_cap
    if args.cu_per_hour is not None:
        t_cfg["compute_units_per_hour"] = args.cu_per_hour

    out_dir = Path(args.output_dir)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None
    _sync_drive_latest_if_needed(out_dir, drive_dir)
    latest_ckpt = find_latest_checkpoint(out_dir)

    device = _resolve_device(args.device)
    dtype = _resolve_dtype(str(t_cfg.get("dtype", "bfloat16")), device)
    is_scratch = False
    if args.init_model_dir:
        model = _load_model_dir(args.init_model_dir, device=device, dtype=dtype)
    elif latest_ckpt is not None:
        model = _load_model_dir(latest_ckpt, device=device, dtype=dtype)
    elif args.init_mode == "scratch":
        model = OmniForCausalLM(OmniConfig.from_yaml(args.config)).to(device=device, dtype=dtype)
        is_scratch = True
    else:
        raise ValueError(
            "Provide --init-model-dir (or --init-mode scratch) when no checkpoint exists to resume."
        )

    tok_ref = args.tokenizer or args.init_model_dir or (str(latest_ckpt) if latest_ckpt else None)
    if not tok_ref:
        raise ValueError("--tokenizer is required when --init-model-dir is not provided")
    tokenizer = _load_tokenizer(tok_ref)
    if is_scratch:
        install_canonical_vocab_map(model, tokenizer)

    seq_len_initial = int(args.seq_len or t_cfg.get("seq_len") or t_cfg.get("seq_len_initial", 2048))
    seq_len_final_raw = t_cfg.get("seq_len_final")
    ext_frac_raw = t_cfg.get("seq_len_extension_start_frac")
    micro_bs = int(t_cfg.get("micro_batch_size", 1))
    specs = get_stage_specs("pretrain")

    do_two_phase = (
        args.seq_len is None
        and not args.smoke_benchmark
        and seq_len_final_raw is not None
        and int(seq_len_final_raw) > seq_len_initial
        and ext_frac_raw is not None
        and 0.0 < float(ext_frac_raw) < 1.0
    )
    phase1_steps = int(round(args.max_steps * float(ext_frac_raw))) if do_two_phase else args.max_steps

    if do_two_phase and 0 < phase1_steps < args.max_steps:
        resumed_step = 0
        if latest_ckpt is not None and (latest_ckpt / "trainer_state.json").is_file():
            resumed_step = int(
                json.loads((latest_ckpt / "trainer_state.json").read_text(encoding="utf-8")).get("step", 0)
            )
        wall_start = time.monotonic()
        phase1_result: dict[str, Any] | None = None
        if resumed_step < phase1_steps:
            loader_p1 = MixedStreamingLoader(
                specs=specs, tokenizer=tokenizer, seq_len=seq_len_initial, cycle=True
            )
            phase1_result = run_pretrain(
                model=model,
                train_iter=_BatchedStream(loader_p1, micro_bs),
                config=raw_cfg,
                output_dir=out_dir,
                max_steps=phase1_steps,
                max_wall_minutes=args.max_wall_minutes,
                smoke_benchmark=False,
            )
            if phase1_result.get("stopped_reason") != "completed":
                _write_json(out_dir / "train_summary.json", phase1_result)
                print(json.dumps(phase1_result, indent=2, default=str))
                return 0

        remaining_wall: float | None = None
        if args.max_wall_minutes is not None:
            elapsed_min = (time.monotonic() - wall_start) / 60.0
            remaining_wall = max(0.0, float(args.max_wall_minutes) - elapsed_min)

        seq_len_final = int(seq_len_final_raw)
        scale_ratio = max(1, seq_len_final // max(1, seq_len_initial))
        phase2_micro = max(1, micro_bs // scale_ratio)
        phase2_cfg = {**raw_cfg, "training": dict(t_cfg)}
        phase2_cfg["training"]["seq_len"] = seq_len_final
        phase2_cfg["training"]["micro_batch_size"] = phase2_micro
        base_accum = max(1, int(t_cfg.get("grad_accum_steps", 1)))
        if micro_bs > phase2_micro:
            phase2_cfg["training"]["grad_accum_steps"] = base_accum * max(1, micro_bs // phase2_micro)

        loader_p2 = MixedStreamingLoader(
            specs=specs, tokenizer=tokenizer, seq_len=seq_len_final, cycle=True
        )
        result = run_pretrain(
            model=model,
            train_iter=_BatchedStream(loader_p2, phase2_micro),
            config=phase2_cfg,
            output_dir=out_dir,
            max_steps=args.max_steps,
            max_wall_minutes=remaining_wall,
            smoke_benchmark=False,
        )
        result["seq_len_extension"] = {
            "seq_len_initial": seq_len_initial,
            "seq_len_final": seq_len_final,
            "phase1_steps": phase1_steps,
        }
        if phase1_result is not None:
            result["phase1_steps_run"] = phase1_result.get("steps_run", 0)
    else:
        loader = MixedStreamingLoader(
            specs=specs, tokenizer=tokenizer, seq_len=seq_len_initial, cycle=True
        )
        result = run_pretrain(
            model=model,
            train_iter=_BatchedStream(loader, micro_bs),
            config=raw_cfg,
            output_dir=out_dir,
            max_steps=args.max_steps,
            max_wall_minutes=args.max_wall_minutes,
            smoke_benchmark=args.smoke_benchmark,
        )

    _write_json(out_dir / "train_summary.json", result)
    print(json.dumps(result, indent=2, default=str))
    return 0


def _cmd_train_sft(args: argparse.Namespace) -> int:
    from omni_llm.data.streaming import MixedStreamingLoader, get_stage_specs
    from omni_llm.training.sft import run_sft

    raw_cfg = _apply_profile(_load_yaml_config(args.config), args.profile)
    t_cfg = raw_cfg["training"]
    if args.drive_dir:
        t_cfg["drive_dir"] = args.drive_dir
    if args.save_every is not None:
        t_cfg["save_every"] = args.save_every
    if args.num_loops is not None:
        t_cfg["num_loops"] = args.num_loops

    out_dir = Path(args.output_dir)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None
    _sync_drive_latest_if_needed(out_dir, drive_dir)

    device = _resolve_device(args.device)
    dtype = _resolve_dtype(str(t_cfg.get("dtype", "bfloat16")), device)
    model = _load_model_dir(args.model_dir, device=device, dtype=dtype)
    tokenizer = _load_tokenizer(args.tokenizer or args.model_dir)

    seq_len = int(args.seq_len or t_cfg.get("seq_len", 4096))
    micro_bs = int(t_cfg.get("micro_batch_size", 1))
    specs = get_stage_specs("sft")
    loader = MixedStreamingLoader(
        specs=specs,
        tokenizer=tokenizer,
        seq_len=seq_len,
        mcp_augment_prob=args.mcp_augment_prob,
        cycle=True,
    )

    result = run_sft(
        model=model,
        train_iter=_BatchedStream(loader, micro_bs),
        config=raw_cfg,
        output_dir=out_dir,
        max_steps=args.max_steps,
        max_wall_minutes=args.max_wall_minutes,
    )
    _write_json(out_dir / "train_summary.json", result)
    print(json.dumps(result, indent=2, default=str))
    return 0


def _interleave_weighted_streams(
    specs: Sequence[Any],
    *,
    loader_fn: Any = None,
    seed: int = 0,
) -> Iterator[tuple[Any, dict[str, Any]]]:
    """Deterministically interleave stage specs proportionally to ``spec.weight``."""
    import random

    if loader_fn is None:
        from omni_llm.data.streaming import load_hf_stream

        loader_fn = load_hf_stream

    active: list[tuple[Any, Iterator[dict[str, Any]]]] = [
        (spec, iter(loader_fn(spec))) for spec in specs if float(spec.weight) > 0.0
    ]
    rng = random.Random(seed)
    while active:
        weights = [float(spec.weight) for spec, _ in active]
        idx = rng.choices(range(len(active)), weights=weights, k=1)[0]
        spec, it = active[idx]
        try:
            row = next(it)
        except StopIteration:
            del active[idx]
            continue
        yield spec, row


def _dpo_pair_margin(row: dict[str, Any]) -> float | None:
    sc = row.get("score_chosen")
    sr = row.get("score_rejected")
    if (
        isinstance(sc, (int, float))
        and not isinstance(sc, bool)
        and isinstance(sr, (int, float))
        and not isinstance(sr, bool)
    ):
        return float(sc) - float(sr)
    return None


def _tokenize_dpo_row(
    row: dict[str, Any],
    tokenizer: Any,
    max_len: int,
) -> dict[str, Any] | None:
    from omni_llm.data.templates import tokenize_assistant_only

    chosen = row.get("chosen")
    rejected = row.get("rejected")
    if not isinstance(chosen, list) or not isinstance(rejected, list):
        return None
    c_tok = tokenize_assistant_only(chosen, tokenizer, max_length=max_len)
    r_tok = tokenize_assistant_only(rejected, tokenizer, max_length=max_len)
    if len(c_tok["input_ids"]) < 2 or len(r_tok["input_ids"]) < 2:
        return None
    return {
        "chosen_input_ids": c_tok["input_ids"],
        "chosen_labels": c_tok["labels"],
        "rejected_input_ids": r_tok["input_ids"],
        "rejected_labels": r_tok["labels"],
    }


def _iter_dpo_pairs(
    tokenizer: Any,
    max_len: int,
    *,
    specs: Sequence[Any] | None = None,
    loader_fn: Any = None,
    seed: int = 0,
    margin_filter_min: float | None = None,
    margin_filter_top_k: int | None = None,
    margin_buffer_size: int | None = None,
) -> Iterator[dict[str, Any]]:
    from omni_llm.data.streaming import get_stage_specs

    stage_specs = specs if specs is not None else get_stage_specs("dpo")
    min_margin = float(margin_filter_min) if margin_filter_min is not None else None
    top_k = int(margin_filter_top_k) if margin_filter_top_k is not None else None

    if top_k is not None and top_k > 0:
        scan_limit = int(margin_buffer_size) if margin_buffer_size is not None else max(top_k * 3, 65_536)
        heap: list[tuple[float, int, dict[str, Any]]] = []
        seen = 0
        for _spec, row in _interleave_weighted_streams(stage_specs, loader_fn=loader_fn, seed=seed):
            if seen >= scan_limit:
                break
            chosen = row.get("chosen")
            rejected = row.get("rejected")
            if not isinstance(chosen, list) or not isinstance(rejected, list):
                continue
            margin = _dpo_pair_margin(row)
            if min_margin is not None and margin is not None and margin < min_margin:
                continue
            seen += 1
            score = margin if margin is not None else float("-inf")
            item = (score, -seen, row)
            if len(heap) < top_k:
                heapq.heappush(heap, item)
            elif score > heap[0][0]:
                heapq.heapreplace(heap, item)

        selected = sorted(heap, key=lambda entry: (-entry[0], -entry[1]))
        for _score, _neg_idx, row in selected:
            pair = _tokenize_dpo_row(row, tokenizer, max_len)
            if pair is not None:
                yield pair
        return

    for _spec, row in _interleave_weighted_streams(stage_specs, loader_fn=loader_fn, seed=seed):
        margin = _dpo_pair_margin(row)
        if min_margin is not None and margin is not None and margin < min_margin:
            continue
        pair = _tokenize_dpo_row(row, tokenizer, max_len)
        if pair is not None:
            yield pair


def _cmd_train_dpo(args: argparse.Namespace) -> int:
    from omni_llm.training.dpo import run_dpo

    raw_cfg = _apply_profile(_load_yaml_config(args.config), args.profile)
    t_cfg = raw_cfg["training"]
    d_cfg = raw_cfg.get("data") or {}
    out_dir = Path(args.output_dir)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None
    _sync_drive_latest_if_needed(out_dir, drive_dir)

    device = _resolve_device(args.device)
    dtype_name = str(t_cfg.get("dtype", "bfloat16"))
    dtype = _resolve_dtype(dtype_name, device)
    model = _load_model_dir(args.model_dir, device=device, dtype=dtype)

    ref_model_dir = getattr(args, "ref_model_dir", None)
    ref_model = _load_model_dir(ref_model_dir, device=device, dtype=dtype) if ref_model_dir else None

    tokenizer = _load_tokenizer(args.tokenizer or args.model_dir)
    seq_len = int(t_cfg.get("seq_len", 2048))
    beta = float(args.beta if args.beta is not None else t_cfg.get("beta", 0.1))
    lr = float(args.lr if args.lr is not None else t_cfg.get("learning_rate", 5e-6))
    num_loops = int(args.num_loops if args.num_loops is not None else t_cfg.get("num_loops", 3))
    save_every_raw = (
        args.save_every
        if args.save_every is not None
        else t_cfg.get("save_every", t_cfg.get("checkpoint_every"))
    )
    save_every = int(save_every_raw) if save_every_raw is not None else None
    opt_name = str(t_cfg.get("optimizer_gpu", "")).lower()
    use_8bit = bool(t_cfg.get("use_8bit", opt_name == "adamw_8bit"))
    grad_accum_steps = max(1, int(t_cfg.get("grad_accum_steps", 1)))
    gradient_checkpointing = bool(t_cfg.get("gradient_checkpointing", False))

    result = run_dpo(
        model=model,
        pairs_iter=_iter_dpo_pairs(
            tokenizer,
            max_len=seq_len,
            margin_filter_min=d_cfg.get("margin_filter_min"),
            margin_filter_top_k=d_cfg.get("margin_filter_top_k"),
        ),
        output_dir=out_dir,
        max_steps=args.max_steps,
        beta=beta,
        lr=lr,
        ref_model=ref_model,
        num_loops=num_loops,
        engram_lr=float(t_cfg.get("engram_lr", 2e-4)),
        weight_decay=float(t_cfg.get("weight_decay", 0.05)),
        max_grad_norm=float(t_cfg.get("max_grad_norm", 1.0)),
        grad_accum_steps=grad_accum_steps,
        use_8bit=use_8bit,
        gradient_checkpointing=gradient_checkpointing,
        dtype=dtype_name,
        save_every=save_every,
        keep_last=int(t_cfg.get("keep_last_checkpoints", 2)),
        max_wall_minutes=args.max_wall_minutes,
        drive_dir=drive_dir,
    )
    _write_json(out_dir / "train_summary.json", result)
    print(json.dumps(result, indent=2, default=str))
    return 0


def _iter_grpo_prompts(
    tokenizer: Any,
    max_prompt_len: int,
    *,
    specs: Sequence[Any] | None = None,
    loader_fn: Any = None,
    seed: int = 0,
    mcp_augment_prob: float = 0.25,
) -> Iterator[dict[str, Any]]:
    import random

    from omni_llm.data.mcp_augment import augment_to_mcp_or_skill, normalize_tool_record
    from omni_llm.data.streaming import get_stage_specs
    from omni_llm.data.templates import format_chat_example, is_tool_holdout
    from omni_llm.training.verifiers import extract_math_answer

    stage_specs = specs if specs is not None else get_stage_specs("grpo")
    rng = random.Random(seed)
    for spec, row in _interleave_weighted_streams(stage_specs, loader_fn=loader_fn, seed=seed):
        if spec.is_tool:
            norm = normalize_tool_record(spec.name, row)
            if norm is None or not norm.get("messages"):
                continue
            holdout_count = int(getattr(spec, "holdout_count", 0) or 0)
            if holdout_count > 0:
                if is_tool_holdout(
                    norm["id"],
                    holdout_count=holdout_count,
                    dataset_size_hint=getattr(spec, "dataset_size_hint", None),
                ):
                    continue
            if mcp_augment_prob > 0.0 and rng.random() < mcp_augment_prob:
                norm = augment_to_mcp_or_skill(norm, rng, mode="auto")
            prompt_msgs = _extract_prompt_messages(norm["messages"])
            if not prompt_msgs:
                continue
            text = format_chat_example(
                prompt_msgs, tools=norm.get("tools"), add_generation_prompt=True
            )
            ids = tokenizer.encode(text, add_special_tokens=False)[:max_prompt_len]
            if not ids:
                continue
            yield {
                "input_ids": ids,
                "task": "tool",
                "tools": norm.get("tools") or [],
                "expected_calls": norm.get("expected_calls") or [],
                "should_abstain": bool(norm.get("should_abstain", False)),
            }
        else:
            question = row.get("question") or row.get("problem")
            if not question:
                continue
            raw_answer = row.get("answer")
            raw_solution = row.get("solution")
            if raw_answer is not None and str(raw_answer).strip():
                answer_str = str(raw_answer)
                gold = extract_math_answer(answer_str) or answer_str.strip()
            elif raw_solution is not None and str(raw_solution).strip():
                # NuminaMath-CoT rows use `solution`; skip rows without an extractable final answer.
                gold = extract_math_answer(str(raw_solution))
                if gold is None:
                    continue
            else:
                continue
            text = format_chat_example(
                [{"role": "user", "content": str(question)}],
                add_generation_prompt=True,
            )
            ids = tokenizer.encode(text, add_special_tokens=False)[:max_prompt_len]
            if not ids:
                continue
            yield {
                "input_ids": ids,
                "task": "math",
                "gold_answer": str(gold),
            }


def _cmd_train_grpo(args: argparse.Namespace) -> int:
    from omni_llm.training.grpo import run_grpo

    raw_cfg = _apply_profile(_load_yaml_config(args.config), args.profile)
    t_cfg = raw_cfg["training"]
    out_dir = Path(args.output_dir)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None
    _sync_drive_latest_if_needed(out_dir, drive_dir)

    device = _resolve_device(args.device)
    dtype_name = str(t_cfg.get("dtype", "bfloat16"))
    dtype = _resolve_dtype(dtype_name, device)
    model = _load_model_dir(args.model_dir, device=device, dtype=dtype)

    ref_model_dir = getattr(args, "ref_model_dir", None)
    ref_model = _load_model_dir(ref_model_dir, device=device, dtype=dtype) if ref_model_dir else None

    tokenizer = _load_tokenizer(args.tokenizer or args.model_dir)
    max_prompt_len = int(t_cfg.get("max_prompt_len", 1024))
    group_size = int(args.group_size if args.group_size is not None else t_cfg.get("group_size", 8))
    kl_coef = float(args.kl_coef if args.kl_coef is not None else t_cfg.get("kl_coef", 0.01))
    num_loops = int(args.num_loops if args.num_loops is not None else t_cfg.get("num_loops", 3))
    max_new_tokens = int(
        args.max_new_tokens if args.max_new_tokens is not None else t_cfg.get("max_new_tokens", 1024)
    )
    lr = float(args.lr if args.lr is not None else t_cfg.get("learning_rate", 1e-6))
    save_every_raw = (
        args.save_every
        if args.save_every is not None
        else t_cfg.get("save_every", t_cfg.get("checkpoint_every"))
    )
    save_every = int(save_every_raw) if save_every_raw is not None else None
    opt_name = str(t_cfg.get("optimizer_gpu", "")).lower()
    use_8bit = bool(t_cfg.get("use_8bit", opt_name == "adamw_8bit"))
    grad_accum_steps = max(1, int(t_cfg.get("grad_accum_steps", 1)))
    gradient_checkpointing = bool(t_cfg.get("gradient_checkpointing", False))

    result = run_grpo(
        model=model,
        prompts_iter=_iter_grpo_prompts(tokenizer, max_prompt_len=max_prompt_len),
        output_dir=out_dir,
        max_steps=args.max_steps,
        group_size=group_size,
        kl_coef=kl_coef,
        num_loops=num_loops,
        max_new_tokens=max_new_tokens,
        ref_model=ref_model,
        lr=lr,
        engram_lr=float(t_cfg.get("engram_lr", 1e-4)),
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
        clip_eps=float(t_cfg.get("clip_eps", 0.2)),
        temperature=float(t_cfg.get("temperature", 0.8)),
        top_p=float(t_cfg.get("top_p", 0.95)),
        max_grad_norm=float(t_cfg.get("max_grad_norm", 1.0)),
        grad_accum_steps=grad_accum_steps,
        use_8bit=use_8bit,
        gradient_checkpointing=gradient_checkpointing,
        dtype=dtype_name,
        save_every=save_every,
        keep_last=int(t_cfg.get("keep_last_checkpoints", 2)),
        tokenizer=tokenizer,
        max_wall_minutes=args.max_wall_minutes,
        drive_dir=drive_dir,
    )
    _write_json(out_dir / "train_summary.json", result)
    print(json.dumps(result, indent=2, default=str))
    return 0


def _collect_tool_holdout_examples(
    max_examples: int = 200,
    *,
    specs: Sequence[Any] | None = None,
    loader_fn: Any = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    from omni_llm.data.mcp_augment import normalize_tool_record
    from omni_llm.data.streaming import get_stage_specs
    from omni_llm.data.templates import is_tool_holdout

    tool_specs = (
        list(specs)
        if specs is not None
        else [s for s in get_stage_specs("sft") if s.is_tool and s.holdout_count > 0]
    )
    examples: list[dict[str, Any]] = []
    for spec, row in _interleave_weighted_streams(tool_specs, loader_fn=loader_fn, seed=seed):
        norm = normalize_tool_record(spec.name, row)
        if norm is None or not norm.get("messages"):
            continue
        if not is_tool_holdout(
            norm["id"],
            holdout_count=spec.holdout_count,
            dataset_size_hint=spec.dataset_size_hint,
        ):
            continue
        examples.append(norm)
        if max_examples > 0 and len(examples) >= max_examples:
            break
    return examples


def _cmd_eval(args: argparse.Namespace) -> int:
    if args.stage == "base" and (args.seed_ppl is None or args.step0_ppl is None):
        print(
            "Eval error: --seed-ppl and --step0-ppl are required for --stage base",
            file=sys.stderr,
        )
        return 1

    import torch

    from omni_llm.data.streaming import MixedStreamingLoader, get_stage_specs
    from omni_llm.data.templates import format_chat_example
    from omni_llm.eval.gates import check_base_gate, check_instruct_gate
    from omni_llm.eval.loop_ablation import run_loop_ablation
    from omni_llm.eval.tool_eval import evaluate_tool_compliance

    loop_counts = tuple(int(part.strip()) for part in args.loops.split(",") if part.strip())
    device = _resolve_device(args.device)
    dtype = _resolve_dtype("bfloat16", device)
    model = _load_model_dir(args.model_dir, device=device, dtype=dtype)
    tokenizer = _load_tokenizer(args.tokenizer or args.model_dir)

    # Restrict Base PPL eval strictly to sources with an explicit holdout or eval split.
    specs = [s for s in get_stage_specs("pretrain") if s.holdout_docs > 0 or s.eval_split]
    eval_loader = MixedStreamingLoader(
        specs=specs, tokenizer=tokenizer, seq_len=args.seq_len, split_mode="eval"
    )
    eval_batches = []
    for sample in eval_loader:
        eval_batches.append(sample["input_ids"].unsqueeze(0))
        if len(eval_batches) >= args.num_batches:
            break
    if not eval_batches:
        print("Eval error: no evaluation batches yielded", file=sys.stderr)
        return 1

    ablation = run_loop_ablation(model, eval_batches, loop_counts=loop_counts)
    metrics: dict[str, Any] = {f"ppl_{k}x": row["ppl"] for k, row in ablation.items()}
    report: dict[str, Any] = {
        "stage": args.stage,
        "loop_ablation": {str(k): v for k, v in ablation.items()},
        "metrics": metrics,
        "gate_passed": False,
        "gate_failures": [],
    }

    if args.stage == "base":
        gate = check_base_gate(
            metrics={k: float(v) for k, v in metrics.items() if k.startswith("ppl_")},
            seed_ppl=args.seed_ppl,
            step0_ppl=args.step0_ppl,
        )
        report["gate_passed"] = gate.passed
        report["gate_failures"] = gate.failures
    else:
        if args.tool_eval_json:
            tool_examples = json.loads(Path(args.tool_eval_json).read_text(encoding="utf-8"))
            if args.max_tool_examples > 0:
                tool_examples = tool_examples[: args.max_tool_examples]
        else:
            tool_examples = _collect_tool_holdout_examples(max_examples=args.max_tool_examples)

        eval_loops = max(loop_counts)

        def _gen(example: dict[str, Any]) -> str:
            prompt_msgs = _extract_prompt_messages(example.get("messages") or [])
            prompt_text = format_chat_example(
                prompt_msgs,
                tools=example.get("tools"),
                add_generation_prompt=True,
            )
            ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            seq = model.generate_tokens(
                input_ids=inp,
                max_new_tokens=args.max_new_tokens,
                num_loops=eval_loops,
                temperature=0.0,
                eos_token_id=getattr(tokenizer, "eos_token_id", None),
            )
            gen_ids = seq[0, inp.shape[1] :].detach().cpu().tolist()
            return str(tokenizer.decode(gen_ids, skip_special_tokens=True))

        tool_metrics = evaluate_tool_compliance(tool_examples, _gen)
        metrics.update(tool_metrics)
        gate = check_instruct_gate(tool_metrics)
        report["gate_passed"] = gate.passed
        report["gate_failures"] = gate.failures

    if args.output:
        _write_json(Path(args.output), report)
    print(json.dumps(report, indent=2, default=str))
    return 0 if report["gate_passed"] else 1


def _cmd_pack(args: argparse.Namespace) -> int:
    from omni_llm.export.pack_hf import package_hf_repo
    from omni_llm.training.checkpoint import HF_RELEASE_IGNORE_PATTERNS

    metrics_payload: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    loop_ablation: dict[Any, Any] = {}
    if args.metrics_json:
        metrics_payload = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
        metrics = metrics_payload.get("metrics", metrics_payload)
        loop_ablation = metrics_payload.get("loop_ablation", {})

    allow_unverified = bool(getattr(args, "allow_unverified", False))
    if args.push and not allow_unverified:
        if not args.metrics_json or metrics_payload.get("gate_passed") is not True:
            print(
                "Pack error: --push blocked because --metrics-json does not have gate_passed=true "
                "(pass --allow-unverified to override).",
                file=sys.stderr,
            )
            return 1

    device = _resolve_device("cpu")
    dtype = _resolve_dtype("float32", device)
    model = _load_model_dir(args.model_dir, device=device, dtype=dtype)

    tmp_tok_dir: tempfile.TemporaryDirectory[str] | None = None
    resolved_tok_dir: Path | None = None
    try:
        if args.tokenizer_dir:
            cand = Path(args.tokenizer_dir)
            if cand.is_dir():
                resolved_tok_dir = cand
            else:
                tok = _load_tokenizer(str(args.tokenizer_dir))
                tmp_tok_dir = tempfile.TemporaryDirectory(prefix="omni_pack_tok_")
                tok.save_pretrained(tmp_tok_dir.name)
                resolved_tok_dir = Path(tmp_tok_dir.name)
        elif _has_tokenizer_files(Path(args.model_dir)):
            resolved_tok_dir = Path(args.model_dir)

        out_dir = package_hf_repo(
            model=model,
            output_dir=Path(args.output_dir),
            stage=args.stage,
            repo_id=args.repo_id,
            metrics=metrics,
            loop_ablation=loop_ablation,
            tokenizer_dir=resolved_tok_dir,
        )
    finally:
        if tmp_tok_dir is not None:
            tmp_tok_dir.cleanup()

    print(f"Packaged HF release at {out_dir}")

    if args.push:
        token = os.environ.get("HF_TOKEN")
        if not token:
            print("HF_TOKEN environment variable is required for --push", file=sys.stderr)
            return 1
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
        api.upload_folder(
            repo_id=args.repo_id,
            folder_path=str(out_dir),
            repo_type="model",
            ignore_patterns=list(HF_RELEASE_IGNORE_PATTERNS),
        )
        print(f"Uploaded release to {args.repo_id}")
    return 0


def _cmd_export_mlx(args: argparse.Namespace) -> int:
    from omni_llm.export.export_mlx import export_mlx_bundle

    out_dir = export_mlx_bundle(
        ckpt_dir=Path(args.ckpt_dir),
        output_dir=Path(args.output_dir),
        bits=args.bits,
        engram_bits=args.engram_bits,
    )
    print(f"Exported MLX bundle to {out_dir}")
    return 0


def _cmd_mlx_train(args: argparse.Namespace) -> int:
    from omni_llm.data.streaming import MixedStreamingLoader, get_stage_specs
    from omni_llm.export.mlx_runtime import MlxOmniForCausalLM
    from omni_llm.training.mlx_train import (
        DEFAULT_LORA_TARGETS,
        apply_lora,
        load_lora_adapters,
        run_mlx_dpo,
        run_mlx_grpo,
        run_mlx_lm_train,
    )

    bundle_dir = Path(args.bundle_dir)
    if (bundle_dir / "mlx_manifest.json").is_file():
        model = MlxOmniForCausalLM.from_mlx_bundle(
            bundle_dir,
            gradient_checkpointing=bool(args.grad_checkpoint),
        )
    else:
        model = MlxOmniForCausalLM.from_pytorch_checkpoint(
            bundle_dir,
            dtype=args.dtype,
            gradient_checkpointing=bool(args.grad_checkpoint),
        )

    targets = (
        tuple(t.strip() for t in str(args.lora_targets).split(",") if t.strip())
        if args.lora_targets
        else DEFAULT_LORA_TARGETS
    )
    lora_meta = apply_lora(
        model,
        rank=int(args.lora_rank),
        alpha=float(args.lora_alpha),
        target_modules=targets,
        train_loop_and_router=not bool(args.no_train_scalars),
    )
    start_step = 0
    if args.resume_adapter:
        resumed = load_lora_adapters(model, Path(args.resume_adapter))
        start_step = int(resumed.get("step", 0))

    print(
        f"[mlx] loaded {bundle_dir} | stage={args.stage} | "
        f"trainable_params={lora_meta['trainable_params']:,} | start_step={start_step}",
        flush=True,
    )

    tok_ref = args.tokenizer or str(bundle_dir)
    tokenizer = _load_tokenizer(tok_ref)
    out_dir = Path(args.output_dir)

    if args.stage in ("pretrain", "sft"):
        specs = get_stage_specs(args.stage)
        loader = MixedStreamingLoader(
            specs=specs,
            tokenizer=tokenizer,
            seq_len=int(args.seq_len),
            mcp_augment_prob=float(args.mcp_augment_prob),
            cycle=True,
        )
        result = run_mlx_lm_train(
            model=model,
            train_iter=_BatchedStream(loader, int(args.micro_batch_size)),
            output_dir=out_dir,
            max_steps=int(args.max_steps),
            stage=args.stage,
            num_loops=int(args.num_loops),
            lr=float(args.lr),
            grad_accum_steps=int(args.grad_accum),
            save_every=args.save_every,
            log_every=int(args.log_every),
            chunk_size=int(args.chunk_size),
            lora_meta=lora_meta,
            start_step=start_step,
        )
    elif args.stage == "dpo":
        pairs = _iter_dpo_pairs(tokenizer, max_len=int(args.seq_len))
        result = run_mlx_dpo(
            model=model,
            pairs_iter=pairs,
            output_dir=out_dir,
            max_steps=int(args.max_steps),
            beta=float(args.beta),
            num_loops=int(args.num_loops),
            lr=float(args.lr),
            grad_accum_steps=int(args.grad_accum),
            save_every=args.save_every,
            log_every=int(args.log_every),
            lora_meta=lora_meta,
            start_step=start_step,
        )
    else:
        prompts = _iter_grpo_prompts(
            tokenizer,
            max_prompt_len=int(args.seq_len),
            mcp_augment_prob=float(args.mcp_augment_prob),
        )
        result = run_mlx_grpo(
            model=model,
            prompts_iter=prompts,
            output_dir=out_dir,
            max_steps=int(args.max_steps),
            group_size=int(args.group_size),
            num_loops=int(args.num_loops),
            max_new_tokens=int(args.max_new_tokens),
            lr=float(args.lr),
            tokenizer=tokenizer,
            save_every=args.save_every,
            log_every=int(args.log_every),
            lora_meta=lora_meta,
            start_step=start_step,
        )

    _write_json(out_dir / "train_summary.json", result)
    print(json.dumps(result, indent=2, default=str))
    return 0


def _cmd_mlx_merge(args: argparse.Namespace) -> int:
    from omni_llm.training.mlx_train import merge_lora_to_pytorch_checkpoint

    out_dir = merge_lora_to_pytorch_checkpoint(
        base_ckpt_dir=Path(args.base_ckpt_dir),
        adapter_dir=Path(args.adapter_dir),
        output_ckpt_dir=Path(args.output_dir),
    )
    print(f"Merged MLX LoRA adapters into PyTorch checkpoint at {out_dir}")
    return 0


def _cmd_mlx_generate(args: argparse.Namespace) -> int:
    import numpy as np

    from omni_llm.export.mlx_runtime import MlxOmniForCausalLM
    from omni_llm.training.mlx_train import apply_lora, load_lora_adapters

    bundle_dir = Path(args.bundle_dir)
    if (bundle_dir / "mlx_manifest.json").is_file():
        model = MlxOmniForCausalLM.from_mlx_bundle(bundle_dir)
    else:
        model = MlxOmniForCausalLM.from_pytorch_checkpoint(bundle_dir, dtype=args.dtype)

    if args.adapter_dir:
        ad_cfg = json.loads((Path(args.adapter_dir) / "adapter_config.json").read_text(encoding="utf-8"))
        apply_lora(
            model,
            rank=int(ad_cfg["rank"]),
            alpha=float(ad_cfg["alpha"]),
            target_modules=ad_cfg.get("target_modules", ("q_proj", "k_proj", "v_proj", "o_proj", "w_k", "w_v")),
            train_loop_and_router=bool(ad_cfg.get("train_loop_and_router", True)),
        )
        load_lora_adapters(model, Path(args.adapter_dir))

    tokenizer = _load_tokenizer(args.tokenizer or str(bundle_dir))
    encoded = tokenizer.encode(args.prompt, add_special_tokens=True)
    prompt_arr = np.array([encoded], dtype=np.int64)
    gen = model.generate_tokens(
        prompt_arr,
        max_new_tokens=int(args.max_new_tokens),
        num_loops=int(args.num_loops),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        eos_token_id=getattr(tokenizer, "eos_token_id", None),
    )
    text = tokenizer.decode(gen[0].tolist(), skip_special_tokens=True)
    print(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omni-llm",
        description="Omni-7B: Looped Transformer + Sparse MoE + Host-Offloaded Engram LLM CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pre = sub.add_parser("preflight", help="Validate streaming datasets and tool schemas")
    p_pre.add_argument("--stage", required=True, help="Stage name (pretrain, sft, dpo, grpo, all)")
    p_pre.add_argument("--samples", type=int, default=5)
    p_pre.add_argument("--timeout", type=int, default=30)
    p_pre.add_argument("--max-retries", type=int, default=3)
    p_pre.add_argument("--exclude-source", action="append", default=None)
    p_pre.set_defaults(func=_cmd_preflight)

    p_up = sub.add_parser("upcycle", help="Paired sparse upcycling from a dense HF teacher")
    p_up.add_argument("--seed-model", required=True)
    p_up.add_argument("--config", required=True)
    p_up.add_argument("--output-dir", required=True)
    p_up.add_argument("--noise-std", type=float, default=0.01)
    p_up.add_argument("--seed", type=int, default=42)
    p_up.set_defaults(func=_cmd_upcycle)

    p_pt = sub.add_parser("train-pretrain", help="Run Stage 1 continued pretraining")
    p_pt.add_argument("--config", required=True)
    p_pt.add_argument("--init-model-dir", default=None)
    p_pt.add_argument("--init-mode", choices=("upcycled", "scratch"), default="upcycled")
    p_pt.add_argument("--tokenizer", default=None)
    p_pt.add_argument("--output-dir", required=True)
    p_pt.add_argument("--drive-dir", default=None)
    p_pt.add_argument("--profile", default=None)
    p_pt.add_argument("--max-steps", type=int, required=True)
    p_pt.add_argument("--max-wall-minutes", type=float, default=None)
    p_pt.add_argument("--save-every", type=int, default=None)
    p_pt.add_argument("--seq-len", type=int, default=None)
    p_pt.add_argument("--smoke-benchmark", action="store_true")
    p_pt.add_argument("--enforce-cu-cap", action="store_true")
    p_pt.add_argument("--cu-cap", type=float, default=None)
    p_pt.add_argument("--cu-per-hour", type=float, default=None)
    p_pt.add_argument("--device", default="auto")
    p_pt.set_defaults(func=_cmd_train_pretrain)

    p_sft = sub.add_parser("train-sft", help="Run Stage 2 supervised fine-tuning")
    p_sft.add_argument("--config", required=True)
    p_sft.add_argument("--model-dir", required=True)
    p_sft.add_argument("--tokenizer", default=None)
    p_sft.add_argument("--output-dir", required=True)
    p_sft.add_argument("--drive-dir", default=None)
    p_sft.add_argument("--profile", default=None)
    p_sft.add_argument("--max-steps", type=int, required=True)
    p_sft.add_argument("--max-wall-minutes", type=float, default=None)
    p_sft.add_argument("--save-every", type=int, default=None)
    p_sft.add_argument("--seq-len", type=int, default=None)
    p_sft.add_argument("--num-loops", type=int, default=None)
    p_sft.add_argument("--mcp-augment-prob", type=float, default=0.25)
    p_sft.add_argument("--device", default="auto")
    p_sft.set_defaults(func=_cmd_train_sft)

    p_dpo = sub.add_parser("train-dpo", help="Run Stage 3a DPO preference alignment")
    p_dpo.add_argument("--config", required=True)
    p_dpo.add_argument("--model-dir", required=True)
    p_dpo.add_argument("--ref-model-dir", default=None)
    p_dpo.add_argument("--tokenizer", default=None)
    p_dpo.add_argument("--output-dir", required=True)
    p_dpo.add_argument("--drive-dir", default=None)
    p_dpo.add_argument("--profile", default=None)
    p_dpo.add_argument("--max-steps", type=int, required=True)
    p_dpo.add_argument("--max-wall-minutes", type=float, default=None)
    p_dpo.add_argument("--beta", type=float, default=None)
    p_dpo.add_argument("--lr", type=float, default=None)
    p_dpo.add_argument("--num-loops", type=int, default=None)
    p_dpo.add_argument("--save-every", type=int, default=None)
    p_dpo.add_argument("--device", default="auto")
    p_dpo.set_defaults(func=_cmd_train_dpo)

    p_grpo = sub.add_parser("train-grpo", help="Run Stage 3b verifiable GRPO")
    p_grpo.add_argument("--config", required=True)
    p_grpo.add_argument("--model-dir", required=True)
    p_grpo.add_argument("--ref-model-dir", default=None)
    p_grpo.add_argument("--tokenizer", default=None)
    p_grpo.add_argument("--output-dir", required=True)
    p_grpo.add_argument("--drive-dir", default=None)
    p_grpo.add_argument("--profile", default=None)
    p_grpo.add_argument("--max-steps", type=int, required=True)
    p_grpo.add_argument("--max-wall-minutes", type=float, default=None)
    p_grpo.add_argument("--group-size", type=int, default=None)
    p_grpo.add_argument("--kl-coef", type=float, default=None)
    p_grpo.add_argument("--num-loops", type=int, default=None)
    p_grpo.add_argument("--max-new-tokens", type=int, default=None)
    p_grpo.add_argument("--lr", type=float, default=None)
    p_grpo.add_argument("--save-every", type=int, default=None)
    p_grpo.add_argument("--device", default="auto")
    p_grpo.set_defaults(func=_cmd_train_grpo)

    p_ev = sub.add_parser("eval", help="Run loop ablation, tool compliance, and release gates")
    p_ev.add_argument("--stage", choices=("base", "instruct"), required=True)
    p_ev.add_argument("--model-dir", required=True)
    p_ev.add_argument("--tokenizer", default=None)
    p_ev.add_argument("--output", default=None)
    p_ev.add_argument("--seed-ppl", type=float, default=None)
    p_ev.add_argument("--step0-ppl", type=float, default=None)
    p_ev.add_argument("--loops", default="1,2,3")
    p_ev.add_argument("--seq-len", type=int, default=1024)
    p_ev.add_argument("--num-batches", type=int, default=8)
    p_ev.add_argument("--tool-eval-json", default=None)
    p_ev.add_argument("--max-tool-examples", type=int, default=200)
    p_ev.add_argument("--max-new-tokens", type=int, default=256)
    p_ev.add_argument("--device", default="auto")
    p_ev.set_defaults(func=_cmd_eval)

    p_pack = sub.add_parser("pack", help="Package a self-contained Hugging Face Hub release")
    p_pack.add_argument("--model-dir", required=True)
    p_pack.add_argument("--output-dir", required=True)
    p_pack.add_argument("--stage", choices=("base", "instruct"), required=True)
    p_pack.add_argument("--repo-id", required=True)
    p_pack.add_argument("--metrics-json", default=None)
    p_pack.add_argument("--tokenizer-dir", default=None)
    p_pack.add_argument("--push", action="store_true")
    p_pack.add_argument("--allow-unverified", action="store_true")
    p_pack.set_defaults(func=_cmd_pack)

    p_mlx = sub.add_parser("export-mlx", help="Export native Apple Silicon MLX bundle")
    p_mlx.add_argument("--ckpt-dir", required=True)
    p_mlx.add_argument("--output-dir", required=True)
    p_mlx.add_argument("--bits", type=int, choices=(4, 8), default=4)
    p_mlx.add_argument("--engram-bits", type=int, default=8)
    p_mlx.set_defaults(func=_cmd_export_mlx)

    p_mtrain = sub.add_parser("mlx-train", help="Run QLoRA training locally on Apple Silicon MLX GPU")
    p_mtrain.add_argument("--bundle-dir", required=True, help="MLX bundle dir or PyTorch checkpoint dir")
    p_mtrain.add_argument("--stage", choices=("pretrain", "sft", "dpo", "grpo"), required=True)
    p_mtrain.add_argument("--tokenizer", default=None)
    p_mtrain.add_argument("--output-dir", required=True)
    p_mtrain.add_argument("--max-steps", type=int, required=True)
    p_mtrain.add_argument("--seq-len", type=int, default=1024)
    p_mtrain.add_argument("--micro-batch-size", type=int, default=1)
    p_mtrain.add_argument("--grad-accum", type=int, default=8)
    p_mtrain.add_argument("--num-loops", type=int, default=3)
    p_mtrain.add_argument("--lora-rank", type=int, default=16)
    p_mtrain.add_argument("--lora-alpha", type=float, default=32.0)
    p_mtrain.add_argument("--lora-targets", default=None, help="Comma-separated linear names")
    p_mtrain.add_argument("--no-train-scalars", action="store_true")
    p_mtrain.add_argument("--lr", type=float, default=1e-4)
    p_mtrain.add_argument("--save-every", type=int, default=25)
    p_mtrain.add_argument("--log-every", type=int, default=1)
    p_mtrain.add_argument("--chunk-size", type=int, default=512)
    p_mtrain.add_argument("--resume-adapter", default=None)
    p_mtrain.add_argument("--grad-checkpoint", action="store_true", default=True)
    p_mtrain.add_argument("--no-grad-checkpoint", action="store_false", dest="grad_checkpoint")
    p_mtrain.add_argument("--mcp-augment-prob", type=float, default=0.25)
    p_mtrain.add_argument("--beta", type=float, default=0.1)
    p_mtrain.add_argument("--group-size", type=int, default=4)
    p_mtrain.add_argument("--max-new-tokens", type=int, default=128)
    p_mtrain.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    p_mtrain.set_defaults(func=_cmd_mlx_train)

    p_mmerge = sub.add_parser("mlx-merge", help="Merge MLX LoRA adapters back into a PyTorch checkpoint")
    p_mmerge.add_argument("--base-ckpt-dir", required=True)
    p_mmerge.add_argument("--adapter-dir", required=True)
    p_mmerge.add_argument("--output-dir", required=True)
    p_mmerge.set_defaults(func=_cmd_mlx_merge)

    p_mgen = sub.add_parser("mlx-generate", help="Run local Apple Silicon MLX inference")
    p_mgen.add_argument("--bundle-dir", required=True)
    p_mgen.add_argument("--tokenizer", default=None)
    p_mgen.add_argument("--prompt", required=True)
    p_mgen.add_argument("--adapter-dir", default=None)
    p_mgen.add_argument("--num-loops", type=int, default=3)
    p_mgen.add_argument("--max-new-tokens", type=int, default=128)
    p_mgen.add_argument("--temperature", type=float, default=0.0)
    p_mgen.add_argument("--top-p", type=float, default=1.0)
    p_mgen.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    p_mgen.set_defaults(func=_cmd_mlx_generate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        rc = int(args.func(args))
    except Exception as exc:
        if argv is None:
            print(f"[omni-llm] ERROR: {exc}", file=sys.stderr, flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        raise
    if argv is None:
        # Guard against hung HF streaming/aiohttp daemon threads deadlocking interpreter exit.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
