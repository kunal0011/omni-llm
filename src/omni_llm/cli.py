"""Unified CLI for Omni-7B preflight, upcycling, training, evaluation, and export."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any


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
    from safetensors.torch import load_file

    from omni_llm.model.configuration_omni import OmniConfig
    from omni_llm.model.modeling_omni import OmniForCausalLM

    path = Path(model_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Model directory not found: {path}")

    cfg = OmniConfig.from_pretrained(str(path))
    model = OmniForCausalLM(cfg)

    weights_path = path / "model.safetensors"
    if weights_path.is_file():
        state = load_file(str(weights_path), device="cpu")
        model.load_state_dict(state, strict=False)
        model.tie_weights()

    engram_path = path / "engram_tables.safetensors"
    if model.engram_modules() and engram_path.is_file():
        model.load_engram_tables(load_file(str(engram_path), device="cpu"))

    return model.to(device=device, dtype=dtype)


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
    if args.init_model_dir:
        model = _load_model_dir(args.init_model_dir, device=device, dtype=dtype)
    elif latest_ckpt is not None:
        model = _load_model_dir(latest_ckpt, device=device, dtype=dtype)
    elif args.init_mode == "scratch":
        model = OmniForCausalLM(OmniConfig.from_yaml(args.config)).to(device=device, dtype=dtype)
    else:
        raise ValueError(
            "Provide --init-model-dir (or --init-mode scratch) when no checkpoint exists to resume."
        )

    tok_ref = args.tokenizer or args.init_model_dir or (str(latest_ckpt) if latest_ckpt else None)
    if not tok_ref:
        raise ValueError("--tokenizer is required when --init-model-dir is not provided")
    tokenizer = _load_tokenizer(tok_ref)

    seq_len = int(args.seq_len or t_cfg.get("seq_len") or t_cfg.get("seq_len_initial", 2048))
    micro_bs = int(t_cfg.get("micro_batch_size", 1))
    specs = get_stage_specs("pretrain")
    loader = MixedStreamingLoader(specs=specs, tokenizer=tokenizer, seq_len=seq_len, cycle=True)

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


def _iter_dpo_pairs(
    tokenizer: Any,
    max_len: int,
    *,
    specs: Sequence[Any] | None = None,
    loader_fn: Any = None,
    seed: int = 0,
) -> Iterator[dict[str, Any]]:
    from omni_llm.data.streaming import get_stage_specs
    from omni_llm.data.templates import tokenize_assistant_only

    stage_specs = specs if specs is not None else get_stage_specs("dpo")
    for _spec, row in _interleave_weighted_streams(stage_specs, loader_fn=loader_fn, seed=seed):
        chosen = row.get("chosen")
        rejected = row.get("rejected")
        if not isinstance(chosen, list) or not isinstance(rejected, list):
            continue
        c_tok = tokenize_assistant_only(chosen, tokenizer, max_length=max_len)
        r_tok = tokenize_assistant_only(rejected, tokenizer, max_length=max_len)
        if len(c_tok["input_ids"]) < 2 or len(r_tok["input_ids"]) < 2:
            continue
        yield {
            "chosen_input_ids": c_tok["input_ids"],
            "chosen_labels": c_tok["labels"],
            "rejected_input_ids": r_tok["input_ids"],
            "rejected_labels": r_tok["labels"],
        }


def _cmd_train_dpo(args: argparse.Namespace) -> int:
    from omni_llm.training.checkpoint import find_latest_checkpoint, load_checkpoint
    from omni_llm.training.dpo import run_dpo

    raw_cfg = _apply_profile(_load_yaml_config(args.config), args.profile)
    t_cfg = raw_cfg["training"]
    out_dir = Path(args.output_dir)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None
    _sync_drive_latest_if_needed(out_dir, drive_dir)

    device = _resolve_device(args.device)
    dtype = _resolve_dtype(str(t_cfg.get("dtype", "bfloat16")), device)
    model = _load_model_dir(args.model_dir, device=device, dtype=dtype)
    latest = find_latest_checkpoint(out_dir)
    if latest is not None:
        load_checkpoint(latest, model=model, prefer_fp32_master=True)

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

    result = run_dpo(
        model=model,
        pairs_iter=_iter_dpo_pairs(tokenizer, max_len=seq_len),
        output_dir=out_dir,
        max_steps=args.max_steps,
        beta=beta,
        lr=lr,
        num_loops=num_loops,
        engram_lr=float(t_cfg.get("engram_lr", 2e-4)),
        weight_decay=float(t_cfg.get("weight_decay", 0.05)),
        max_grad_norm=float(t_cfg.get("max_grad_norm", 1.0)),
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
) -> Iterator[dict[str, Any]]:
    from omni_llm.data.mcp_augment import normalize_tool_record
    from omni_llm.data.streaming import get_stage_specs
    from omni_llm.data.templates import format_chat_example

    stage_specs = specs if specs is not None else get_stage_specs("grpo")
    for spec, row in _interleave_weighted_streams(stage_specs, loader_fn=loader_fn, seed=seed):
        if spec.is_tool:
            norm = normalize_tool_record(spec.name, row)
            if norm is None or not norm.get("messages"):
                continue
            prompt_msgs = [m for m in norm["messages"] if m.get("role") != "assistant"][:2]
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
            answer = row.get("answer") or row.get("solution")
            if not question or not answer:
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
                "gold_answer": str(answer),
            }


def _cmd_train_grpo(args: argparse.Namespace) -> int:
    from omni_llm.training.checkpoint import find_latest_checkpoint, load_checkpoint
    from omni_llm.training.grpo import run_grpo

    raw_cfg = _apply_profile(_load_yaml_config(args.config), args.profile)
    t_cfg = raw_cfg["training"]
    out_dir = Path(args.output_dir)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None
    _sync_drive_latest_if_needed(out_dir, drive_dir)

    device = _resolve_device(args.device)
    dtype = _resolve_dtype(str(t_cfg.get("dtype", "bfloat16")), device)
    model = _load_model_dir(args.model_dir, device=device, dtype=dtype)
    latest = find_latest_checkpoint(out_dir)
    if latest is not None:
        load_checkpoint(latest, model=model, prefer_fp32_master=True)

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

    result = run_grpo(
        model=model,
        prompts_iter=_iter_grpo_prompts(tokenizer, max_prompt_len=max_prompt_len),
        output_dir=out_dir,
        max_steps=args.max_steps,
        group_size=group_size,
        kl_coef=kl_coef,
        num_loops=num_loops,
        max_new_tokens=max_new_tokens,
        lr=lr,
        engram_lr=float(t_cfg.get("engram_lr", 1e-4)),
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
        clip_eps=float(t_cfg.get("clip_eps", 0.2)),
        temperature=float(t_cfg.get("temperature", 0.8)),
        top_p=float(t_cfg.get("top_p", 0.95)),
        max_grad_norm=float(t_cfg.get("max_grad_norm", 1.0)),
        save_every=save_every,
        keep_last=int(t_cfg.get("keep_last_checkpoints", 2)),
        tokenizer=tokenizer,
        max_wall_minutes=args.max_wall_minutes,
        drive_dir=drive_dir,
    )
    _write_json(out_dir / "train_summary.json", result)
    print(json.dumps(result, indent=2, default=str))
    return 0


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

    specs = get_stage_specs("pretrain")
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
        tool_examples: list[dict[str, Any]] = []
        if args.tool_eval_json:
            tool_examples = json.loads(Path(args.tool_eval_json).read_text(encoding="utf-8"))
            if args.max_tool_examples > 0:
                tool_examples = tool_examples[: args.max_tool_examples]

        def _gen(example: dict[str, Any]) -> str:
            prompt_text = format_chat_example(
                example["messages"],
                tools=example.get("tools"),
                add_generation_prompt=True,
            )
            ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            seq = model.generate_tokens(
                input_ids=inp,
                max_new_tokens=args.max_new_tokens,
                num_loops=loop_counts[-1],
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

    device = _resolve_device("cpu")
    dtype = _resolve_dtype("float32", device)
    model = _load_model_dir(args.model_dir, device=device, dtype=dtype)

    metrics: dict[str, Any] = {}
    loop_ablation: dict[Any, Any] = {}
    if args.metrics_json:
        payload = json.loads(Path(args.metrics_json).read_text(encoding="utf-8"))
        metrics = payload.get("metrics", payload)
        loop_ablation = payload.get("loop_ablation", {})

    out_dir = package_hf_repo(
        model=model,
        output_dir=Path(args.output_dir),
        stage=args.stage,
        repo_id=args.repo_id,
        metrics=metrics,
        loop_ablation=loop_ablation,
        tokenizer_dir=Path(args.tokenizer_dir) if args.tokenizer_dir else None,
    )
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
    p_pack.set_defaults(func=_cmd_pack)

    p_mlx = sub.add_parser("export-mlx", help="Export native Apple Silicon MLX bundle")
    p_mlx.add_argument("--ckpt-dir", required=True)
    p_mlx.add_argument("--output-dir", required=True)
    p_mlx.add_argument("--bits", type=int, choices=(4, 8), default=4)
    p_mlx.add_argument("--engram-bits", type=int, default=8)
    p_mlx.set_defaults(func=_cmd_export_mlx)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
