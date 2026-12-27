"""Stage 1 pretraining loop with atomic checkpoint resume, CPU Engram Adagrad, and smoke benchmarks."""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from omni_llm.model.engram import RowWiseCPUAdagrad
from omni_llm.model.modeling_omni import OmniCausalLMOutput, OmniForCausalLM
from omni_llm.training.checkpoint import (
    find_latest_checkpoint,
    load_checkpoint,
    save_atomic_checkpoint,
    sync_checkpoint,
)
from omni_llm.training.optim import (
    DEFAULT_LOOP_CURRICULUM,
    build_gpu_optimizer,
    get_cosine_lr,
    get_curriculum_loops,
)

# Default Colab H100 80GB Compute Unit consumption rate (CU/hr) for smoke projections.
DEFAULT_H100_CU_PER_HOUR = 11.7
DEFAULT_CU_CAP = 500.0
CU_BUDGET_FALLBACK_STEPS: tuple[str, ...] = (
    "Run Stage 3b GRPO rollouts at num_loops=2 (or reduce group size G from 8 to 4) and/or reduce Stage 3b prompt count from 15k to 8k.",
    "Shorten the Stage 1 3x loop curriculum tail (e.g., 20% 1x / 40% 2x / 40% 3x).",
    "Reduce Stage 1 CPT token budget from 5.0B to 3.0B (preserving the 50/30/20 data mix).",
    "Add fused/grouped-GEMM MoE dispatch (torch.compile or Triton kernel) before reducing Engram table size.",
)


def _resolve_cfg(config: dict[str, Any], key: str, default: Any = None) -> Any:
    training_block = config.get("training")
    if isinstance(training_block, dict) and key in training_block:
        return training_block[key]
    return config.get(key, default)


def _parse_loop_schedule(config: dict[str, Any]) -> tuple[tuple[float, int], ...]:
    raw = _resolve_cfg(config, "loop_curriculum", None)
    if raw is None:
        return DEFAULT_LOOP_CURRICULUM
    parsed: list[tuple[float, int]] = []
    for entry in raw:
        if isinstance(entry, dict):
            parsed.append((float(entry["until_frac"]), int(entry["num_loops"])))
        else:
            parsed.append((float(entry[0]), int(entry[1])))
    return tuple(parsed)


def _get_model_device(model: OmniForCausalLM) -> torch.device:
    for param in model.parameters():
        return param.device
    return torch.device("cpu")


def _build_engram_optimizer(
    model: OmniForCausalLM,
) -> tuple[list[Tensor], RowWiseCPUAdagrad | None]:
    engram_mods = model.engram_modules()
    tables: list[Tensor] = []
    queues: list[list[tuple[Tensor, Tensor]]] = []
    for mod in engram_mods:
        tables.extend(mod.master_tables)
        queues.extend(mod.sparse_grad_queues)
    if not tables:
        return [], None
    return tables, RowWiseCPUAdagrad(num_tables=len(tables), sparse_queues=queues)


def _prepare_batch(
    batch: dict[str, Any],
    device: torch.device,
    *,
    require_labels: bool,
) -> tuple[Tensor, Tensor | None, Tensor]:
    if "input_ids" not in batch:
        raise KeyError("Training batch must contain 'input_ids'")
    input_ids = batch["input_ids"]
    if not isinstance(input_ids, Tensor):
        input_ids = torch.tensor(input_ids, dtype=torch.long)
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    input_ids = input_ids.to(device=device, dtype=torch.long)

    attention_mask = batch.get("attention_mask")
    if attention_mask is not None:
        if not isinstance(attention_mask, Tensor):
            attention_mask = torch.tensor(attention_mask, dtype=torch.long)
        if attention_mask.ndim == 1:
            attention_mask = attention_mask.unsqueeze(0)
        attention_mask = attention_mask.to(device=device)

    labels = batch.get("labels")
    if labels is None:
        if require_labels:
            raise ValueError("SFT batches must include 'labels' with -100-masked prompt tokens")
        labels = input_ids.clone()
    else:
        if not isinstance(labels, Tensor):
            labels = torch.tensor(labels, dtype=torch.long)
        if labels.ndim == 1:
            labels = labels.unsqueeze(0)
        labels = labels.to(device=device, dtype=torch.long)

    return input_ids, attention_mask, labels


def _snapshot_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "torch_rng_state": torch.get_rng_state(),
        "py_rng_state": random.getstate(),
    }
    if torch.cuda.is_available():
        state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    torch_rng = state.get("torch_rng_state")
    if isinstance(torch_rng, Tensor):
        torch.set_rng_state(torch_rng.to(device="cpu", dtype=torch.uint8))
    py_rng = state.get("py_rng_state")
    if py_rng is not None:
        random.setstate(py_rng)
    cuda_rng = state.get("cuda_rng_state")
    if cuda_rng is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.to(device="cpu", dtype=torch.uint8) for s in cuda_rng])


def _maybe_compile(model: OmniForCausalLM, config: dict[str, Any], device: torch.device) -> Any:
    want_compile = bool(_resolve_cfg(config, "compile", False))
    if want_compile and device.type == "cuda":
        return torch.compile(model)
    return model


def _build_trainer_state(
    step: int,
    stage: str,
    train_iter: Any,
    last_loss: float | None,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "step": int(step),
        "stage": stage,
        "last_loss": last_loss,
        **_snapshot_rng_state(),
    }
    if hasattr(train_iter, "state_dict") and callable(train_iter.state_dict):
        state["train_iter_state"] = train_iter.state_dict()
    return state


def _save_and_maybe_sync(
    output_dir: Path,
    step: int,
    model: OmniForCausalLM,
    optimizer_gpu: torch.optim.Optimizer,
    optimizer_engram: RowWiseCPUAdagrad | None,
    trainer_state: dict[str, Any],
    keep_last: int,
    drive_dir: Path | None,
) -> Path:
    ckpt_path = save_atomic_checkpoint(
        output_root=output_dir,
        step=step,
        model=model,
        optimizer_gpu=optimizer_gpu,
        optimizer_engram=optimizer_engram,
        trainer_state=trainer_state,
        save_engram_master=True,
        keep_last=keep_last,
    )
    if drive_dir is not None:
        sync_checkpoint(ckpt_path, drive_dir=drive_dir)
    return ckpt_path


def _run_training_loop(
    model: OmniForCausalLM,
    train_iter: Any,
    config: dict[str, Any],
    output_dir: Path,
    max_steps: int,
    *,
    stage: str,
    default_lr: float,
    default_engram_lr: float,
    default_weight_decay: float,
    default_warmup_ratio: float,
    require_labels: bool,
    loop_fn: Callable[[int, int], int],
    max_wall_minutes: float | None = None,
    smoke_benchmark: bool = False,
) -> dict[str, Any]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = _get_model_device(model)
    total_steps = int(max_steps)

    max_lr = float(_resolve_cfg(config, "learning_rate", default_lr))
    min_lr_cfg = _resolve_cfg(config, "min_lr", None)
    min_lr_ratio = float(_resolve_cfg(config, "min_lr_ratio", 0.1))
    min_lr = float(min_lr_cfg) if min_lr_cfg is not None else max_lr * min_lr_ratio
    engram_lr = float(_resolve_cfg(config, "engram_lr", default_engram_lr))
    weight_decay = float(_resolve_cfg(config, "weight_decay", default_weight_decay))
    warmup_cfg = _resolve_cfg(config, "warmup_steps", None)
    warmup_ratio = float(_resolve_cfg(config, "warmup_ratio", default_warmup_ratio))
    warmup_steps = int(warmup_cfg) if warmup_cfg is not None else int(round(total_steps * warmup_ratio))
    max_grad_norm = float(_resolve_cfg(config, "max_grad_norm", 1.0))
    grad_accum_steps = max(1, int(_resolve_cfg(config, "grad_accum_steps", 1)))
    keep_last = int(_resolve_cfg(config, "keep_last_checkpoints", 2))
    save_every_raw = _resolve_cfg(config, "save_every", _resolve_cfg(config, "checkpoint_every", None))
    save_every = int(save_every_raw) if save_every_raw is not None else None
    drive_dir_raw = _resolve_cfg(config, "drive_dir", None)
    drive_dir = Path(drive_dir_raw) if drive_dir_raw is not None else None

    opt_name = str(_resolve_cfg(config, "optimizer_gpu", "")).lower()
    use_8bit = bool(_resolve_cfg(config, "use_8bit", opt_name == "adamw_8bit"))

    if _resolve_cfg(config, "gradient_checkpointing", False):
        model.gradient_checkpointing = True

    optimizer_gpu = build_gpu_optimizer(
        model=model,
        lr=max_lr,
        weight_decay=weight_decay,
        use_8bit=use_8bit,
    )
    engram_tables, optimizer_engram = _build_engram_optimizer(model)

    start_step = 0
    resumed_from: str | None = None
    last_saved_step: int | None = None
    latest_ckpt = find_latest_checkpoint(out_path)
    if latest_ckpt is not None:
        loaded_state = load_checkpoint(
            ckpt_dir=latest_ckpt,
            model=model,
            optimizer_gpu=optimizer_gpu,
            optimizer_engram=optimizer_engram,
            prefer_fp32_master=True,
        )
        start_step = int(loaded_state.get("step", 0))
        resumed_from = str(latest_ckpt)
        last_saved_step = start_step
        _restore_rng_state(loaded_state)
        if (
            "train_iter_state" in loaded_state
            and hasattr(train_iter, "load_state_dict")
            and callable(train_iter.load_state_dict)
        ):
            train_iter.load_state_dict(loaded_state["train_iter_state"])

    use_bf16_autocast = device.type == "cuda" and str(
        _resolve_cfg(config, "dtype", "bfloat16")
    ).lower() in {"bf16", "bfloat16"}
    exec_model = _maybe_compile(model, config, device)
    model.train()

    batch_iter = iter(train_iter)
    step = start_step
    loss_history: list[float] = []
    lm_loss_history: list[float] = []
    aux_z_loss_history: list[float] = []
    tokens_processed = 0
    steady_tokens = 0
    steady_start: float | None = None
    last_ckpt_path: str | None = resumed_from
    stopped_reason = "completed"
    log_every = int(_resolve_cfg(config, "log_every", 1 if smoke_benchmark else 10))
    wall_start = time.monotonic()

    try:
        while step < total_steps:
            if max_wall_minutes is not None and (time.monotonic() - wall_start) >= float(max_wall_minutes) * 60.0:
                if last_saved_step != step:
                    trainer_state = _build_trainer_state(
                        step,
                        stage,
                        train_iter,
                        loss_history[-1] if loss_history else None,
                    )
                    saved = _save_and_maybe_sync(
                        out_path,
                        step,
                        model,
                        optimizer_gpu,
                        optimizer_engram,
                        trainer_state,
                        keep_last,
                        drive_dir,
                    )
                    last_ckpt_path = str(saved)
                    last_saved_step = step
                stopped_reason = "max_wall_minutes"
                break

            num_loops = loop_fn(step, total_steps)
            step_t0 = time.monotonic()
            optimizer_gpu.zero_grad(set_to_none=True)
            if optimizer_engram is not None:
                optimizer_engram.zero_grad(engram_tables)

            step_loss = 0.0
            step_lm_loss = 0.0
            step_z_loss = 0.0
            step_tokens = 0
            microbatches_done = 0

            for _ in range(grad_accum_steps):
                try:
                    raw_batch = next(batch_iter)
                except StopIteration:
                    stopped_reason = "data_exhausted"
                    break

                input_ids, attention_mask, labels = _prepare_batch(
                    raw_batch,
                    device=device,
                    require_labels=require_labels,
                )
                autocast_ctx = (
                    torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_bf16_autocast
                    else nullcontext()
                )
                with autocast_ctx:
                    outputs: OmniCausalLMOutput = exec_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        num_loops=num_loops,
                    )
                    assert outputs.loss is not None
                    # outputs.loss already equals lm_loss + aux_z_loss (do not add aux_z_loss again).
                    loss = outputs.loss

                (loss / float(grad_accum_steps)).backward()
                step_loss += float(loss.detach().float().item())
                if outputs.lm_loss is not None:
                    step_lm_loss += float(outputs.lm_loss.detach().float().item())
                if outputs.aux_z_loss is not None:
                    step_z_loss += float(outputs.aux_z_loss.detach().float().item())
                mb_tokens = int(input_ids.numel())
                step_tokens += mb_tokens
                tokens_processed += mb_tokens
                microbatches_done += 1

            if microbatches_done == 0:
                if last_saved_step != step:
                    trainer_state = _build_trainer_state(
                        step,
                        stage,
                        train_iter,
                        loss_history[-1] if loss_history else None,
                    )
                    saved = _save_and_maybe_sync(
                        out_path,
                        step,
                        model,
                        optimizer_gpu,
                        optimizer_engram,
                        trainer_state,
                        keep_last,
                        drive_dir,
                    )
                    last_ckpt_path = str(saved)
                    last_saved_step = step
                break

            if microbatches_done != grad_accum_steps:
                scale = float(grad_accum_steps) / float(microbatches_done)
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.mul_(scale)
                for mod in model.engram_modules():
                    for queue in mod.sparse_grad_queues:
                        for q_idx, (indices, grad) in enumerate(queue):
                            queue[q_idx] = (indices, grad * scale)

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

            cur_lr = get_cosine_lr(
                step=step,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                max_lr=max_lr,
                min_lr=min_lr,
            )
            for group in optimizer_gpu.param_groups:
                group["lr"] = cur_lr
            lr_scale = (cur_lr / max_lr) if max_lr > 0.0 else 1.0
            cur_engram_lr = engram_lr * lr_scale

            optimizer_gpu.step()
            if optimizer_engram is not None:
                optimizer_engram.step(engram_tables, lr=cur_engram_lr)
            model.update_all_router_biases()

            step_dt = max(time.monotonic() - step_t0, 1e-9)
            if (step - start_step) == 0:
                steady_start = time.monotonic()
            else:
                steady_tokens += step_tokens

            inv_mb = 1.0 / float(microbatches_done)
            mean_loss = step_loss * inv_mb
            mean_lm = step_lm_loss * inv_mb
            loss_history.append(mean_loss)
            lm_loss_history.append(mean_lm)
            aux_z_loss_history.append(step_z_loss * inv_mb)
            step += 1

            if log_every > 0 and (step == start_step + 1 or step % log_every == 0 or step == total_steps):
                step_tps = float(step_tokens) / step_dt
                print(
                    f"[{stage}] step={step}/{total_steps} loops={num_loops} "
                    f"loss={mean_loss:.4f} lm={mean_lm:.4f} tok/s={step_tps:.0f} "
                    f"lr={cur_lr:.2e} dt={step_dt:.1f}s",
                    flush=True,
                )

            if save_every is not None and save_every > 0 and step % save_every == 0:
                trainer_state = _build_trainer_state(step, stage, train_iter, loss_history[-1])
                saved = _save_and_maybe_sync(
                    out_path,
                    step,
                    model,
                    optimizer_gpu,
                    optimizer_engram,
                    trainer_state,
                    keep_last,
                    drive_dir,
                )
                last_ckpt_path = str(saved)
                last_saved_step = step

            if stopped_reason == "data_exhausted":
                if last_saved_step != step:
                    trainer_state = _build_trainer_state(step, stage, train_iter, loss_history[-1])
                    saved = _save_and_maybe_sync(
                        out_path,
                        step,
                        model,
                        optimizer_gpu,
                        optimizer_engram,
                        trainer_state,
                        keep_last,
                        drive_dir,
                    )
                    last_ckpt_path = str(saved)
                    last_saved_step = step
                break

        if step > start_step and last_saved_step != step:
            trainer_state = _build_trainer_state(
                step,
                stage,
                train_iter,
                loss_history[-1] if loss_history else None,
            )
            saved = _save_and_maybe_sync(
                out_path,
                step,
                model,
                optimizer_gpu,
                optimizer_engram,
                trainer_state,
                keep_last,
                drive_dir,
            )
            last_ckpt_path = str(saved)
            last_saved_step = step
    finally:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    elapsed_seconds = max(time.monotonic() - wall_start, 1e-9)
    if (step - start_step) >= 2 and steady_start is not None and steady_tokens > 0:
        steady_elapsed = max(time.monotonic() - steady_start, 1e-9)
        measured_tps = float(steady_tokens) / steady_elapsed
    else:
        measured_tps = float(tokens_processed) / elapsed_seconds
    result: dict[str, Any] = {
        "step": step,
        "start_step": start_step,
        "steps_run": step - start_step,
        "loss_history": loss_history,
        "lm_loss_history": lm_loss_history,
        "aux_z_loss_history": aux_z_loss_history,
        "final_loss": loss_history[-1] if loss_history else None,
        "checkpoint_path": last_ckpt_path,
        "stopped_reason": stopped_reason,
        "tokens_processed": tokens_processed,
        "elapsed_seconds": elapsed_seconds,
        "resumed_from": resumed_from,
    }

    if smoke_benchmark:
        cu_per_hour = float(_resolve_cfg(config, "compute_units_per_hour", DEFAULT_H100_CU_PER_HOUR))
        cu_cap = float(_resolve_cfg(config, "cu_cap", DEFAULT_CU_CAP))
        target_tokens = int(_resolve_cfg(config, "target_tokens", max(tokens_processed, 1)))
        tokens_per_sec = measured_tps
        projected_hours = (float(target_tokens) / max(tokens_per_sec, 1e-9)) / 3600.0
        projected_cu = projected_hours * cu_per_hour
        within_budget = projected_cu <= cu_cap
        fallback_steps = [] if within_budget else list(CU_BUDGET_FALLBACK_STEPS)
        result["tokens_per_sec"] = tokens_per_sec
        result["compute_units_per_hour"] = cu_per_hour
        result["cu_cap"] = cu_cap
        result["projected_hours"] = projected_hours
        result["projected_cu"] = projected_cu
        result["within_budget"] = within_budget
        result["fallback_steps"] = fallback_steps
        summary_path = out_path / "train_summary.json"
        out_path.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
        print(
            f"[smoke] steady_tok/s={tokens_per_sec:.0f} cu/hr={cu_per_hour:.1f} "
            f"target_tokens={target_tokens} projected_hours={projected_hours:.1f} "
            f"projected_cu={projected_cu:.1f} cu_cap={cu_cap:.1f} within_budget={within_budget}",
            flush=True,
        )
        if bool(_resolve_cfg(config, "enforce_cu_cap", False)) and not within_budget:
            raise RuntimeError(
                f"Projected compute ({projected_cu:.2f} CU) exceeds cu_cap ({cu_cap:.2f} CU). "
                f"Apply spec §3 fallback ladder: {'; '.join(fallback_steps)}"
            )

    return result


def run_pretrain(
    model: OmniForCausalLM,
    train_iter: Any,
    config: dict[str, Any],
    output_dir: Path,
    max_steps: int,
    max_wall_minutes: float | None = None,
    smoke_benchmark: bool = False,
) -> dict[str, Any]:
    """Run Stage 1 continued pretraining with looped-core curriculum and atomic resume."""
    schedule = _parse_loop_schedule(config)
    return _run_training_loop(
        model=model,
        train_iter=train_iter,
        config=config,
        output_dir=output_dir,
        max_steps=max_steps,
        stage="pretrain",
        default_lr=1.5e-4,
        default_engram_lr=5.0e-3,
        default_weight_decay=0.1,
        default_warmup_ratio=0.03,
        require_labels=False,
        loop_fn=lambda step, total: get_curriculum_loops(step, total, schedule=schedule),
        max_wall_minutes=max_wall_minutes,
        smoke_benchmark=smoke_benchmark,
    )
