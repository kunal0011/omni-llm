"""Stage 3a Direct Preference Optimization (DPO) trainer with precomputed ref logprobs."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext
import json
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from omni_llm.model.modeling_omni import OmniCausalLMOutput, OmniForCausalLM
from omni_llm.training.checkpoint import (
    find_latest_checkpoint,
    load_checkpoint,
    save_atomic_checkpoint,
    sync_checkpoint,
)
from omni_llm.training.optim import build_gpu_optimizer
from omni_llm.training.pretrain import (
    _build_engram_optimizer,
    _get_model_device,
    _restore_rng_state,
    _snapshot_rng_state,
)


def compute_dpo_loss(
    policy_chosen_logp: Tensor,
    policy_rejected_logp: Tensor,
    ref_chosen_logp: Tensor,
    ref_rejected_logp: Tensor,
    beta: float = 0.1,
) -> Tensor:
    """Compute exact standard DPO loss: ``-logsigmoid(beta * ((pi_c - ref_c) - (pi_r - ref_r)))``."""
    pi_c = policy_chosen_logp.float()
    pi_r = policy_rejected_logp.float()
    ref_c = ref_chosen_logp.float()
    ref_r = ref_rejected_logp.float()
    logits = float(beta) * ((pi_c - ref_c) - (pi_r - ref_r))
    return -F.logsigmoid(logits).mean()


def _to_2d_long(value: Any, device: torch.device) -> Tensor:
    tensor = value if isinstance(value, Tensor) else torch.tensor(value, dtype=torch.long)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    return tensor.to(device=device, dtype=torch.long)


def _compute_sequence_logp(
    model: OmniForCausalLM,
    input_ids: Tensor,
    *,
    labels: Tensor | None = None,
    attention_mask: Tensor | None = None,
    num_loops: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Return ``(sum_logp[B], aux_z_loss)`` over non-masked shifted target tokens."""
    outputs: OmniCausalLMOutput = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        num_loops=num_loops,
    )
    assert outputs.logits is not None
    shift_logits = outputs.logits[:, :-1, :].float()
    shift_targets = input_ids[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logp = log_probs.gather(-1, shift_targets.unsqueeze(-1)).squeeze(-1)

    if labels is not None:
        mask = labels[:, 1:].ne(-100)
    elif attention_mask is not None:
        mask = attention_mask[:, 1:].ne(0)
    else:
        mask = torch.ones_like(token_logp, dtype=torch.bool)

    sum_logp = (token_logp * mask.to(token_logp.dtype)).sum(dim=-1)
    z_loss = (
        outputs.aux_z_loss.float()
        if outputs.aux_z_loss is not None
        else sum_logp.new_zeros(())
    )
    return sum_logp, z_loss


def _normalize_pair(pair: dict[str, Any], device: torch.device) -> dict[str, Tensor | None]:
    if "chosen_input_ids" not in pair or "rejected_input_ids" not in pair:
        raise KeyError("DPO pair must contain 'chosen_input_ids' and 'rejected_input_ids'")
    chosen_ids = _to_2d_long(pair["chosen_input_ids"], device)
    rejected_ids = _to_2d_long(pair["rejected_input_ids"], device)

    chosen_mask = (
        _to_2d_long(pair["chosen_attention_mask"], device)
        if pair.get("chosen_attention_mask") is not None
        else None
    )
    rejected_mask = (
        _to_2d_long(pair["rejected_attention_mask"], device)
        if pair.get("rejected_attention_mask") is not None
        else None
    )

    chosen_labels = (
        _to_2d_long(pair["chosen_labels"], device)
        if pair.get("chosen_labels") is not None
        else None
    )
    rejected_labels = (
        _to_2d_long(pair["rejected_labels"], device)
        if pair.get("rejected_labels") is not None
        else None
    )

    prompt_len = pair.get("prompt_len")
    if prompt_len is not None:
        p_len = int(prompt_len)
        if chosen_labels is None:
            chosen_labels = chosen_ids.clone()
            chosen_labels[:, :p_len] = -100
        if rejected_labels is None:
            rejected_labels = rejected_ids.clone()
            rejected_labels[:, :p_len] = -100

    return {
        "chosen_ids": chosen_ids,
        "rejected_ids": rejected_ids,
        "chosen_mask": chosen_mask,
        "rejected_mask": rejected_mask,
        "chosen_labels": chosen_labels,
        "rejected_labels": rejected_labels,
    }


def _move_pair_to_device(
    pair: dict[str, Tensor | None], device: torch.device
) -> dict[str, Tensor | None]:
    return {
        k: (v.to(device=device) if v is not None else None)
        for k, v in pair.items()
    }


def run_dpo(
    model: OmniForCausalLM,
    pairs_iter: Iterable[dict[str, Any]],
    output_dir: Path,
    max_steps: int,
    beta: float = 0.1,
    lr: float = 5e-6,
    *,
    ref_model: OmniForCausalLM | None = None,
    num_loops: int | None = None,
    engram_lr: float = 1e-4,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    grad_accum_steps: int = 1,
    use_8bit: bool = False,
    gradient_checkpointing: bool = False,
    dtype: str = "bfloat16",
    save_every: int | None = None,
    keep_last: int = 2,
    max_wall_minutes: float | None = None,
    drive_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Stage 3a DPO using precomputed CPU-cached reference logprobs (no second model copy)."""
    wall_start = time.monotonic()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = _get_model_device(model)
    total_steps = int(max_steps)
    grad_accum = max(1, int(grad_accum_steps))

    if gradient_checkpointing:
        model.gradient_checkpointing = True

    optimizer_gpu = build_gpu_optimizer(
        model=model,
        lr=float(lr),
        weight_decay=float(weight_decay),
        use_8bit=bool(use_8bit),
    )
    engram_tables, optimizer_engram = _build_engram_optimizer(model)

    latest_ckpt = find_latest_checkpoint(out_path)
    start_step = 0
    resumed_from: str | None = None
    last_saved_step: int | None = None
    last_ckpt_path: str | None = None
    if latest_ckpt is not None:
        state_file = latest_ckpt / "trainer_state.json"
        if state_file.is_file():
            raw_meta = json.loads(state_file.read_text(encoding="utf-8"))
            start_step = int(raw_meta.get("step", 0))

    use_bf16_autocast = device.type == "cuda" and str(dtype).lower() in {"bf16", "bfloat16"}
    stopped_reason = "completed"

    # Skip pairs already consumed prior to resume, then collect remaining needed pairs.
    remaining_steps = max(0, total_steps - start_step)
    needed_pairs = remaining_steps * grad_accum
    iterator = iter(pairs_iter)
    if start_step > 0 and needed_pairs > 0:
        for _ in range(start_step * grad_accum):
            try:
                next(iterator)
            except StopIteration:
                break

    raw_pairs: list[dict[str, Any]] = []
    if max_wall_minutes is not None and (time.monotonic() - wall_start) >= float(max_wall_minutes) * 60.0:
        stopped_reason = "max_wall_minutes"
    else:
        for _ in range(needed_pairs):
            try:
                raw_pairs.append(next(iterator))
            except StopIteration:
                break

    # Precompute frozen reference logprobs under no_grad BEFORE loading a resumed policy
    # checkpoint into `model`, so the initial SFT `model` (or explicit `ref_model`) is always
    # used as the frozen reference without duplicating a 7B model in VRAM.
    cached_pairs: list[tuple[dict[str, Tensor | None], Tensor, Tensor]] = []
    if raw_pairs and stopped_reason != "max_wall_minutes":
        ref_src = ref_model if ref_model is not None else model
        ref_device = _get_model_device(ref_src)
        ref_use_bf16 = ref_device.type == "cuda" and str(dtype).lower() in {"bf16", "bfloat16"}
        ref_was_training = ref_src.training
        ref_src.eval()
        try:
            with torch.no_grad():
                for raw in raw_pairs:
                    if (
                        max_wall_minutes is not None
                        and (time.monotonic() - wall_start) >= float(max_wall_minutes) * 60.0
                    ):
                        stopped_reason = "max_wall_minutes"
                        break
                    norm_cpu = _normalize_pair(raw, device=torch.device("cpu"))
                    norm_dev = _move_pair_to_device(norm_cpu, device=ref_device)
                    assert norm_dev["chosen_ids"] is not None and norm_dev["rejected_ids"] is not None
                    ref_ctx = (
                        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                        if ref_use_bf16
                        else nullcontext()
                    )
                    with ref_ctx:
                        ref_c, _ = _compute_sequence_logp(
                            ref_src,
                            norm_dev["chosen_ids"],
                            labels=norm_dev["chosen_labels"],
                            attention_mask=norm_dev["chosen_mask"],
                            num_loops=num_loops,
                        )
                        ref_r, _ = _compute_sequence_logp(
                            ref_src,
                            norm_dev["rejected_ids"],
                            labels=norm_dev["rejected_labels"],
                            attention_mask=norm_dev["rejected_mask"],
                            num_loops=num_loops,
                        )
                    cached_pairs.append(
                        (
                            norm_cpu,
                            ref_c.detach().to(device="cpu"),
                            ref_r.detach().to(device="cpu"),
                        )
                    )
        finally:
            if ref_was_training:
                ref_src.train()

    if latest_ckpt is not None:
        loaded_state = load_checkpoint(
            ckpt_dir=latest_ckpt,
            model=model,
            optimizer_gpu=optimizer_gpu,
            optimizer_engram=optimizer_engram,
            prefer_fp32_master=True,
        )
        start_step = int(loaded_state.get("step", start_step))
        resumed_from = str(latest_ckpt)
        last_saved_step = start_step
        last_ckpt_path = resumed_from
        _restore_rng_state(loaded_state)

    loss_history: list[float] = []
    dpo_loss_history: list[float] = []
    reward_margin_history: list[float] = []
    step = start_step
    pair_cursor = 0

    model.train()
    while step < total_steps and stopped_reason != "max_wall_minutes":
        step_start = time.monotonic()
        if (
            max_wall_minutes is not None
            and (time.monotonic() - wall_start) >= float(max_wall_minutes) * 60.0
        ):
            stopped_reason = "max_wall_minutes"
            break
        if pair_cursor >= len(cached_pairs):
            stopped_reason = "data_exhausted"
            break

        optimizer_gpu.zero_grad(set_to_none=True)
        if optimizer_engram is not None:
            optimizer_engram.zero_grad(engram_tables)

        step_total_loss = 0.0
        step_dpo_loss = 0.0
        step_margin = 0.0
        microbatches_done = 0

        for _ in range(grad_accum):
            if pair_cursor >= len(cached_pairs):
                break
            norm_cpu, ref_c_cpu, ref_r_cpu = cached_pairs[pair_cursor]
            pair_cursor += 1
            norm = _move_pair_to_device(norm_cpu, device=device)
            ref_c = ref_c_cpu.to(device=device)
            ref_r = ref_r_cpu.to(device=device)
            assert norm["chosen_ids"] is not None and norm["rejected_ids"] is not None

            autocast_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                if use_bf16_autocast
                else nullcontext()
            )
            with autocast_ctx:
                pi_c, z_c = _compute_sequence_logp(
                    model,
                    norm["chosen_ids"],
                    labels=norm["chosen_labels"],
                    attention_mask=norm["chosen_mask"],
                    num_loops=num_loops,
                )
                pi_r, z_r = _compute_sequence_logp(
                    model,
                    norm["rejected_ids"],
                    labels=norm["rejected_labels"],
                    attention_mask=norm["rejected_mask"],
                    num_loops=num_loops,
                )
                dpo_loss = compute_dpo_loss(pi_c, pi_r, ref_c, ref_r, beta=beta)
                total_loss = dpo_loss + 0.5 * (z_c + z_r)

            (total_loss / float(grad_accum)).backward()
            step_dpo_loss += float(dpo_loss.detach().item())
            step_total_loss += float(total_loss.detach().item())
            step_margin += float(
                (float(beta) * ((pi_c - ref_c) - (pi_r - ref_r))).detach().mean().item()
            )
            microbatches_done += 1

        if microbatches_done == 0:
            stopped_reason = "data_exhausted"
            break

        if microbatches_done != grad_accum:
            scale = float(grad_accum) / float(microbatches_done)
            for param in model.parameters():
                if param.grad is not None:
                    param.grad.mul_(scale)
            for mod in model.engram_modules():
                for queue in mod.sparse_grad_queues:
                    for q_idx, (indices, grad) in enumerate(queue):
                        queue[q_idx] = (indices, grad * scale)

        torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
        optimizer_gpu.step()
        if optimizer_engram is not None:
            optimizer_engram.step(engram_tables, lr=float(engram_lr))
        model.update_all_router_biases()

        inv_mb = 1.0 / float(microbatches_done)
        dpo_val = step_dpo_loss * inv_mb
        total_val = step_total_loss * inv_mb
        margin_val = step_margin * inv_mb
        dpo_loss_history.append(dpo_val)
        loss_history.append(total_val)
        reward_margin_history.append(margin_val)
        step += 1

        if step == start_step + 1 or step % 10 == 0 or step == total_steps:
            print(
                f"[dpo] step={step}/{total_steps} loss={total_val:.4f} "
                f"dpo={dpo_val:.4f} margin={margin_val:.4f} "
                f"dt={time.monotonic() - step_start:.1f}s",
                flush=True,
            )

        if save_every is not None and save_every > 0 and step % int(save_every) == 0:
            saved = save_atomic_checkpoint(
                output_root=out_path,
                step=step,
                model=model,
                optimizer_gpu=optimizer_gpu,
                optimizer_engram=optimizer_engram,
                trainer_state={
                    "step": step,
                    "stage": "dpo",
                    "last_loss": total_val,
                    "last_dpo_loss": dpo_val,
                    "beta": float(beta),
                    **_snapshot_rng_state(),
                },
                save_engram_master=True,
                keep_last=keep_last,
            )
            if drive_dir is not None:
                sync_checkpoint(saved, drive_dir=drive_dir)
            last_ckpt_path = str(saved)
            last_saved_step = step

    if last_saved_step != step:
        saved = save_atomic_checkpoint(
            output_root=out_path,
            step=step,
            model=model,
            optimizer_gpu=optimizer_gpu,
            optimizer_engram=optimizer_engram,
            trainer_state={
                "step": step,
                "stage": "dpo",
                "last_loss": loss_history[-1] if loss_history else None,
                "last_dpo_loss": dpo_loss_history[-1] if dpo_loss_history else None,
                "beta": float(beta),
                **_snapshot_rng_state(),
            },
            save_engram_master=True,
            keep_last=keep_last,
        )
        if drive_dir is not None:
            sync_checkpoint(saved, drive_dir=drive_dir)
        last_ckpt_path = str(saved)

    if stopped_reason != "max_wall_minutes":
        stopped_reason = "completed" if step >= total_steps else "data_exhausted"
    return {
        "step": step,
        "start_step": start_step,
        "steps_run": step - start_step,
        "resumed_from": resumed_from,
        "loss_history": loss_history,
        "dpo_loss_history": dpo_loss_history,
        "reward_margin_history": reward_margin_history,
        "final_loss": loss_history[-1] if loss_history else None,
        "checkpoint_path": last_ckpt_path,
        "stopped_reason": stopped_reason,
    }
