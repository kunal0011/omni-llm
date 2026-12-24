"""Stage 3a Direct Preference Optimization (DPO) trainer with precomputed ref logprobs."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from omni_llm.model.modeling_omni import OmniCausalLMOutput, OmniForCausalLM
from omni_llm.training.checkpoint import save_atomic_checkpoint, sync_checkpoint
from omni_llm.training.optim import build_gpu_optimizer
from omni_llm.training.pretrain import _build_engram_optimizer, _get_model_device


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
    num_loops: int | None = None,
    engram_lr: float = 1e-4,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    save_every: int | None = None,
    keep_last: int = 2,
    max_wall_minutes: float | None = None,
    drive_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Stage 3a DPO using precomputed CPU-cached reference logprobs (no second model copy)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    device = _get_model_device(model)
    total_steps = int(max_steps)

    # Collect up to max_steps pairs and precompute frozen reference logprobs under no_grad.
    # Keep all cached pair tensors and reference logprobs on CPU to preserve VRAM.
    raw_pairs: list[dict[str, Any]] = []
    iterator = iter(pairs_iter)
    for _ in range(max(0, total_steps)):
        try:
            raw_pairs.append(next(iterator))
        except StopIteration:
            break

    cached_pairs: list[tuple[dict[str, Tensor | None], Tensor, Tensor]] = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for raw in raw_pairs:
                norm_cpu = _normalize_pair(raw, device=torch.device("cpu"))
                norm_dev = _move_pair_to_device(norm_cpu, device=device)
                assert norm_dev["chosen_ids"] is not None and norm_dev["rejected_ids"] is not None
                ref_c, _ = _compute_sequence_logp(
                    model,
                    norm_dev["chosen_ids"],
                    labels=norm_dev["chosen_labels"],
                    attention_mask=norm_dev["chosen_mask"],
                    num_loops=num_loops,
                )
                ref_r, _ = _compute_sequence_logp(
                    model,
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
        if was_training:
            model.train()

    optimizer_gpu = build_gpu_optimizer(model=model, lr=float(lr), weight_decay=float(weight_decay))
    engram_tables, optimizer_engram = _build_engram_optimizer(model)

    loss_history: list[float] = []
    dpo_loss_history: list[float] = []
    reward_margin_history: list[float] = []
    last_ckpt_path: str | None = None
    last_saved_step: int | None = None
    stopped_reason = "completed"
    wall_start = time.monotonic()
    step = 0

    model.train()
    for norm_cpu, ref_c_cpu, ref_r_cpu in cached_pairs:
        if (
            max_wall_minutes is not None
            and (time.monotonic() - wall_start) >= float(max_wall_minutes) * 60.0
        ):
            stopped_reason = "max_wall_minutes"
            break
        norm = _move_pair_to_device(norm_cpu, device=device)
        ref_c = ref_c_cpu.to(device=device)
        ref_r = ref_r_cpu.to(device=device)
        assert norm["chosen_ids"] is not None and norm["rejected_ids"] is not None
        optimizer_gpu.zero_grad(set_to_none=True)
        if optimizer_engram is not None:
            optimizer_engram.zero_grad(engram_tables)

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

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
        optimizer_gpu.step()
        if optimizer_engram is not None:
            optimizer_engram.step(engram_tables, lr=float(engram_lr))
        model.update_all_router_biases()

        dpo_val = float(dpo_loss.detach().item())
        total_val = float(total_loss.detach().item())
        margin_val = float((float(beta) * ((pi_c - ref_c) - (pi_r - ref_r))).detach().mean().item())
        dpo_loss_history.append(dpo_val)
        loss_history.append(total_val)
        reward_margin_history.append(margin_val)
        step += 1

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
        "steps_run": step,
        "loss_history": loss_history,
        "dpo_loss_history": dpo_loss_history,
        "reward_margin_history": reward_margin_history,
        "final_loss": loss_history[-1] if loss_history else None,
        "checkpoint_path": last_ckpt_path,
        "stopped_reason": stopped_reason,
    }
