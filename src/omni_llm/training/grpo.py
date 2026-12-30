"""Stage 3b Verifiable GRPO trainer for math and tool/MCP rollouts."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext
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
from omni_llm.training.verifiers import verify_math_reward, verify_tool_reward


def compute_group_advantages(rewards: Tensor | list[float], eps: float = 1e-6) -> Tensor:
    """Compute group-normalized advantages: ``(r - mean) / (std + eps)``."""
    r = rewards.float() if isinstance(rewards, Tensor) else torch.tensor(rewards, dtype=torch.float32)
    if r.numel() == 0:
        return r
    mean = r.mean()
    std = r.std(unbiased=False)
    return (r - mean) / (std + float(eps))


def _decode_completion(
    token_ids: list[int],
    prompt: dict[str, Any],
    fallback_tokenizer: Any,
) -> str:
    decode_fn = prompt.get("decode_fn")
    if callable(decode_fn):
        return str(decode_fn(token_ids))
    tok = prompt.get("tokenizer", fallback_tokenizer)
    if tok is not None and hasattr(tok, "decode"):
        try:
            return str(tok.decode(token_ids, skip_special_tokens=True))
        except TypeError:
            return str(tok.decode(token_ids))
    return " ".join(str(tid) for tid in token_ids)


def _score_completion(completion_text: str, prompt: dict[str, Any]) -> float:
    reward_fn = prompt.get("reward_fn")
    if callable(reward_fn):
        return float(reward_fn(completion_text, prompt))
    task = str(prompt.get("task", "")).lower()
    if task == "math" or (not task and "gold_answer" in prompt):
        return verify_math_reward(completion_text, str(prompt.get("gold_answer", "")))
    if task == "tool" or (
        not task
        and ("tools" in prompt or "expected_calls" in prompt or "should_abstain" in prompt)
    ):
        result = verify_tool_reward(
            completion=completion_text,
            tools=prompt.get("tools") or [],
            expected_calls=prompt.get("expected_calls") or [],
            should_abstain=bool(prompt.get("should_abstain", False)),
        )
        return float(result["reward"])
    raise ValueError(
        "GRPO prompt must specify task='math'/'tool' (with gold_answer or tools/expected_calls) "
        "or a custom 'reward_fn'."
    )


def _completion_token_logps(
    model: OmniForCausalLM,
    sequences: Tensor,
    prompt_len: int,
    num_loops: int,
) -> tuple[Tensor, Tensor]:
    """Return ``(token_logps[G, R], aux_z_loss)`` for generated response tokens."""
    outputs: OmniCausalLMOutput = model(input_ids=sequences, num_loops=num_loops)
    assert outputs.logits is not None
    start = max(0, prompt_len - 1)
    # Logits at [prompt_len - 1 : seq_len - 1] predict tokens [prompt_len : seq_len].
    resp_logits = outputs.logits[:, start:-1, :].float()
    resp_targets = sequences[:, prompt_len:]
    log_probs = F.log_softmax(resp_logits, dim=-1)
    token_logp = log_probs.gather(-1, resp_targets.unsqueeze(-1)).squeeze(-1)
    z_loss = (
        outputs.aux_z_loss.float()
        if outputs.aux_z_loss is not None
        else token_logp.new_zeros(())
    )
    return token_logp, z_loss


def run_grpo(
    model: OmniForCausalLM,
    prompts_iter: Iterable[dict[str, Any]],
    output_dir: Path,
    max_steps: int,
    group_size: int = 4,
    kl_coef: float = 0.02,
    num_loops: int = 2,
    max_new_tokens: int = 64,
    *,
    ref_model: OmniForCausalLM | None = None,
    lr: float = 1e-6,
    engram_lr: float = 1e-4,
    weight_decay: float = 0.01,
    clip_eps: float = 0.2,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_grad_norm: float = 1.0,
    grad_accum_steps: int = 1,
    use_8bit: bool = False,
    gradient_checkpointing: bool = False,
    dtype: str = "bfloat16",
    save_every: int | None = None,
    keep_last: int = 2,
    tokenizer: Any = None,
    max_wall_minutes: float | None = None,
    drive_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Stage 3b verifiable GRPO with deterministic math and tool/MCP rewards.

    When ``ref_model`` is provided, KL regularization is computed against the frozen
    ``ref_model`` under ``torch.no_grad()`` so drift is actively penalized across steps.
    When ``ref_model`` is ``None``, the trainer stays single-model (anchoring to the
    pre-update rollout policy); in that mode ``kl_coef`` only produces a nonzero KL
    value/gradient when ``inner_epochs > 1`` (not with a single gradient step per rollout).
    """
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    if max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")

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

    start_step = 0
    resumed_from: str | None = None
    last_saved_step: int | None = None
    last_ckpt_path: str | None = None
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
        last_ckpt_path = resumed_from
        _restore_rng_state(loaded_state)

    use_bf16_autocast = device.type == "cuda" and str(dtype).lower() in {"bf16", "bfloat16"}
    loss_history: list[float] = []
    reward_history: list[float] = []
    kl_history: list[float] = []
    stopped_reason = "completed"

    prompt_iter = iter(prompts_iter)
    if start_step > 0 and start_step < total_steps:
        for _ in range(start_step * grad_accum):
            try:
                next(prompt_iter)
            except StopIteration:
                break

    step = start_step
    while step < total_steps:
        step_start = time.monotonic()
        if (
            max_wall_minutes is not None
            and (time.monotonic() - wall_start) >= float(max_wall_minutes) * 60.0
        ):
            stopped_reason = "max_wall_minutes"
            break

        optimizer_gpu.zero_grad(set_to_none=True)
        if optimizer_engram is not None:
            optimizer_engram.zero_grad(engram_tables)

        step_loss = 0.0
        step_reward = 0.0
        step_kl = 0.0
        microbatches_done = 0

        for _ in range(grad_accum):
            try:
                prompt = next(prompt_iter)
            except StopIteration:
                stopped_reason = "data_exhausted"
                break

            if "input_ids" not in prompt:
                raise KeyError("GRPO prompt must contain 'input_ids'")
            prompt_ids = prompt["input_ids"]
            if not isinstance(prompt_ids, Tensor):
                prompt_ids = torch.tensor(prompt_ids, dtype=torch.long)
            if prompt_ids.ndim == 2:
                prompt_ids = prompt_ids[0]
            prompt_ids = prompt_ids.to(device=device, dtype=torch.long)
            prompt_len = int(prompt_ids.numel())
            if prompt_len <= 0:
                raise ValueError("GRPO prompt 'input_ids' must be non-empty")
            batch_prompts = prompt_ids.unsqueeze(0).expand(int(group_size), -1).contiguous()

            tok = prompt.get("tokenizer", tokenizer)
            eos_token_id = prompt.get("eos_token_id", getattr(tok, "eos_token_id", None))

            # Rollout generation and pre-update/reference logprobs under no_grad.
            model.eval()
            with torch.no_grad():
                rollout_ctx = (
                    torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                    if use_bf16_autocast
                    else nullcontext()
                )
                with rollout_ctx:
                    sequences = model.generate_tokens(
                        input_ids=batch_prompts,
                        max_new_tokens=int(max_new_tokens),
                        num_loops=int(num_loops),
                        temperature=float(temperature),
                        top_p=float(top_p),
                        eos_token_id=eos_token_id,
                    )
                    gen_len = int(sequences.shape[1]) - prompt_len
                    if gen_len <= 0:
                        continue
                    old_token_logp, _ = _completion_token_logps(
                        model, sequences, prompt_len=prompt_len, num_loops=int(num_loops)
                    )
                old_token_logp = old_token_logp.detach()
                if ref_model is not None:
                    ref_was_training = ref_model.training
                    ref_device = _get_model_device(ref_model)
                    ref_use_bf16 = ref_device.type == "cuda" and str(dtype).lower() in {
                        "bf16",
                        "bfloat16",
                    }
                    ref_model.eval()
                    try:
                        ref_ctx = (
                            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                            if ref_use_bf16
                            else nullcontext()
                        )
                        with ref_ctx:
                            ref_token_logp, _ = _completion_token_logps(
                                ref_model,
                                sequences.to(device=ref_device),
                                prompt_len=prompt_len,
                                num_loops=int(num_loops),
                            )
                        ref_token_logp = ref_token_logp.detach().to(device=device)
                    finally:
                        if ref_was_training:
                            ref_model.train()
                else:
                    ref_token_logp = old_token_logp

            # Score rollouts with deterministic math / tool verifiers (truncate at first EOS).
            eos_int = int(eos_token_id) if eos_token_id is not None else None
            rewards_list: list[float] = []
            for g in range(int(group_size)):
                gen_ids = sequences[g, prompt_len:].detach().cpu().tolist()
                if eos_int is not None and eos_int in gen_ids:
                    gen_ids = gen_ids[: gen_ids.index(eos_int)]
                text = _decode_completion(gen_ids, prompt=prompt, fallback_tokenizer=tokenizer)
                rewards_list.append(_score_completion(text, prompt))

            rewards = torch.tensor(rewards_list, device=device, dtype=torch.float32)
            advantages = compute_group_advantages(rewards).unsqueeze(-1)  # [G, 1]

            # Build response mask up to and including the first EOS token if eos_token_id is set.
            if eos_int is not None:
                resp_ids = sequences[:, prompt_len:]
                is_eos = resp_ids.eq(eos_int)
                cumsum_eos = is_eos.cumsum(dim=-1)
                resp_mask = (cumsum_eos - is_eos.to(cumsum_eos.dtype)).eq(0).float()
            else:
                resp_mask = torch.ones((int(group_size), gen_len), device=device, dtype=torch.float32)

            # Policy update microbatch with clipped surrogate objective + k3 KL penalty.
            model.train()
            autocast_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                if use_bf16_autocast
                else nullcontext()
            )
            with autocast_ctx:
                new_token_logp, z_loss = _completion_token_logps(
                    model, sequences, prompt_len=prompt_len, num_loops=int(num_loops)
                )
                log_ratio = (new_token_logp - old_token_logp).clamp(-20.0, 20.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps)) * advantages
                pg_loss = -torch.minimum(surr1, surr2)

                kl_diff = (ref_token_logp - new_token_logp).clamp(-20.0, 20.0)
                kl = torch.exp(kl_diff) - kl_diff - 1.0

                token_denom = resp_mask.sum().clamp_min(1.0)
                grpo_loss = ((pg_loss + float(kl_coef) * kl) * resp_mask).sum() / token_denom
                mean_kl = (kl * resp_mask).sum() / token_denom
                total_loss = grpo_loss + z_loss

            (total_loss / float(grad_accum)).backward()
            step_loss += float(total_loss.detach().item())
            step_reward += float(rewards.mean().item())
            step_kl += float(mean_kl.detach().item())
            microbatches_done += 1

        if microbatches_done == 0:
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
        loss_val = step_loss * inv_mb
        mean_reward = step_reward * inv_mb
        kl_val = step_kl * inv_mb
        loss_history.append(loss_val)
        reward_history.append(mean_reward)
        kl_history.append(kl_val)
        step += 1

        if step == start_step + 1 or step % 5 == 0 or step == total_steps:
            print(
                f"[grpo] step={step}/{total_steps} loops={int(num_loops)} loss={loss_val:.4f} "
                f"reward={mean_reward:.4f} kl={kl_val:.4f} "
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
                    "stage": "grpo",
                    "last_loss": loss_val,
                    "last_reward": mean_reward,
                    "last_kl": kl_val,
                    "group_size": int(group_size),
                    "kl_coef": float(kl_coef),
                    "num_loops": int(num_loops),
                    **_snapshot_rng_state(),
                },
                save_engram_master=True,
                keep_last=keep_last,
            )
            if drive_dir is not None:
                sync_checkpoint(saved, drive_dir=drive_dir)
            last_ckpt_path = str(saved)
            last_saved_step = step

        if stopped_reason == "data_exhausted":
            break

    if last_saved_step != step:
        saved = save_atomic_checkpoint(
            output_root=out_path,
            step=step,
            model=model,
            optimizer_gpu=optimizer_gpu,
            optimizer_engram=optimizer_engram,
            trainer_state={
                "step": step,
                "stage": "grpo",
                "last_loss": loss_history[-1] if loss_history else None,
                "last_reward": reward_history[-1] if reward_history else None,
                "last_kl": kl_history[-1] if kl_history else None,
                "group_size": int(group_size),
                "kl_coef": float(kl_coef),
                "num_loops": int(num_loops),
                **_snapshot_rng_state(),
            },
            save_engram_master=True,
            keep_last=keep_last,
        )
        if drive_dir is not None:
            sync_checkpoint(saved, drive_dir=drive_dir)
        last_ckpt_path = str(saved)

    return {
        "step": step,
        "start_step": start_step,
        "steps_run": step - start_step,
        "resumed_from": resumed_from,
        "loss_history": loss_history,
        "reward_history": reward_history,
        "kl_history": kl_history,
        "final_loss": loss_history[-1] if loss_history else None,
        "checkpoint_path": last_ckpt_path,
        "stopped_reason": stopped_reason,
        "num_loops": int(num_loops),
        "group_size": int(group_size),
    }
