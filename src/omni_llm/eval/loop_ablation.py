"""Loop-count ablation benchmark measuring PPL, latency, and token throughput."""

from __future__ import annotations

import math
import time
from typing import Sequence

import torch
from torch import Tensor

from omni_llm.eval.ppl import _resolve_model_device
from omni_llm.model.modeling_omni import OmniCausalLMOutput, OmniForCausalLM


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and torch.mps.is_available():
        torch.mps.synchronize()


def _prepare_batches(
    eval_batches: Sequence[Tensor],
    device: torch.device,
) -> tuple[list[Tensor], list[int], int]:
    prepared: list[Tensor] = []
    target_counts: list[int] = []
    total_input_tokens = 0
    for raw_batch in eval_batches:
        if raw_batch.dim() == 1:
            batch = raw_batch.unsqueeze(0)
        elif raw_batch.dim() == 2:
            batch = raw_batch
        else:
            raise ValueError(
                f"Expected 1D or 2D token batch tensor, got shape {tuple(raw_batch.shape)}"
            )
        seq_len = int(batch.shape[1])
        if seq_len < 2:
            raise ValueError(
                f"Each token batch must have seq_len >= 2, got shape {tuple(batch.shape)}"
            )
        prepared.append(batch.to(device=device, dtype=torch.long))
        target_counts.append(int(batch.shape[0] * (seq_len - 1)))
        total_input_tokens += int(batch.numel())
    return prepared, target_counts, total_input_tokens


def run_loop_ablation(
    model: OmniForCausalLM,
    eval_batches: Sequence[Tensor],
    loop_counts: tuple[int, ...] = (1, 2, 3),
) -> dict[int, dict[str, float]]:
    """Evaluate perplexity, wall-clock latency (ms), and throughput (tokens/s) per loop count.

    Pre-transfers batches onto the model device, runs one untimed warmup forward pass per
    loop count, times only the forward passes with no per-batch ``.item()`` host syncs,
    and restores ``model.training`` once in ``finally``.
    """
    if not eval_batches:
        raise ValueError("eval_batches must be non-empty")
    if not loop_counts:
        raise ValueError("loop_counts must be non-empty")

    device = _resolve_model_device(model, eval_batches[0].device)
    was_training = model.training
    model.eval()
    try:
        prepared_batches, target_counts, total_input_tokens = _prepare_batches(
            eval_batches, device
        )
        total_target_tokens = sum(target_counts)
        results: dict[int, dict[str, float]] = {}

        with torch.no_grad():
            for loop_count in loop_counts:
                k = int(loop_count)
                # One untimed warmup pass per loop count to avoid cold-start distortion.
                _ = model(
                    input_ids=prepared_batches[0],
                    labels=prepared_batches[0],
                    num_loops=k,
                )

                batch_losses: list[Tensor] = []
                _sync_device(device)
                t0 = time.perf_counter()
                for batch in prepared_batches:
                    out = model(input_ids=batch, labels=batch, num_loops=k)
                    if not isinstance(out, OmniCausalLMOutput):
                        raise TypeError(
                            f"Expected OmniCausalLMOutput from model.forward, got {type(out).__name__}"
                        )
                    if out.lm_loss is None:
                        raise RuntimeError("Model forward pass did not return lm_loss")
                    batch_losses.append(out.lm_loss.detach())
                _sync_device(device)
                elapsed_s = max(time.perf_counter() - t0, 1e-12)

                # Host sync (.item()) happens strictly outside the timing window.
                total_nll = 0.0
                for loss_t, n_target in zip(batch_losses, target_counts):
                    total_nll += float(loss_t.item()) * n_target
                mean_loss = total_nll / total_target_tokens
                ppl = (
                    float("inf")
                    if (not math.isfinite(mean_loss) or mean_loss > 709.0)
                    else math.exp(mean_loss)
                )

                results[k] = {
                    "ppl": float(ppl),
                    "latency_ms": float(elapsed_s * 1000.0),
                    "tokens_per_sec": float(total_input_tokens) / elapsed_s,
                }
        return results
    finally:
        model.train(was_training)


__all__ = ["run_loop_ablation"]
