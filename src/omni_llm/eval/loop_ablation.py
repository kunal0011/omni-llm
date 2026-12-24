"""Loop-count ablation benchmark measuring PPL, latency, and token throughput."""

from __future__ import annotations

import time
from typing import Sequence

import torch
from torch import Tensor

from omni_llm.eval.ppl import _resolve_model_device, compute_perplexity
from omni_llm.model.modeling_omni import OmniForCausalLM


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and torch.mps.is_available():
        torch.mps.synchronize()


def run_loop_ablation(
    model: OmniForCausalLM,
    eval_batches: Sequence[Tensor],
    loop_counts: tuple[int, ...] = (1, 2, 3),
) -> dict[int, dict[str, float]]:
    """Evaluate perplexity, wall-clock latency (ms), and throughput (tokens/s) per loop count.

    Restores ``model.training`` cleanly on exit or error.
    """
    if not eval_batches:
        raise ValueError("eval_batches must be non-empty")
    if not loop_counts:
        raise ValueError("loop_counts must be non-empty")

    total_tokens = 0
    for batch in eval_batches:
        if batch.dim() == 1:
            total_tokens += int(batch.shape[0])
        elif batch.dim() == 2:
            total_tokens += int(batch.numel())
        else:
            raise ValueError(
                f"Expected 1D or 2D token batch tensor, got shape {tuple(batch.shape)}"
            )

    device = _resolve_model_device(model, eval_batches[0].device)
    was_training = model.training
    model.eval()
    try:
        results: dict[int, dict[str, float]] = {}
        for loop_count in loop_counts:
            k = int(loop_count)
            _sync_device(device)
            t0 = time.perf_counter()
            ppl = compute_perplexity(model, eval_batches, num_loops=k)
            _sync_device(device)
            elapsed_s = max(time.perf_counter() - t0, 1e-12)
            results[k] = {
                "ppl": float(ppl),
                "latency_ms": float(elapsed_s * 1000.0),
                "tokens_per_sec": float(total_tokens) / elapsed_s,
            }
        return results
    finally:
        model.train(was_training)


__all__ = ["run_loop_ablation"]
