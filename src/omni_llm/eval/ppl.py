"""Perplexity computation helper for OmniForCausalLM."""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor

from omni_llm.model.modeling_omni import OmniCausalLMOutput, OmniForCausalLM


def _resolve_model_device(model: OmniForCausalLM, fallback: torch.device) -> torch.device:
    for param in model.parameters():
        return param.device
    for buf in model.buffers():
        return buf.device
    return fallback


def compute_perplexity(
    model: OmniForCausalLM,
    token_batches: Sequence[Tensor],
    num_loops: int | None = None,
) -> float:
    """Compute exact token-weighted language-modeling perplexity ``exp(mean_lm_loss)``.

    Uses ``output.lm_loss`` (excluding MoE auxiliary z-loss) with shifted causal labels
    and restores ``model.training`` cleanly on exit or error.
    """
    if not token_batches:
        raise ValueError("token_batches must be non-empty")

    was_training = model.training
    model.eval()
    try:
        total_nll = 0.0
        total_tokens = 0

        with torch.no_grad():
            for raw_batch in token_batches:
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

                device = _resolve_model_device(model, batch.device)
                input_ids = batch.to(device=device, dtype=torch.long)

                out = model(
                    input_ids=input_ids,
                    labels=input_ids,
                    num_loops=num_loops,
                )
                if isinstance(out, OmniCausalLMOutput):
                    lm_loss = out.lm_loss
                else:
                    raise TypeError(
                        f"Expected OmniCausalLMOutput from model.forward, got {type(out).__name__}"
                    )
                if lm_loss is None:
                    raise RuntimeError("Model forward pass did not return lm_loss")

                n_tokens = int(input_ids.shape[0] * (seq_len - 1))
                total_nll += float(lm_loss.item()) * n_tokens
                total_tokens += n_tokens

        if total_tokens <= 0:
            raise ValueError("No shifted target tokens were available to compute perplexity")

        mean_loss = total_nll / total_tokens
        if not math.isfinite(mean_loss) or mean_loss > 709.0:
            return float("inf")
        return math.exp(mean_loss)
    finally:
        model.train(was_training)


__all__ = ["compute_perplexity"]
