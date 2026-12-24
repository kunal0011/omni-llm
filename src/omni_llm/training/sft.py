"""Stage 2 supervised fine-tuning (SFT) trainer with assistant-only loss masking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from omni_llm.model.modeling_omni import OmniForCausalLM
from omni_llm.training.pretrain import _resolve_cfg, _run_training_loop


def run_sft(
    model: OmniForCausalLM,
    train_iter: Any,
    config: dict[str, Any],
    output_dir: Path,
    max_steps: int,
    max_wall_minutes: float | None = None,
) -> dict[str, Any]:
    """Run Stage 2 SFT on ``-100``-masked prompt labels using ``outputs.loss`` directly."""
    num_loops = int(_resolve_cfg(config, "num_loops", model.config.default_num_loops))
    return _run_training_loop(
        model=model,
        train_iter=train_iter,
        config=config,
        output_dir=output_dir,
        max_steps=max_steps,
        stage="sft",
        default_lr=2.0e-5,
        default_engram_lr=1.0e-3,
        default_weight_decay=0.05,
        default_warmup_ratio=0.05,
        require_labels=True,
        loop_fn=lambda _step, _total: num_loops,
        max_wall_minutes=max_wall_minutes,
        smoke_benchmark=False,
    )
