"""Automated release gates for base and instruct Omni-LLM checkpoints."""

from __future__ import annotations

import math
from dataclasses import dataclass

BASE_SEED_PPL_MULTIPLIER = 1.25

INSTRUCT_THRESHOLDS: dict[str, float] = {
    "json_valid_rate": 0.90,
    "name_match_rate": 0.85,
    "args_valid_rate": 0.80,
    "abstention_rate": 0.75,
}


@dataclass
class GateReport:
    """Structured result of a base or instruct release gate evaluation."""

    passed: bool
    failures: list[str]
    metrics: dict[str, float]


def check_base_gate(
    metrics: dict[str, float],
    seed_ppl: float,
    step0_ppl: float,
) -> GateReport:
    """Enforce base-model release gates on perplexity.

    Requires:
    - ``ppl_3x <= ppl_1x``
    - ``ppl_3x <= 1.25 * seed_ppl``
    - ``ppl_3x < step0_ppl``
    """
    failures: list[str] = []
    report_metrics: dict[str, float] = {k: float(v) for k, v in metrics.items()}
    seed_ppl_f = float(seed_ppl)
    step0_ppl_f = float(step0_ppl)
    report_metrics["seed_ppl"] = seed_ppl_f
    report_metrics["step0_ppl"] = step0_ppl_f

    for key in ("ppl_1x", "ppl_3x"):
        if key not in metrics:
            failures.append(f"missing required metric '{key}'")
        elif not math.isfinite(float(metrics[key])):
            failures.append(f"{key} ({metrics[key]}) must be finite")

    if not math.isfinite(seed_ppl_f):
        failures.append(f"seed_ppl ({seed_ppl_f}) must be finite")
    if not math.isfinite(step0_ppl_f):
        failures.append(f"step0_ppl ({step0_ppl_f}) must be finite")

    if not failures:
        ppl_1x = float(metrics["ppl_1x"])
        ppl_3x = float(metrics["ppl_3x"])
        max_seed_ppl = BASE_SEED_PPL_MULTIPLIER * seed_ppl_f

        if ppl_3x > ppl_1x:
            failures.append(
                f"ppl_3x ({ppl_3x:.4f}) > ppl_1x ({ppl_1x:.4f}): 3-loop must not regress vs 1-loop"
            )
        if ppl_3x > max_seed_ppl:
            failures.append(
                f"ppl_3x ({ppl_3x:.4f}) > {BASE_SEED_PPL_MULTIPLIER:.2f} * seed_ppl ({max_seed_ppl:.4f})"
            )
        if not (ppl_3x < step0_ppl_f):
            failures.append(
                f"ppl_3x ({ppl_3x:.4f}) >= step0_ppl ({step0_ppl_f:.4f}): must strictly improve over step 0"
            )

    return GateReport(
        passed=(len(failures) == 0),
        failures=failures,
        metrics=report_metrics,
    )


def check_instruct_gate(tool_metrics: dict[str, float]) -> GateReport:
    """Enforce instruct-model tool-compliance release gates.

    Requires:
    - ``json_valid_rate >= 0.90``
    - ``name_match_rate >= 0.85``
    - ``args_valid_rate >= 0.80``
    - ``abstention_rate >= 0.75``
    """
    failures: list[str] = []
    report_metrics: dict[str, float] = {k: float(v) for k, v in tool_metrics.items()}

    for metric_name, threshold in INSTRUCT_THRESHOLDS.items():
        if metric_name not in tool_metrics:
            failures.append(
                f"missing required metric '{metric_name}' (threshold >= {threshold:.2f})"
            )
            continue
        value = float(tool_metrics[metric_name])
        if not math.isfinite(value) or value < threshold:
            failures.append(f"{metric_name} ({value:.4f}) < threshold ({threshold:.2f})")

    return GateReport(
        passed=(len(failures) == 0),
        failures=failures,
        metrics=report_metrics,
    )


__all__ = [
    "BASE_SEED_PPL_MULTIPLIER",
    "INSTRUCT_THRESHOLDS",
    "GateReport",
    "check_base_gate",
    "check_instruct_gate",
]
