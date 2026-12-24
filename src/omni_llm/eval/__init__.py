"""Evaluation harness and automated release gates for Omni-LLM."""

from omni_llm.eval.gates import (
    BASE_SEED_PPL_MULTIPLIER,
    INSTRUCT_THRESHOLDS,
    GateReport,
    check_base_gate,
    check_instruct_gate,
)
from omni_llm.eval.loop_ablation import run_loop_ablation
from omni_llm.eval.ppl import compute_perplexity
from omni_llm.eval.tool_eval import evaluate_tool_compliance

__all__ = [
    "BASE_SEED_PPL_MULTIPLIER",
    "INSTRUCT_THRESHOLDS",
    "GateReport",
    "check_base_gate",
    "check_instruct_gate",
    "compute_perplexity",
    "evaluate_tool_compliance",
    "run_loop_ablation",
]
