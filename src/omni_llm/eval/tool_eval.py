"""Decoupled tool-calling, MCP skill-routing, and abstention compliance evaluator."""

from __future__ import annotations

from typing import Any, Callable, Sequence

from omni_llm.training.verifiers import verify_tool_reward

_METRIC_KEYS: tuple[str, ...] = (
    "json_valid_rate",
    "name_match_rate",
    "args_valid_rate",
    "abstention_rate",
    "skill_route_rate",
)


def _is_skill_route_example(example: dict[str, Any]) -> bool:
    if bool(example.get("is_skill_route")):
        return True
    if example.get("augmentation") == "skill_route":
        return True
    if example.get("skill_name"):
        return True
    for call in example.get("expected_calls") or []:
        if isinstance(call, dict):
            fn = call.get("function")
            name = fn.get("name") if isinstance(fn, dict) else call.get("name")
            if isinstance(name, str) and name.strip() == "read_skill":
                return True
    return False


def _safe_rate(passed: int, total: int) -> float:
    return float(passed) / float(total) if total > 0 else 0.0


def evaluate_tool_compliance(
    examples: Sequence[dict[str, Any]],
    generate_fn: Callable[[dict[str, Any]], str],
) -> dict[str, float]:
    """Evaluate tool/MCP compliance using ``verify_tool_reward`` and a decoupled generator.

    Rate denominators:
    - ``json_valid_rate``: fraction of all examples with valid tool-call JSON/tag structure
      (clean abstentions count as valid).
    - ``name_match_rate``: fraction of non-abstention examples matching expected tool names.
    - ``args_valid_rate``: fraction of non-abstention examples satisfying tool arg schemas.
    - ``abstention_rate``: fraction of ``should_abstain=True`` examples that abstained cleanly.
    - ``skill_route_rate``: fraction of skill-routing examples passing JSON, name, and arg checks.

    Any slice with zero matching examples reports ``0.0``.
    """
    if not examples:
        return {key: 0.0 for key in _METRIC_KEYS}

    total_count = 0
    json_valid_count = 0

    call_total = 0
    name_match_count = 0
    args_valid_count = 0

    abstain_total = 0
    abstain_ok_count = 0

    skill_total = 0
    skill_ok_count = 0

    for example in examples:
        completion = generate_fn(example)
        tools = example.get("tools") or []
        expected_calls = example.get("expected_calls") or []
        should_abstain = bool(example.get("should_abstain", False))
        is_skill = _is_skill_route_example(example)

        result = verify_tool_reward(
            completion=completion,
            tools=tools,
            expected_calls=expected_calls,
            should_abstain=should_abstain,
        )

        total_count += 1
        if bool(result["json_valid"]):
            json_valid_count += 1

        if should_abstain:
            abstain_total += 1
            if bool(result["abstained_correctly"]):
                abstain_ok_count += 1
        else:
            call_total += 1
            if bool(result["name_match"]):
                name_match_count += 1
            if bool(result["args_valid"]):
                args_valid_count += 1

        if is_skill:
            skill_total += 1
            if should_abstain:
                if bool(result["abstained_correctly"]):
                    skill_ok_count += 1
            elif (
                bool(result["json_valid"])
                and bool(result["name_match"])
                and bool(result["args_valid"])
            ):
                skill_ok_count += 1

    return {
        "json_valid_rate": _safe_rate(json_valid_count, total_count),
        "name_match_rate": _safe_rate(name_match_count, call_total),
        "args_valid_rate": _safe_rate(args_valid_count, call_total),
        "abstention_rate": _safe_rate(abstain_ok_count, abstain_total),
        "skill_route_rate": _safe_rate(skill_ok_count, skill_total),
    }


__all__ = ["evaluate_tool_compliance"]
