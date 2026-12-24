"""Fast preflight validator for streaming dataset reachability, columns, and tool schemas."""

from __future__ import annotations

import concurrent.futures
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from omni_llm.data.mcp_augment import _extract_tool_meta, normalize_tool_record
from omni_llm.data.streaming import (
    DatasetSourceSpec,
    get_stage_specs,
    load_hf_stream,
    retry_with_backoff,
)


@dataclass
class PreflightResult:
    """Validation outcome for a single dataset source."""

    dataset: str
    config: str | None
    split: str
    stage: str
    ok: bool
    samples_checked: int
    errors: list[str] = field(default_factory=list)
    attempts: int = 1


def _is_non_empty_str(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


def _is_non_empty_messages(val: Any) -> bool:
    if not isinstance(val, list) or not val:
        return False
    for msg in val:
        if not isinstance(msg, dict):
            return False
        if _is_non_empty_str(msg.get("content")) or bool(msg.get("tool_calls")):
            return True
    return False


def _is_non_empty_pref(val: Any) -> bool:
    if isinstance(val, str):
        return bool(val.strip())
    return _is_non_empty_messages(val)


def _validate_tool_schemas(tools: Any, row_idx: int) -> list[str]:
    errors: list[str] = []
    if not isinstance(tools, list):
        return [f"row {row_idx}: normalized tools field is not a list"]
    for t_idx, tool in enumerate(tools):
        if not isinstance(tool, dict):
            errors.append(f"row {row_idx} tool {t_idx}: schema must be a dict")
            continue
        name, _, schema = _extract_tool_meta(tool)
        if not name:
            errors.append(f"row {row_idx} tool {t_idx}: missing tool name")
        if not isinstance(schema, dict):
            errors.append(f"row {row_idx} tool {t_idx}: parameters/inputSchema must be a dict")
    return errors


def _validate_row(spec: DatasetSourceSpec, row: Any, row_idx: int) -> list[str]:
    """Validate a single sampled row against the expected schema for its dataset/stage."""
    if not isinstance(row, dict):
        return [f"row {row_idx}: expected dict, got {type(row).__name__}"]

    errors: list[str] = []

    if spec.is_tool:
        low = spec.name.lower()
        if "glaive" in low:
            if "system" not in row:
                errors.append(f"row {row_idx}: missing required column 'system'")
            if "chat" not in row:
                errors.append(f"row {row_idx}: missing required column 'chat'")
            elif not _is_non_empty_str(row.get("chat")):
                errors.append(f"row {row_idx}: column 'chat' is empty")
        else:
            if "conversations" not in row and "messages" not in row:
                errors.append(f"row {row_idx}: missing required column 'conversations' (or 'messages')")

        if not errors:
            try:
                normalized = normalize_tool_record(spec.name, row)
            except Exception as exc:
                errors.append(f"row {row_idx}: tool normalization failed ({type(exc).__name__}: {exc})")
                return errors
            if normalized is None:
                errors.append(f"row {row_idx}: tool record failed schema normalization (returned None)")
            else:
                if not _is_non_empty_messages(normalized.get("messages")):
                    errors.append(f"row {row_idx}: normalized tool messages are empty")
                errors.extend(_validate_tool_schemas(normalized.get("tools", []), row_idx))
        return errors

    if spec.stage == "pretrain":
        col = spec.column
        if col not in row:
            errors.append(f"row {row_idx}: missing required column '{col}'")
        elif not _is_non_empty_str(row.get(col)):
            errors.append(f"row {row_idx}: column '{col}' is empty")
        return errors

    if spec.stage == "sft":
        col = spec.column
        if col not in row:
            errors.append(f"row {row_idx}: missing required column '{col}'")
        elif not _is_non_empty_messages(row.get(col)):
            errors.append(f"row {row_idx}: column '{col}' has empty messages")
        return errors

    if spec.stage == "dpo":
        for req_col in ("chosen", "rejected"):
            if req_col not in row:
                errors.append(f"row {row_idx}: missing required column '{req_col}'")
            elif not _is_non_empty_pref(row.get(req_col)):
                errors.append(f"row {row_idx}: column '{req_col}' is empty")
        return errors

    if spec.stage == "grpo":
        low = spec.name.lower()
        if "gsm8k" in low:
            required = ("question", "answer")
        elif "numina" in low:
            required = ("problem", "solution")
        else:
            required = (spec.column,)
        for req_col in required:
            if req_col not in row:
                errors.append(f"row {row_idx}: missing required column '{req_col}'")
            elif not _is_non_empty_str(row.get(req_col)):
                errors.append(f"row {row_idx}: column '{req_col}' is empty")
        return errors

    if spec.column not in row:
        errors.append(f"row {row_idx}: missing required column '{spec.column}'")
    return errors


def _fetch_samples_with_timeout(
    spec: DatasetSourceSpec,
    samples: int,
    timeout: int,
    loader_fn: Callable[[DatasetSourceSpec], Iterable[dict[str, Any]]] | None,
) -> list[dict[str, Any]]:
    def _pull() -> list[dict[str, Any]]:
        stream = loader_fn(spec) if loader_fn is not None else load_hf_stream(spec, max_retries=0)
        rows: list[dict[str, Any]] = []
        for row in stream:
            rows.append(row)
            if len(rows) >= samples:
                break
        return rows

    if loader_fn is not None or timeout <= 0:
        return _pull()

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    try:
        future = pool.submit(_pull)
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        pool.shutdown(wait=False, cancel_futures=True)
        raise TimeoutError(f"Timed out after {timeout}s loading {spec.name} [{spec.split}]")
    else:
        pool.shutdown(wait=False)


def validate_stage(
    stage: str,
    samples: int = 5,
    timeout: int = 30,
    loader_fn: Callable[[DatasetSourceSpec], Iterable[dict[str, Any]]] | None = None,
    *,
    max_retries: int = 3,
    backoff_base: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
    exclude_sources: Iterable[str] | None = None,
) -> list[PreflightResult]:
    """Validate reachability, splits, required columns, and tool schemas for a stage."""
    if samples <= 0:
        raise ValueError(f"samples must be positive, got {samples}")

    specs = get_stage_specs(stage, exclude_sources=exclude_sources)
    results: list[PreflightResult] = []

    for spec in specs:
        attempts = 0
        try:
            rows, attempts = retry_with_backoff(
                lambda _s=spec: _fetch_samples_with_timeout(_s, samples, timeout, loader_fn),
                max_retries=max_retries,
                backoff_base=backoff_base,
                sleep_fn=sleep_fn,
            )
        except Exception as exc:
            results.append(
                PreflightResult(
                    dataset=spec.name,
                    config=spec.config,
                    split=spec.split,
                    stage=spec.stage,
                    ok=False,
                    samples_checked=0,
                    errors=[f"stream load failed: {type(exc).__name__}: {exc}"],
                    attempts=max_retries + 1,
                )
            )
            continue

        errors: list[str] = []
        if not rows:
            errors.append(f"split '{spec.split}' yielded 0 rows")
        else:
            for row_idx, row in enumerate(rows):
                errors.extend(_validate_row(spec, row, row_idx))

        results.append(
            PreflightResult(
                dataset=spec.name,
                config=spec.config,
                split=spec.split,
                stage=spec.stage,
                ok=len(errors) == 0,
                samples_checked=len(rows),
                errors=errors,
                attempts=attempts,
            )
        )

    return results


def format_preflight_report(results: Sequence[PreflightResult]) -> str:
    """Format preflight validation results as a human-readable diagnostic summary."""
    lines: list[str] = []
    for res in results:
        status = "PASS" if res.ok else "FAIL"
        cfg = f" ({res.config})" if res.config else ""
        lines.append(
            f"[{status}] {res.stage} | {res.dataset}{cfg} [{res.split}] "
            f"samples={res.samples_checked} attempts={res.attempts}"
        )
        for err in res.errors:
            lines.append(f"  - {err}")
    passed = sum(1 for r in results if r.ok)
    lines.append(f"Summary: {passed}/{len(results)} datasets passed preflight.")
    return "\n".join(lines)


__all__ = [
    "PreflightResult",
    "format_preflight_report",
    "validate_stage",
]
