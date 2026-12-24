"""Deterministic math and tool/MCP reward verifiers for Stage 3b GRPO."""

from __future__ import annotations

import ast
import json
import math
import re
import signal
import threading
from collections import Counter
from contextlib import contextmanager
from fractions import Fraction
from typing import Any, Iterator

import sympy

from omni_llm.data.templates import TOOL_CALL_CLOSE, TOOL_CALL_OPEN

_BOXED_COMMANDS: tuple[str, ...] = (r"\boxed{", r"\fbox{")
_HASH_ANSWER_RE = re.compile(r"####\s*([^\n]+)")
_SAFE_EXPR_CHARS_RE = re.compile(r"^[0-9a-zA-Z+\-*/(). ,^]+$")
_STRAY_DOT_RE = re.compile(r"(?<!\d)\.(?!\d)")
_NUMBER_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_SIMPLE_FRAC_RE = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)\s*$")
_PLAIN_NUMBER_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")

_MAX_EXPR_LEN = 256
_MAX_BRACE_DEPTH = 32
_MAX_EXPONENT_ABS = 20.0
_SYMPY_TIMEOUT_SECONDS = 1

_SAFE_SYMPY_CALLABLES: frozenset[str] = frozenset(
    {
        "sqrt",
        "Rational",
        "Integer",
        "Float",
        "sin",
        "cos",
        "tan",
        "log",
        "ln",
        "exp",
        "abs",
        "Abs",
    }
)

_SAFE_SYMPY_LOCALS: dict[str, Any] = {
    "sqrt": sympy.sqrt,
    "pi": sympy.pi,
    "E": sympy.E,
    "e": sympy.E,
    "Rational": sympy.Rational,
    "Integer": sympy.Integer,
    "Float": sympy.Float,
    "sin": sympy.sin,
    "cos": sympy.cos,
    "tan": sympy.tan,
    "log": sympy.log,
    "ln": sympy.log,
    "exp": sympy.exp,
    "abs": sympy.Abs,
    "Abs": sympy.Abs,
}


class _EvalTimeout(TimeoutError):
    """Internal timeout raised by the sympy verification guard."""


@contextmanager
def _sympy_timeout(seconds: int = _SYMPY_TIMEOUT_SECONDS) -> Iterator[None]:
    """Guard sympy evaluation with SIGALRM when running on a Unix main thread."""
    if (
        not hasattr(signal, "SIGALRM")
        or not hasattr(signal, "setitimer")
        or threading.current_thread() is not threading.main_thread()
    ):
        yield
        return

    def _handle_alarm(signum: int, frame: Any) -> None:
        raise _EvalTimeout("sympy evaluation timed out")

    prev_handler = signal.getsignal(signal.SIGALRM)
    prev_timer = signal.getitimer(signal.ITIMER_REAL)
    signal.signal(signal.SIGALRM, _handle_alarm)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, prev_handler)
        if prev_timer[0] > 0.0 or prev_timer[1] > 0.0:
            signal.setitimer(signal.ITIMER_REAL, prev_timer[0], prev_timer[1])


def _extract_balanced_braces(text: str, open_brace_idx: int) -> str | None:
    """Return substring inside the balanced ``{...}`` starting at ``open_brace_idx``."""
    if open_brace_idx < 0 or open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return None
    depth = 0
    for idx in range(open_brace_idx, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
            if depth > _MAX_BRACE_DEPTH:
                return None
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : idx]
    return None


def _strip_outer_delimiters(value: str) -> str:
    s = value.strip()
    if len(s) >= 2 and s.startswith("$") and s.endswith("$"):
        s = s[1:-1].strip()
    if s.startswith(r"\(") and s.endswith(r"\)"):
        s = s[2:-2].strip()
    if s.startswith(r"\[") and s.endswith(r"\]"):
        s = s[2:-2].strip()
    return s.rstrip(".").strip()


def extract_math_answer(text: str) -> str | None:
    """Extract the final math answer from ``\\boxed{...}`` (nested-brace safe) or ``#### <ans>``."""
    if not isinstance(text, str) or not text:
        return None

    # Scan backwards for the last balanced \boxed{...} / \fbox{...} block.
    search_end = len(text)
    while search_end > 0:
        best_pos = -1
        best_cmd = ""
        for cmd in _BOXED_COMMANDS:
            pos = text.rfind(cmd, 0, search_end)
            if pos > best_pos:
                best_pos = pos
                best_cmd = cmd
        if best_pos < 0:
            break
        open_idx = best_pos + len(best_cmd) - 1
        inner = _extract_balanced_braces(text, open_idx)
        if inner is not None:
            cleaned = _strip_outer_delimiters(inner)
            if cleaned:
                return cleaned
        search_end = best_pos

    matches = _HASH_ANSWER_RE.findall(text)
    if matches:
        cleaned = _strip_outer_delimiters(matches[-1])
        if cleaned:
            return cleaned

    return None


def _replace_macro_two_args(text: str, macro: str, fmt: str) -> str:
    out: list[str] = []
    idx = 0
    macro_len = len(macro)
    while idx < len(text):
        pos = text.find(macro, idx)
        if pos < 0:
            out.append(text[idx:])
            break
        out.append(text[idx:pos])
        cursor = pos + macro_len
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text) or text[cursor] != "{":
            out.append(macro)
            idx = pos + macro_len
            continue
        arg1 = _extract_balanced_braces(text, cursor)
        if arg1 is None:
            return text
        cursor += len(arg1) + 2
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text) or text[cursor] != "{":
            out.append(macro)
            idx = pos + macro_len
            continue
        arg2 = _extract_balanced_braces(text, cursor)
        if arg2 is None:
            return text
        cursor += len(arg2) + 2
        out.append(fmt.format(a=arg1, b=arg2))
        idx = cursor
    return "".join(out)


def _replace_macro_one_arg(text: str, macro: str, fmt: str) -> str:
    out: list[str] = []
    idx = 0
    macro_len = len(macro)
    while idx < len(text):
        pos = text.find(macro, idx)
        if pos < 0:
            out.append(text[idx:])
            break
        out.append(text[idx:pos])
        cursor = pos + macro_len
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text) or text[cursor] != "{":
            out.append(macro)
            idx = pos + macro_len
            continue
        arg = _extract_balanced_braces(text, cursor)
        if arg is None:
            return text
        cursor += len(arg) + 2
        out.append(fmt.format(a=arg))
        idx = cursor
    return "".join(out)


def _normalize_math_text(value: str) -> str:
    s = _strip_outer_delimiters(value)
    s = s.replace(r"\,", "").replace(r"\;", "").replace(r"\!", "").replace(r"\ ", " ")
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac").replace(r"\cfrac", r"\frac")
    s = _replace_macro_one_arg(s, r"\text", "{a}")
    s = _replace_macro_one_arg(s, r"\mathrm", "{a}")
    s = _replace_macro_one_arg(s, r"\mathbf", "{a}")
    s = _NUMBER_COMMA_RE.sub("", s)
    s = s.replace("−", "-").replace("×", "*").replace("÷", "/")
    s = s.strip()
    return s


def _contains_pow_node(node: ast.AST) -> bool:
    return any(isinstance(child, ast.BinOp) and isinstance(child.op, ast.Pow) for child in ast.walk(node))


def _extract_numeric_constant(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        val = float(node.value)
        return val if math.isfinite(val) else None
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        val = float(node.operand.value)
        if isinstance(node.op, ast.USub):
            val = -val
        return val if math.isfinite(val) else None
    return None


def _is_safe_sympy_ast(expr_str: str) -> bool:
    """Strictly validate a converted math expression AST before passing to ``sympy.sympify``."""
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError:
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Expression):
            continue
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                return False
            if isinstance(node.op, ast.Pow):
                if _contains_pow_node(node.left) or _contains_pow_node(node.right):
                    return False
                exp_val = _extract_numeric_constant(node.right)
                if exp_val is None or abs(exp_val) > _MAX_EXPONENT_ABS:
                    return False
            continue
        if isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                return False
            continue
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)) or isinstance(node.value, bool):
                return False
            continue
        if isinstance(node, ast.Name):
            if "_" in node.id:
                return False
            if len(node.id) != 1 and node.id not in _SAFE_SYMPY_LOCALS:
                return False
            continue
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in _SAFE_SYMPY_CALLABLES
                or node.keywords
            ):
                return False
            continue
        if isinstance(node, (ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub)):
            continue
        return False

    return True


def _latex_to_sympy_str(value: str) -> str | None:
    s = _normalize_math_text(value)
    if not s or len(s) > _MAX_EXPR_LEN:
        return None
    for _ in range(8):
        updated = _replace_macro_two_args(s, r"\frac", "(({a})/({b}))")
        updated = _replace_macro_one_arg(updated, r"\sqrt", "sqrt({a})")
        if updated == s:
            break
        s = updated
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace(r"\div", "/")
    s = s.replace(r"\pi", "pi")
    s = s.replace("{", "(").replace("}", ")")
    s = s.replace("^", "**")
    s = s.replace("%", "/100")
    s = s.strip()
    if not s or len(s) > _MAX_EXPR_LEN:
        return None
    if "_" in s or _STRAY_DOT_RE.search(s):
        return None
    if not _SAFE_EXPR_CHARS_RE.match(s):
        return None
    if not _is_safe_sympy_ast(s):
        return None
    return s


def _parse_numeric(value: str) -> float | None:
    s = _normalize_math_text(value).replace(" ", "")
    if not s:
        return None
    if _PLAIN_NUMBER_RE.match(s):
        try:
            num = float(s)
            return num if math.isfinite(num) else None
        except ValueError:
            return None
    frac_match = _SIMPLE_FRAC_RE.match(s)
    if frac_match is not None:
        try:
            num_s, den_s = frac_match.group(1), frac_match.group(2)
            if "." not in num_s and "." not in den_s:
                return float(Fraction(int(num_s), int(den_s)))
            den = float(den_s)
            if den == 0.0:
                return None
            val = float(num_s) / den
            return val if math.isfinite(val) else None
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
    return None


def _sympy_equivalent(pred: str, gold: str) -> bool:
    pred_expr_s = _latex_to_sympy_str(pred)
    gold_expr_s = _latex_to_sympy_str(gold)
    if pred_expr_s is None or gold_expr_s is None:
        return False
    if pred_expr_s.count("(") > _MAX_BRACE_DEPTH or gold_expr_s.count("(") > _MAX_BRACE_DEPTH:
        return False

    try:
        with _sympy_timeout(_SYMPY_TIMEOUT_SECONDS):
            pred_expr = sympy.sympify(pred_expr_s, locals=_SAFE_SYMPY_LOCALS, evaluate=True)
            gold_expr = sympy.sympify(gold_expr_s, locals=_SAFE_SYMPY_LOCALS, evaluate=True)
            diff = sympy.simplify(pred_expr - gold_expr)
            if diff == 0:
                return True
            if bool(pred_expr.equals(gold_expr)):
                return True
            if diff.is_number:
                diff_f = complex(diff.evalf())
                return abs(diff_f) <= 1e-6
    except Exception:
        return False
    return False


def verify_math_reward(completion: str, gold_answer: str) -> float:
    """Score a model completion against ``gold_answer`` in ``[0.0, 1.0]``."""
    pred = extract_math_answer(completion)
    if pred is None or not isinstance(gold_answer, str):
        return 0.0

    extracted_gold = extract_math_answer(gold_answer)
    gold_str = extracted_gold if extracted_gold is not None else gold_answer

    norm_pred = _normalize_math_text(pred)
    norm_gold = _normalize_math_text(gold_str)
    if not norm_pred or not norm_gold:
        return 0.0

    if norm_pred.replace(" ", "") == norm_gold.replace(" ", ""):
        return 1.0

    pred_num = _parse_numeric(norm_pred)
    gold_num = _parse_numeric(norm_gold)
    if pred_num is not None and gold_num is not None:
        return 1.0 if math.isclose(pred_num, gold_num, rel_tol=1e-6, abs_tol=1e-9) else 0.0

    if _sympy_equivalent(norm_pred, norm_gold):
        return 1.0

    return 0.0


def _normalize_call_object(obj: Any) -> dict[str, Any] | None:
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("function"), dict):
        fn = obj["function"]
        name = fn.get("name")
        args = fn.get("arguments", {})
    else:
        name = obj.get("name")
        args = obj.get("arguments", {})

    if not isinstance(name, str) or not name.strip():
        return None
    name = name.strip()

    if args is None:
        parsed_args: dict[str, Any] = {}
    elif isinstance(args, dict):
        parsed_args = args
    elif isinstance(args, str):
        stripped = args.strip()
        if not stripped:
            parsed_args = {}
        else:
            try:
                loaded = json.loads(stripped)
            except (json.JSONDecodeError, ValueError, TypeError, RecursionError):
                return None
            if not isinstance(loaded, dict):
                return None
            parsed_args = loaded
    else:
        return None

    return {"name": name, "arguments": parsed_args}


def parse_tool_calls(text: str) -> tuple[list[dict[str, Any]], bool]:
    """Extract ``<tool_call>{...}</tool_call>`` blocks without raising on malformed JSON.

    Returns ``(parsed_calls, all_valid)``. When no tool-call tags are present, returns
    ``([], True)``. Unclosed tags, orphan closing tags, invalid JSON, or invalid call
    objects set ``all_valid=False``.
    """
    if not isinstance(text, str):
        return ([], False)

    parsed: list[dict[str, Any]] = []
    all_valid = True
    lower = text.lower()
    open_tag = TOOL_CALL_OPEN.lower()
    close_tag = TOOL_CALL_CLOSE.lower()
    open_len = len(open_tag)
    close_len = len(close_tag)

    cursor = 0
    while cursor < len(lower):
        next_open = lower.find(open_tag, cursor)
        next_close = lower.find(close_tag, cursor)

        if next_open < 0 and next_close < 0:
            break
        if next_close >= 0 and (next_open < 0 or next_close < next_open):
            # Orphan closing tag without matching opening tag.
            all_valid = False
            cursor = next_close + close_len
            continue

        body_start = next_open + open_len
        close_idx = lower.find(close_tag, body_start)
        if close_idx < 0:
            # Truncated / unclosed <tool_call> block.
            all_valid = False
            break

        # Detect nested opening tag before closing tag.
        inner_open = lower.find(open_tag, body_start, close_idx)
        if inner_open >= 0:
            all_valid = False
            cursor = inner_open
            continue

        raw_body = text[body_start:close_idx].strip()
        cursor = close_idx + close_len
        if not raw_body:
            all_valid = False
            continue

        try:
            payload = json.loads(raw_body)
        except (json.JSONDecodeError, ValueError, TypeError, RecursionError):
            all_valid = False
            continue

        normalized = _normalize_call_object(payload)
        if normalized is None:
            all_valid = False
            continue
        parsed.append(normalized)

    return (parsed, all_valid)


def _extract_tool_schemas(tools: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    schemas: dict[str, dict[str, Any]] = {}
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        if isinstance(tool.get("function"), dict):
            fn = tool["function"]
            name = fn.get("name")
            schema = fn.get("parameters") or fn.get("inputSchema") or fn.get("input_schema") or {}
        else:
            name = tool.get("name")
            schema = tool.get("inputSchema") or tool.get("parameters") or tool.get("input_schema") or {}
        if isinstance(name, str) and name.strip():
            schemas[name.strip()] = schema if isinstance(schema, dict) else {}
    return schemas


def _matches_json_schema_type(value: Any, expected_type: str) -> bool:
    if expected_type == "dict":
        expected_type = "object"
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "null":
        return value is None
    return True


def _validate_schema_value(value: Any, schema: dict[str, Any]) -> bool:
    if not isinstance(schema, dict):
        return True

    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _matches_json_schema_type(value, expected_type):
            return False
    elif isinstance(expected_type, list):
        if not any(
            isinstance(t, str) and _matches_json_schema_type(value, t) for t in expected_type
        ):
            return False

    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and value not in enum_vals:
        return False

    if isinstance(value, dict):
        required = schema.get("required")
        if isinstance(required, list):
            for req_key in required:
                if req_key not in value:
                    return False
        properties = schema.get("properties")
        if isinstance(properties, dict):
            for key, val in value.items():
                prop_schema = properties.get(key)
                if isinstance(prop_schema, dict) and not _validate_schema_value(val, prop_schema):
                    return False

    if isinstance(value, list):
        items_schema = schema.get("items")
        if isinstance(items_schema, dict):
            for item in value:
                if not _validate_schema_value(item, items_schema):
                    return False

    return True


def verify_tool_reward(
    completion: str,
    tools: list[dict[str, Any]],
    expected_calls: list[dict[str, Any]],
    should_abstain: bool,
) -> dict[str, float | bool]:
    """Verify tool/MCP calls and abstention against OpenAPI or flat MCP schemas."""
    parsed_calls, all_valid = parse_tool_calls(completion)
    tool_schemas = _extract_tool_schemas(tools)

    if should_abstain:
        abstained_correctly = all_valid and len(parsed_calls) == 0
        if abstained_correctly:
            return {
                "reward": 1.0,
                "json_valid": True,
                "name_match": True,
                "args_valid": True,
                "abstained_correctly": True,
            }
        return {
            "reward": 0.0,
            "json_valid": bool(all_valid),
            "name_match": False,
            "args_valid": False,
            "abstained_correctly": False,
        }

    json_valid = bool(all_valid and len(parsed_calls) > 0)
    if not json_valid:
        return {
            "reward": 0.0,
            "json_valid": False,
            "name_match": False,
            "args_valid": False,
            "abstained_correctly": False,
        }

    norm_expected: list[dict[str, Any]] = []
    for call in expected_calls or []:
        normalized = _normalize_call_object(call)
        if normalized is not None:
            norm_expected.append(normalized)

    parsed_names = Counter(call["name"] for call in parsed_calls)
    expected_names = Counter(call["name"] for call in norm_expected)
    all_known = (not tool_schemas) or all(call["name"] in tool_schemas for call in parsed_calls)
    name_match = bool(all_known and parsed_names == expected_names)

    args_valid = True
    for call in parsed_calls:
        name = call["name"]
        if tool_schemas and name not in tool_schemas:
            args_valid = False
            break
        schema = tool_schemas.get(name)
        if schema is not None and not _validate_schema_value(call["arguments"], schema):
            args_valid = False
            break

    if json_valid and name_match and args_valid:
        reward = 1.0
    else:
        reward = 0.25 + (0.35 if name_match else 0.0) + (0.40 if args_valid else 0.0)
        reward = min(reward, 0.99)

    return {
        "reward": float(reward),
        "json_valid": json_valid,
        "name_match": name_match,
        "args_valid": args_valid,
        "abstained_correctly": False,
    }
