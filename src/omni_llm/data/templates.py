"""Non-thinking ChatML + Hermes tool templates, assistant-only masking, and holdout split."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Protocol

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
TOOLS_OPEN = "<tools>"
TOOLS_CLOSE = "</tools>"
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
TOOL_RESPONSE_OPEN = "<tool_response>"
TOOL_RESPONSE_CLOSE = "</tool_response>"

IGNORE_INDEX = -100


class TokenizerProtocol(Protocol):
    """Minimal Hugging Face-compatible tokenizer protocol."""

    eos_token_id: int | None

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...

    def decode(self, token_ids: list[int]) -> str: ...


# Non-thinking ChatML + Hermes tool template. Zero reasoning-tag wrappers.
NON_THINKING_CHAT_TEMPLATE: str = (
    "{%- if tools %}"
    "{{- '<|im_start|>system\\n' }}"
    "{%- if messages and messages[0]['role'] == 'system' and messages[0].get('content') %}"
    "{{- messages[0]['content'] + '\\n\\n' }}"
    "{%- endif %}"
    "{{- '# Tools\\n\\n' }}"
    "{{- 'You may call one or more functions to assist with the user query.\\n\\n' }}"
    "{{- 'You are provided with function signatures within <tools></tools> XML tags:\\n<tools>' }}"
    "{%- for tool in tools %}"
    "{{- '\\n' }}"
    "{{- tool | tojson }}"
    "{%- endfor %}"
    "{{- '\\n</tools>\\n\\n' }}"
    "{{- 'For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n' }}"
    "{{- '<tool_call>\\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\\n</tool_call><|im_end|>\\n' }}"
    "{%- elif messages and messages[0]['role'] == 'system' %}"
    "{{- '<|im_start|>system\\n' + (messages[0].get('content') or '') + '<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- for message in messages %}"
    "{%- if loop.first and message['role'] == 'system' %}"
    "{%- elif message['role'] == 'system' or message['role'] == 'user' %}"
    "{{- '<|im_start|>' + message['role'] + '\\n' + (message.get('content') or '') + '<|im_end|>\\n' }}"
    "{%- elif message['role'] == 'assistant' %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- set content = message.get('content') or '' %}"
    "{%- if content %}"
    "{{- content }}"
    "{%- endif %}"
    "{%- for tc in message.get('tool_calls') or [] %}"
    "{%- if tc is mapping and tc.get('function') is mapping %}"
    "{%- set tc_name = tc['function']['name'] %}"
    "{%- set tc_args = tc['function'].get('arguments', {}) %}"
    "{%- else %}"
    "{%- set tc_name = tc['name'] %}"
    "{%- set tc_args = tc.get('arguments', {}) %}"
    "{%- endif %}"
    "{%- if content or not loop.first %}"
    "{{- '\\n' }}"
    "{%- endif %}"
    "{%- if tc_args is string %}"
    "{%- set args_s = tc_args | trim %}"
    "{%- if args_s.startswith('{') and args_s.endswith('}') %}"
    "{{- '<tool_call>\\n{\"arguments\": ' }}"
    "{{- args_s }}"
    "{{- ', \"name\": ' }}"
    "{{- tc_name | tojson }}"
    "{{- '}\\n</tool_call>' }}"
    "{%- elif not args_s %}"
    "{{- '<tool_call>\\n' }}"
    "{{- {'name': tc_name, 'arguments': {}} | tojson }}"
    "{{- '\\n</tool_call>' }}"
    "{%- else %}"
    "{{- '<tool_call>\\n' }}"
    "{{- {'name': tc_name, 'arguments': tc_args} | tojson }}"
    "{{- '\\n</tool_call>' }}"
    "{%- endif %}"
    "{%- else %}"
    "{{- '<tool_call>\\n' }}"
    "{{- {'name': tc_name, 'arguments': tc_args} | tojson }}"
    "{{- '\\n</tool_call>' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{{- '<|im_end|>\\n' }}"
    "{%- elif message['role'] == 'tool' %}"
    "{%- set tcontent = (message.get('content') or '') | trim %}"
    "{%- if tcontent.startswith('<tool_response>') and tcontent.endswith('</tool_response>') %}"
    "{{- '<|im_start|>tool\\n' + tcontent + '<|im_end|>\\n' }}"
    "{%- else %}"
    "{{- '<|im_start|>tool\\n<tool_response>\\n' + (message.get('content') or '') + '\\n</tool_response><|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- endif %}"
)


def _htmlsafe_json_dumps(obj: Any) -> str:
    """Serialize JSON identically to Jinja2's default ``tojson`` filter (htmlsafe_json_dumps)."""
    return (
        json.dumps(obj, ensure_ascii=True, sort_keys=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("'", "\\u0027")
    )


def _format_tool_call_json(tc: dict[str, Any]) -> str:
    """Format a tool call JSON body identically to ``NON_THINKING_CHAT_TEMPLATE``."""
    if isinstance(tc.get("function"), dict):
        fn = tc["function"]
        name = str(fn["name"])
        raw_args = fn.get("arguments", {})
    else:
        name = str(tc["name"])
        raw_args = tc.get("arguments", {})

    if isinstance(raw_args, str):
        args_s = raw_args.strip()
        if args_s.startswith("{") and args_s.endswith("}"):
            return f'{{"arguments": {args_s}, "name": {_htmlsafe_json_dumps(name)}}}'
        if not args_s:
            return _htmlsafe_json_dumps({"name": name, "arguments": {}})
        return _htmlsafe_json_dumps({"name": name, "arguments": raw_args})

    return _htmlsafe_json_dumps({"name": name, "arguments": raw_args})


def _render_tools_system_content(base_content: str, tools: list[dict[str, Any]]) -> str:
    tool_lines = "\n".join(_htmlsafe_json_dumps(t) for t in tools)
    prefix = f"{base_content}\n\n" if base_content else ""
    return (
        f"{prefix}# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        f"{TOOLS_OPEN}\n{tool_lines}\n{TOOLS_CLOSE}\n\n"
        "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
        f"{TOOL_CALL_OPEN}\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n'
        f"{TOOL_CALL_CLOSE}"
    )


def _render_assistant_completion(message: dict[str, Any]) -> str:
    parts: list[str] = []
    content = message.get("content") or ""
    if content:
        parts.append(str(content))
    for tc in message.get("tool_calls") or []:
        parts.append(f"{TOOL_CALL_OPEN}\n{_format_tool_call_json(tc)}\n{TOOL_CALL_CLOSE}")
    return "\n".join(parts)


def _build_segments(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = False,
) -> list[tuple[str, bool]]:
    """Build ordered (text, is_trainable) spans with exact turn boundaries."""
    segments: list[tuple[str, bool]] = []
    start_idx = 0

    if tools:
        base_sys = ""
        if messages and messages[0].get("role") == "system":
            base_sys = str(messages[0].get("content") or "")
            start_idx = 1
        sys_body = _render_tools_system_content(base_sys, tools)
        segments.append((f"{IM_START}system\n{sys_body}{IM_END}\n", False))
    elif messages and messages[0].get("role") == "system":
        sys_body = str(messages[0].get("content") or "")
        segments.append((f"{IM_START}system\n{sys_body}{IM_END}\n", False))
        start_idx = 1

    for msg in messages[start_idx:]:
        role = str(msg.get("role", ""))
        content = str(msg.get("content") or "")

        if role in ("system", "user"):
            segments.append((f"{IM_START}{role}\n{content}{IM_END}\n", False))
        elif role == "tool":
            stripped = content.strip()
            if stripped.startswith(TOOL_RESPONSE_OPEN) and stripped.endswith(TOOL_RESPONSE_CLOSE):
                segments.append((f"{IM_START}tool\n{stripped}{IM_END}\n", False))
            else:
                segments.append(
                    (f"{IM_START}tool\n{TOOL_RESPONSE_OPEN}\n{content}\n{TOOL_RESPONSE_CLOSE}{IM_END}\n", False)
                )
        elif role == "assistant":
            completion = _render_assistant_completion(msg)
            segments.append((f"{IM_START}assistant\n", False))
            segments.append((f"{completion}{IM_END}", True))
            segments.append(("\n", False))
        else:
            raise ValueError(f"Unsupported chat message role: {role!r}")

    if add_generation_prompt:
        segments.append((f"{IM_START}assistant\n", False))

    return segments


def format_chat_example(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = False,
) -> str:
    """Render messages and optional tools using the non-thinking ChatML + Hermes format."""
    segments = _build_segments(messages, tools=tools, add_generation_prompt=add_generation_prompt)
    return "".join(text for text, _ in segments)


def _encode_text(tokenizer: TokenizerProtocol, text: str) -> list[int]:
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


def tokenize_assistant_only(
    messages: list[dict[str, Any]],
    tokenizer: TokenizerProtocol,
    max_length: int,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, list[int]]:
    """Tokenize a conversation with labels masked (-100) on non-assistant turns.

    Each turn boundary is tokenized separately so system, user, assistant headers,
    and tool responses can never bleed into trainable assistant label spans.
    """
    if max_length <= 0:
        raise ValueError(f"max_length must be positive, got {max_length}")

    input_ids: list[int] = []
    labels: list[int] = []

    for seg_text, is_trainable in _build_segments(messages, tools=tools, add_generation_prompt=False):
        if not seg_text:
            continue
        seg_ids = _encode_text(tokenizer, seg_text)
        if not seg_ids:
            continue
        input_ids.extend(seg_ids)
        if is_trainable:
            labels.extend(seg_ids)
        else:
            labels.extend([IGNORE_INDEX] * len(seg_ids))

        if len(input_ids) >= max_length:
            break

    input_ids = input_ids[:max_length]
    labels = labels[:max_length]
    attention_mask = [1] * len(input_ids)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def is_tool_holdout(
    record_id: str,
    total_buckets: int = 1000,
    holdout_count: int = 500,
    dataset_size_hint: int | None = None,
) -> bool:
    """Deterministically assign a record ID to the disjoint tool/MCP holdout split.

    When ``dataset_size_hint`` is provided, reserves approximately ``holdout_count``
    examples out of ``dataset_size_hint`` using stable ``sha256`` bucketing.
    """
    if total_buckets <= 0:
        raise ValueError(f"total_buckets must be positive, got {total_buckets}")
    if holdout_count < 0:
        raise ValueError(f"holdout_count must be non-negative, got {holdout_count}")
    if dataset_size_hint is not None and dataset_size_hint <= 0:
        raise ValueError(f"dataset_size_hint must be positive, got {dataset_size_hint}")

    if holdout_count == 0:
        return False

    if dataset_size_hint is not None:
        fraction = min(1.0, holdout_count / dataset_size_hint)
        cutoff = min(total_buckets, max(1, round(total_buckets * fraction)))
    else:
        cutoff = min(total_buckets, holdout_count)

    digest = hashlib.sha256(str(record_id).encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % total_buckets
    return bucket < cutoff


__all__ = [
    "IGNORE_INDEX",
    "IM_END",
    "IM_START",
    "NON_THINKING_CHAT_TEMPLATE",
    "TOOLS_CLOSE",
    "TOOLS_OPEN",
    "TOOL_CALL_CLOSE",
    "TOOL_CALL_OPEN",
    "TOOL_RESPONSE_CLOSE",
    "TOOL_RESPONSE_OPEN",
    "TokenizerProtocol",
    "format_chat_example",
    "is_tool_holdout",
    "tokenize_assistant_only",
]
