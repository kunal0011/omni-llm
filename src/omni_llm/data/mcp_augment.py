"""Tool dataset schema normalization and MCP / skill-routing augmentation."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import random
import re
from typing import Any

from omni_llm.data.templates import TOOL_CALL_CLOSE, TOOL_CALL_OPEN, TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN

MCP_SERVERS: tuple[str, ...] = (
    "filesystem",
    "database",
    "analytics",
    "search",
    "calendar",
    "docs",
    "messaging",
    "cloud",
    "repo",
    "crm",
)

_AUGMENT_MODES: tuple[str, ...] = ("mcp_tool", "mcp_resource", "skill_route")

_TOOLS_BLOCK_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_TOOL_RESPONSE_BLOCK_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL | re.IGNORECASE)
_GLAIVE_TURN_RE = re.compile(r"(?:^|\n)(USER|ASSISTANT|FUNCTION RESPONSE):\s*")
_GLAIVE_FC_TAG_RE = re.compile(r"<functioncall>\s*")
_SLUG_RE = re.compile(r"[^a-zA-Z0-9_]+")

_ROLE_MAP = {
    "system": "system",
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "tool": "tool",
    "function": "tool",
}


def _stable_hash_id(prefix: str, payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}:{digest}"


def _sanitize_identifier(name: str) -> str:
    cleaned = _SLUG_RE.sub("_", name.strip()).strip("_").lower()
    return cleaned or "tool"


def _normalize_schema(schema: Any) -> dict[str, Any]:
    """Normalize JSON Schema objects (including ToolACE 'type: dict')."""
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}, "required": []}

    out = copy.deepcopy(schema)
    schema_type = out.get("type")
    if schema_type == "dict":
        out["type"] = "object"
    elif schema_type is None:
        out["type"] = "object"

    props = out.get("properties")
    if isinstance(props, dict):
        normalized_props: dict[str, Any] = {}
        for key, val in props.items():
            if isinstance(val, dict):
                pval = copy.deepcopy(val)
                if pval.get("type") == "dict":
                    pval["type"] = "object"
                if "properties" in pval and isinstance(pval["properties"], dict):
                    pval = _normalize_schema(pval)
                normalized_props[key] = pval
            else:
                normalized_props[key] = val
        out["properties"] = normalized_props
    elif out.get("type") == "object":
        out["properties"] = {}

    if "required" in out and not isinstance(out["required"], list):
        out["required"] = list(out["required"]) if out["required"] else []

    return out


def _extract_tool_meta(tool: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Extract (name, description, json_schema) from OpenAPI, MCP, or flat tool dicts."""
    if isinstance(tool.get("function"), dict):
        fn = tool["function"]
        name = str(fn.get("name", ""))
        desc = str(fn.get("description", ""))
        schema = _normalize_schema(fn.get("parameters") or fn.get("inputSchema"))
        return name, desc, schema

    name = str(tool.get("name", ""))
    desc = str(tool.get("description", ""))
    schema = _normalize_schema(tool.get("inputSchema") or tool.get("parameters"))
    return name, desc, schema


def _to_openapi_tool(tool: dict[str, Any]) -> dict[str, Any] | None:
    name, desc, schema = _extract_tool_meta(tool)
    if not name:
        return None
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": schema,
        },
    }


def _parse_json_values(text: str) -> list[Any]:
    """Decode one or more JSON objects/arrays embedded in text."""
    decoder = json.JSONDecoder()
    values: list[Any] = []
    idx = 0
    length = len(text)
    while idx < length:
        next_obj = text.find("{", idx)
        next_arr = text.find("[", idx)
        candidates = [p for p in (next_obj, next_arr) if p != -1]
        if not candidates:
            break
        start = min(candidates)
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if isinstance(obj, list):
            values.extend(obj)
        else:
            values.append(obj)
        idx = end
    return values


def _parse_tool_call_dict(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    if isinstance(raw.get("function"), dict):
        fn = raw["function"]
        name = fn.get("name")
        args = fn.get("arguments", {})
    else:
        name = raw.get("name")
        args = raw.get("arguments", {})
    if not name or not isinstance(name, str):
        return None
    if isinstance(args, str):
        stripped = args.strip()
        if not stripped:
            parsed_args: Any = {}
        else:
            try:
                parsed_args = json.loads(stripped)
            except json.JSONDecodeError:
                try:
                    parsed_args = ast.literal_eval(stripped)
                except (SyntaxError, ValueError):
                    return None
        args = parsed_args
    if not isinstance(args, dict):
        return None
    return {"name": name, "arguments": args}


def _parse_hermes_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    for match in _TOOL_CALL_BLOCK_RE.finditer(text):
        for obj in _parse_json_values(match.group(1)):
            tc = _parse_tool_call_dict(obj)
            if tc is not None:
                calls.append(tc)
    cleaned = _TOOL_CALL_BLOCK_RE.sub("", text).strip()
    return cleaned, calls


def _strip_tool_response_wrapper(text: str) -> str:
    matches = _TOOL_RESPONSE_BLOCK_RE.findall(text)
    if not matches:
        return text.strip()
    if len(matches) == 1:
        return matches[0].strip()
    return "\n".join(m.strip() for m in matches if m.strip())


def _parse_ast_call_args(call_node: ast.Call) -> dict[str, Any] | None:
    arguments: dict[str, Any] = {}
    for kw in call_node.keywords:
        if kw.arg is None:
            return None
        try:
            arguments[kw.arg] = ast.literal_eval(kw.value)
        except (SyntaxError, ValueError):
            return None
    return arguments


def _parse_toolace_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    stripped = text.strip()
    # First check explicit <tool_call> blocks if present.
    if TOOL_CALL_OPEN in stripped and TOOL_CALL_CLOSE in stripped:
        return _parse_hermes_tool_calls(stripped)

    # Check ToolACE bracket syntax: [func_a(k=v), func_b(x=1)].
    if stripped.startswith("[") and stripped.endswith("]"):
        try:
            tree = ast.parse(stripped, mode="eval")
        except SyntaxError:
            return stripped, []
        if isinstance(tree.body, ast.List) and tree.body.elts:
            calls: list[dict[str, Any]] = []
            for elt in tree.body.elts:
                if not isinstance(elt, ast.Call):
                    return stripped, []
                if isinstance(elt.func, ast.Name):
                    fn_name = elt.func.id
                elif isinstance(elt.func, ast.Attribute):
                    fn_name = ast.unparse(elt.func)
                else:
                    return stripped, []
                args = _parse_ast_call_args(elt)
                if args is None:
                    return stripped, []
                calls.append({"name": fn_name, "arguments": args})
            return "", calls

    return stripped, []


def _extract_balanced_brace_span(text: str, start: int) -> int | None:
    """Return exclusive end index of the balanced brace object starting at ``start``."""
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    in_quote: str | None = None
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx + 1
    return None


def _parse_glaive_function_call(text: str) -> tuple[str, list[dict[str, Any]]]:
    cleaned = text.replace("<|endoftext|>", "").strip()
    match = _GLAIVE_FC_TAG_RE.search(cleaned)
    if not match:
        return cleaned, []

    obj_start = match.end()
    if obj_start >= len(cleaned) or cleaned[obj_start] != "{":
        return cleaned, []

    parsed: Any = None
    obj_end: int | None = None
    try:
        parsed, obj_end = json.JSONDecoder().raw_decode(cleaned, obj_start)
    except json.JSONDecodeError:
        obj_end = _extract_balanced_brace_span(cleaned, obj_start)
        if obj_end is None:
            return cleaned, []
        try:
            parsed = ast.literal_eval(cleaned[obj_start:obj_end])
        except (SyntaxError, ValueError):
            return cleaned, []

    tc = _parse_tool_call_dict(parsed)
    if tc is None:
        return cleaned, []

    prose = (cleaned[: match.start()] + cleaned[obj_end:]).strip()
    return prose, [tc]


def _normalize_hermes(row: dict[str, Any]) -> dict[str, Any] | None:
    raw_turns = row.get("conversations") or row.get("messages")
    if not isinstance(raw_turns, list) or not raw_turns:
        return None

    tools: list[dict[str, Any]] = []
    if isinstance(row.get("tools"), list):
        for t in row["tools"]:
            norm = _to_openapi_tool(t) if isinstance(t, dict) else None
            if norm:
                tools.append(norm)
    elif isinstance(row.get("tools"), str):
        for obj in _parse_json_values(row["tools"]):
            if isinstance(obj, dict):
                norm = _to_openapi_tool(obj)
                if norm:
                    tools.append(norm)

    messages: list[dict[str, Any]] = []
    expected_calls: list[dict[str, Any]] = []

    for turn in raw_turns:
        if not isinstance(turn, dict):
            continue
        raw_role = str(turn.get("from") or turn.get("role") or "").lower()
        role = _ROLE_MAP.get(raw_role)
        if role is None:
            continue
        value = str(turn.get("value") if "value" in turn else turn.get("content") or "")

        if role == "system":
            if not tools:
                for block in _TOOLS_BLOCK_RE.findall(value):
                    for obj in _parse_json_values(block):
                        if isinstance(obj, dict):
                            norm = _to_openapi_tool(obj)
                            if norm:
                                tools.append(norm)
            cleaned_sys = _TOOLS_BLOCK_RE.sub("", value).strip()
            messages.append({"role": "system", "content": cleaned_sys})
        elif role == "assistant":
            prose, calls = _parse_hermes_tool_calls(value)
            msg: dict[str, Any] = {"role": "assistant", "content": prose}
            if calls:
                msg["tool_calls"] = calls
                expected_calls.extend(calls)
            messages.append(msg)
        elif role == "tool":
            messages.append({"role": "tool", "content": _strip_tool_response_wrapper(value)})
        else:
            messages.append({"role": "user", "content": value.strip()})

    if not messages:
        return None

    raw_id = row.get("id")
    if raw_id is not None and str(raw_id).strip():
        rec_id = str(raw_id).strip()
        if not rec_id.startswith("hermes:"):
            rec_id = f"hermes:{rec_id}"
    else:
        rec_id = _stable_hash_id("hermes", messages)

    return {
        "id": rec_id,
        "messages": messages,
        "tools": tools,
        "expected_calls": expected_calls,
        "should_abstain": len(expected_calls) == 0,
    }


def _normalize_toolace(row: dict[str, Any]) -> dict[str, Any] | None:
    raw_turns = row.get("conversations") or row.get("messages")
    if not isinstance(raw_turns, list) or not raw_turns:
        return None

    system_text = str(row.get("system") or "")
    tools: list[dict[str, Any]] = []
    for obj in _parse_json_values(system_text):
        if isinstance(obj, dict) and ("name" in obj or isinstance(obj.get("function"), dict)):
            norm = _to_openapi_tool(obj)
            if norm:
                tools.append(norm)

    messages: list[dict[str, Any]] = []
    if system_text.strip():
        # Strip raw JSON array list from system text so format_chat_example doesn't duplicate schemas.
        cleaned_sys = re.sub(r"\[\s*\{.*\}\s*\]", "", system_text, flags=re.DOTALL).strip()
        messages.append({"role": "system", "content": cleaned_sys or "You are a helpful tool-using assistant."})

    expected_calls: list[dict[str, Any]] = []
    for turn in raw_turns:
        if not isinstance(turn, dict):
            continue
        raw_role = str(turn.get("from") or turn.get("role") or "").lower()
        role = _ROLE_MAP.get(raw_role)
        if role is None:
            continue
        value = str(turn.get("value") if "value" in turn else turn.get("content") or "")

        if role == "assistant":
            prose, calls = _parse_toolace_calls(value)
            msg: dict[str, Any] = {"role": "assistant", "content": prose}
            if calls:
                msg["tool_calls"] = calls
                expected_calls.extend(calls)
            messages.append(msg)
        elif role == "tool":
            messages.append({"role": "tool", "content": _strip_tool_response_wrapper(value)})
        else:
            messages.append({"role": role, "content": value.strip()})

    if not any(m["role"] == "assistant" for m in messages):
        return None

    raw_id = row.get("id")
    if raw_id is not None and str(raw_id).strip():
        rec_id = str(raw_id).strip()
        if not rec_id.startswith("toolace:"):
            rec_id = f"toolace:{rec_id}"
    else:
        rec_id = _stable_hash_id("toolace", {"system": system_text, "turns": raw_turns})

    return {
        "id": rec_id,
        "messages": messages,
        "tools": tools,
        "expected_calls": expected_calls,
        "should_abstain": len(expected_calls) == 0,
    }


def _normalize_glaive(row: dict[str, Any]) -> dict[str, Any] | None:
    system_text = str(row.get("system") or "")
    chat_text = str(row.get("chat") or "")
    if not chat_text.strip():
        return None

    tools: list[dict[str, Any]] = []
    for obj in _parse_json_values(system_text):
        if isinstance(obj, dict) and ("name" in obj or isinstance(obj.get("function"), dict)):
            norm = _to_openapi_tool(obj)
            if norm:
                tools.append(norm)

    matches = list(_GLAIVE_TURN_RE.finditer(chat_text))
    if not matches:
        return None

    messages: list[dict[str, Any]] = []
    cleaned_sys = re.sub(r"^SYSTEM:\s*", "", system_text.strip())
    if cleaned_sys:
        # Remove embedded JSON schemas from system text to avoid duplication.
        first_brace = cleaned_sys.find("{")
        if first_brace != -1 and tools:
            cleaned_sys = cleaned_sys[:first_brace].rstrip(" -\n")
        if cleaned_sys:
            messages.append({"role": "system", "content": cleaned_sys})

    expected_calls: list[dict[str, Any]] = []
    for i, match in enumerate(matches):
        marker = match.group(1)
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(chat_text)
        body = chat_text[start:end].replace("<|endoftext|>", "").strip()

        if marker == "USER":
            messages.append({"role": "user", "content": body})
        elif marker == "FUNCTION RESPONSE":
            messages.append({"role": "tool", "content": _strip_tool_response_wrapper(body)})
        elif marker == "ASSISTANT":
            prose, calls = _parse_glaive_function_call(body)
            msg: dict[str, Any] = {"role": "assistant", "content": prose}
            if calls:
                msg["tool_calls"] = calls
                expected_calls.extend(calls)
            messages.append(msg)

    if not any(m["role"] == "user" for m in messages) or not any(m["role"] == "assistant" for m in messages):
        return None

    raw_id = row.get("id")
    if raw_id is not None and str(raw_id).strip():
        rec_id = str(raw_id).strip()
        if not rec_id.startswith("glaive:"):
            rec_id = f"glaive:{rec_id}"
    else:
        rec_id = _stable_hash_id("glaive", {"system": system_text, "chat": chat_text})

    return {
        "id": rec_id,
        "messages": messages,
        "tools": tools,
        "expected_calls": expected_calls,
        "should_abstain": len(expected_calls) == 0,
    }


def normalize_tool_record(dataset_name: str, row: dict[str, Any]) -> dict[str, Any] | None:
    """Normalize Hermes, ToolACE, or Glaive tool-calling rows into a unified schema."""
    key = dataset_name.lower()
    if "hermes" in key:
        return _normalize_hermes(row)
    if "toolace" in key:
        return _normalize_toolace(row)
    if "glaive" in key:
        return _normalize_glaive(row)
    raise ValueError(
        f"Unsupported tool dataset {dataset_name!r}; expected hermes-function-calling-v1, "
        "ToolACE, or glaive-function-calling-v2"
    )


def _rewrite_tool_call_names_in_text(text: str, rename_map: dict[str, str]) -> str:
    if TOOL_CALL_OPEN not in text:
        return text

    def _replace(match: re.Match[str]) -> str:
        body = match.group(1).strip()
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            return match.group(0)
        if isinstance(obj, dict) and obj.get("name") in rename_map:
            obj["name"] = rename_map[obj["name"]]
            return f"{TOOL_CALL_OPEN}\n{json.dumps(obj, ensure_ascii=False)}\n{TOOL_CALL_CLOSE}"
        return match.group(0)

    return _TOOL_CALL_BLOCK_RE.sub(_replace, text)


def _apply_mcp_tool_namespacing(ex: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    tools = ex.get("tools") or []
    if not tools:
        ex["augmentation"] = "none"
        return ex

    server = rng.choice(MCP_SERVERS)
    rename_map: dict[str, str] = {}
    mcp_tools: list[dict[str, Any]] = []

    for tool in tools:
        name, desc, schema = _extract_tool_meta(tool)
        if not name:
            continue
        if name.startswith("mcp__") and name.count("__") == 2:
            new_name = name
        else:
            new_name = f"mcp__{server}__{_sanitize_identifier(name)}"
        rename_map[name] = new_name
        mcp_tools.append(
            {
                "name": new_name,
                "description": desc,
                "inputSchema": schema,
            }
        )

    ex["tools"] = mcp_tools

    for msg in ex.get("messages") or []:
        if msg.get("role") != "assistant":
            continue
        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                if isinstance(tc.get("function"), dict):
                    old = tc["function"].get("name")
                    if old in rename_map:
                        tc["function"]["name"] = rename_map[old]
                else:
                    old = tc.get("name")
                    if old in rename_map:
                        tc["name"] = rename_map[old]
        if msg.get("content"):
            msg["content"] = _rewrite_tool_call_names_in_text(str(msg["content"]), rename_map)

    for ec in ex.get("expected_calls") or []:
        old = ec.get("name")
        if old in rename_map:
            ec["name"] = rename_map[old]

    ex["augmentation"] = "mcp_tool"
    ex["mcp_server"] = server
    return ex


def _apply_mcp_resource_pattern(ex: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    if ex.get("should_abstain") or not (ex.get("expected_calls") or []):
        ex["augmentation"] = "none"
        return ex

    messages = ex.get("messages") or []
    first_user_idx = next((i for i, m in enumerate(messages) if m.get("role") == "user"), None)
    if first_user_idx is None:
        ex["augmentation"] = "none"
        return ex

    server = rng.choice(MCP_SERVERS)
    list_name = f"mcp__{server}__list_resources"
    read_name = f"mcp__{server}__read_resource"
    uri = f"{server}://resources/context"

    resource_tools = [
        {
            "name": list_name,
            "description": f"List available resources exposed by the {server} MCP server.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "prefix": {"type": "string", "description": "Optional URI prefix filter."},
                },
                "required": [],
            },
        },
        {
            "name": read_name,
            "description": f"Read a resource by URI from the {server} MCP server.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "uri": {"type": "string", "description": "Resource URI to read."},
                },
                "required": ["uri"],
            },
        },
    ]

    mcp_tools: list[dict[str, Any]] = []
    existing_names: set[str] = set()
    for t in ex.get("tools") or []:
        t_name, t_desc, t_schema = _extract_tool_meta(t)
        if not t_name or t_name in existing_names:
            continue
        existing_names.add(t_name)
        mcp_tools.append({"name": t_name, "description": t_desc, "inputSchema": t_schema})
    for rt in resource_tools:
        if rt["name"] not in existing_names:
            existing_names.add(rt["name"])
            mcp_tools.append(rt)
    ex["tools"] = mcp_tools

    list_call = {"name": list_name, "arguments": {}}
    read_call = {"name": read_name, "arguments": {"uri": uri}}
    inserted_turns = [
        {"role": "assistant", "content": "", "tool_calls": [list_call]},
        {
            "role": "tool",
            "content": json.dumps({"resources": [{"uri": uri, "mimeType": "application/json"}]}, ensure_ascii=False),
        },
        {"role": "assistant", "content": "", "tool_calls": [read_call]},
        {
            "role": "tool",
            "content": json.dumps({"uri": uri, "content": {"status": "ok", "server": server}}, ensure_ascii=False),
        },
    ]

    insert_at = first_user_idx + 1
    ex["messages"] = messages[:insert_at] + inserted_turns + messages[insert_at:]
    ex["expected_calls"] = [list_call, read_call] + list(ex.get("expected_calls") or [])
    ex["should_abstain"] = False
    ex["augmentation"] = "mcp_resource"
    ex["mcp_server"] = server
    return ex


def _apply_skill_routing(ex: dict[str, Any]) -> dict[str, Any]:
    expected_calls = ex.get("expected_calls") or []
    if not expected_calls:
        ex["augmentation"] = "none"
        return ex

    target_call = expected_calls[0]
    target_name = str(target_call["name"])
    skill_name = f"{_sanitize_identifier(target_name)}_workflow"

    tools = list(ex.get("tools") or [])
    target_required: list[str] = []
    for t in tools:
        name, _, schema = _extract_tool_meta(t)
        if name == target_name:
            target_required = [str(r) for r in schema.get("required") or []]
            break

    uses_openapi = any(isinstance(t.get("function"), dict) for t in tools)
    read_skill_params = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Skill identifier to load."},
        },
        "required": ["name"],
    }
    read_skill_desc = "Load progressive-disclosure instructions for a named skill before calling its tools."
    if uses_openapi:
        read_skill_schema: dict[str, Any] = {
            "type": "function",
            "function": {
                "name": "read_skill",
                "description": read_skill_desc,
                "parameters": read_skill_params,
            },
        }
    else:
        read_skill_schema = {
            "name": "read_skill",
            "description": read_skill_desc,
            "inputSchema": read_skill_params,
        }
    if not any(_extract_tool_meta(t)[0] == "read_skill" for t in tools):
        tools.append(read_skill_schema)
    ex["tools"] = tools

    messages = ex.get("messages") or []
    target_msg_idx = next(
        (
            i
            for i, m in enumerate(messages)
            if m.get("role") == "assistant"
            and (
                any(
                    (tc.get("function", {}).get("name") if isinstance(tc.get("function"), dict) else tc.get("name"))
                    == target_name
                    for tc in (m.get("tool_calls") or [])
                )
                or f'"{target_name}"' in str(m.get("content") or "")
            )
        ),
        None,
    )
    if target_msg_idx is None:
        ex["augmentation"] = "none"
        return ex

    req_summary = ", ".join(target_required) if target_required else "see tool schema"
    read_skill_call = {"name": "read_skill", "arguments": {"name": skill_name}}
    skill_turns = [
        {"role": "assistant", "content": "", "tool_calls": [read_skill_call]},
        {
            "role": "tool",
            "content": (
                f"Skill '{skill_name}' loaded.\n"
                f"Instructions: Call '{target_name}' with valid JSON arguments "
                f"(required fields: {req_summary})."
            ),
        },
    ]

    ex["messages"] = messages[:target_msg_idx] + skill_turns + messages[target_msg_idx:]
    ex["expected_calls"] = [read_skill_call] + list(expected_calls)
    ex["augmentation"] = "skill_route"
    ex["skill_name"] = skill_name
    return ex


def augment_to_mcp_or_skill(
    example: dict[str, Any],
    rng: random.Random,
    mode: str = "auto",
) -> dict[str, Any]:
    """Augment a normalized tool-calling example into MCP or skill-routing form.

    Supported modes:
    - ``"mcp_tool"``: namespaces tools as ``mcp__<server>__<tool>`` with ``inputSchema``.
    - ``"mcp_resource"``: injects ``mcp__<server>__list_resources`` / ``read_resource`` calls.
    - ``"skill_route"``: inserts ``read_skill(name=...)`` progressive-disclosure turns before target call.
    - ``"auto"``: selects one of the three modes using ``rng``.
    """
    if mode not in ("auto", *_AUGMENT_MODES):
        valid = ("auto", *_AUGMENT_MODES)
        raise ValueError(f"Unsupported augmentation mode {mode!r}; expected one of {valid}")

    selected = rng.choice(_AUGMENT_MODES) if mode == "auto" else mode
    cloned = copy.deepcopy(example)

    if selected == "mcp_tool":
        return _apply_mcp_tool_namespacing(cloned, rng)
    if selected == "mcp_resource":
        return _apply_mcp_resource_pattern(cloned, rng)
    return _apply_skill_routing(cloned)


__all__ = [
    "MCP_SERVERS",
    "augment_to_mcp_or_skill",
    "normalize_tool_record",
]
