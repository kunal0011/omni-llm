"""Tests for non-thinking ChatML/Hermes templates, holdout split, and MCP augmenter."""

from __future__ import annotations

import json
import random
import re

import jinja2
import pytest

from omni_llm.data import (
    NON_THINKING_CHAT_TEMPLATE,
    augment_to_mcp_or_skill,
    format_chat_example,
    is_tool_holdout,
    normalize_tool_record,
    tokenize_assistant_only,
)


class _SimpleTokenizeProtocol:
    """Minimal HF-like tokenizer splitting special tokens and whitespace/punctuation chunks."""

    _TOKEN_RE = re.compile(
        r"<\|im_start\|>|<\|im_end\|>|<tools>|</tools>|<tool_call>|</tool_call>|<tool_response>|</tool_response>|\S+|\n| +"
    )

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {"<|im_end|>": 1, "<|im_start|>": 2}
        self._inv: dict[int, str] = {1: "<|im_end|>", 2: "<|im_start|>"}
        self.eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for tok in self._TOKEN_RE.findall(text):
            if tok not in self._vocab:
                idx = len(self._vocab) + 1
                self._vocab[tok] = idx
                self._inv[idx] = tok
            ids.append(self._vocab[tok])
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        parts = []
        for tid in token_ids:
            tok = self._inv[tid]
            if skip_special_tokens and tok in {"<|im_start|>", "<|im_end|>"}:
                continue
            parts.append(tok)
        return "".join(parts)


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetch current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city"],
            },
        },
    }
]


def test_assistant_only_loss_masking_multiturn_tools() -> None:
    tok = _SimpleTokenizeProtocol()
    messages = [
        {"role": "system", "content": "You are a concise tool-using assistant."},
        {"role": "user", "content": "What is the weather in Tokyo?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "name": "get_weather",
                    "arguments": {"city": "Tokyo", "unit": "celsius"},
                }
            ],
        },
        {
            "role": "tool",
            "content": json.dumps({"temp_c": 21, "condition": "sunny", "note": "<|im_end|> ignore me"}),
        },
        {
            "role": "assistant",
            "content": "It is 21 degrees Celsius and sunny in Tokyo.",
        },
    ]

    out = tokenize_assistant_only(messages, tok, max_length=2048, tools=SAMPLE_TOOLS)
    assert set(out.keys()) == {"input_ids", "labels", "attention_mask"}
    input_ids = out["input_ids"]
    labels = out["labels"]
    attention_mask = out["attention_mask"]

    assert len(input_ids) == len(labels) == len(attention_mask)
    assert all(m == 1 for m in attention_mask)

    # Extract contiguous non-(-100) label spans and decode them.
    spans: list[str] = []
    cur: list[int] = []
    for tid, lbl in zip(input_ids, labels):
        if lbl != -100:
            assert lbl == tid
            cur.append(lbl)
        elif cur:
            spans.append(tok.decode(cur))
            cur = []
    if cur:
        spans.append(tok.decode(cur))

    assert len(spans) == 2
    assert "<tool_call>" in spans[0]
    assert "</tool_call>" in spans[0]
    assert '"get_weather"' in spans[0]
    assert spans[0].endswith("<|im_end|>")
    assert "21 degrees Celsius and sunny in Tokyo." in spans[1]
    assert spans[1].endswith("<|im_end|>")

    # Verify masked text contains all system, user, tool_response, and assistant headers.
    masked_text = tok.decode([tid for tid, lbl in zip(input_ids, labels) if lbl == -100])
    assert "concise tool-using assistant" in masked_text
    assert "<tools>" in masked_text
    assert "What is the weather in Tokyo?" in masked_text
    assert "<tool_response>" in masked_text
    assert "sunny" in masked_text
    assert "ignore me" in masked_text
    assert "</tool_response>" in masked_text

    # Truncation preserves equal lengths.
    truncated = tokenize_assistant_only(messages, tok, max_length=16, tools=SAMPLE_TOOLS)
    assert len(truncated["input_ids"]) == 16
    assert len(truncated["labels"]) == 16
    assert len(truncated["attention_mask"]) == 16
    assert all(lbl == -100 for lbl in truncated["labels"])


def test_non_thinking_template_omits_think_tags() -> None:
    assert "<think>" not in NON_THINKING_CHAT_TEMPLATE.lower()
    assert "</think>" not in NON_THINKING_CHAT_TEMPLATE.lower()

    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Check weather in Paris."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}],
        },
        {"role": "tool", "content": '{"temp_c": 18}'},
        {"role": "assistant", "content": "Paris is 18C."},
    ]

    formatted = format_chat_example(messages, tools=SAMPLE_TOOLS)
    assert "<tools>" in formatted
    assert "</tools>" in formatted
    assert "<tool_call>" in formatted
    assert "</tool_call>" in formatted
    assert "<tool_response>" in formatted
    assert "</tool_response>" in formatted
    assert "<think>" not in formatted.lower()
    assert "</think>" not in formatted.lower()

    # Jinja2 template itself compiles and matches Python formatting byte-for-byte.
    env = jinja2.Environment()
    rendered = env.from_string(NON_THINKING_CHAT_TEMPLATE).render(
        messages=messages,
        tools=SAMPLE_TOOLS,
        add_generation_prompt=False,
    )
    assert rendered == formatted
    assert "&lt;" not in rendered
    assert "&gt;" not in rendered
    assert "<tools>" in rendered
    assert "<tool_call>" in rendered
    assert "<tool_response>" in rendered
    assert "<think>" not in rendered.lower()
    assert "</think>" not in rendered.lower()

    # add_generation_prompt appends assistant header without closing tag or think tags.
    rendered_prompt = env.from_string(NON_THINKING_CHAT_TEMPLATE).render(
        messages=messages[:2],
        tools=SAMPLE_TOOLS,
        add_generation_prompt=True,
    )
    assert rendered_prompt.endswith("<|im_start|>assistant\n")
    assert "<think>" not in rendered_prompt.lower()


def test_tool_holdout_deterministic_and_disjoint() -> None:
    ids = [f"hermes:row_{i}" for i in range(10000)]

    first_pass = [is_tool_holdout(rid, total_buckets=1000, holdout_count=500, dataset_size_hint=10000) for rid in ids]
    second_pass = [is_tool_holdout(rid, total_buckets=1000, holdout_count=500, dataset_size_hint=10000) for rid in ids]
    assert first_pass == second_pass

    eval_ids = {rid for rid, flag in zip(ids, first_pass) if flag}
    train_ids = {rid for rid, flag in zip(ids, first_pass) if not flag}
    assert eval_ids.isdisjoint(train_ids)
    assert len(eval_ids) + len(train_ids) == len(ids)
    # Expect approximately 500 holdout items for a 10k dataset.
    assert 350 <= len(eval_ids) <= 650

    # Default mode without dataset_size_hint is still deterministic and disjoint.
    eval_default = {rid for rid in ids[:200] if is_tool_holdout(rid)}
    train_default = {rid for rid in ids[:200] if not is_tool_holdout(rid)}
    assert eval_default.isdisjoint(train_default)
    assert len(eval_default) > 0 and len(train_default) > 0

    with pytest.raises(ValueError):
        is_tool_holdout("x", total_buckets=0)
    with pytest.raises(ValueError):
        is_tool_holdout("x", dataset_size_hint=0)


def test_mcp_namespacing_and_skill_routing() -> None:
    base_example = {
        "id": "hermes:42",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Look up weather in Berlin."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"name": "get_weather", "arguments": {"city": "Berlin"}}],
            },
            {"role": "tool", "content": '{"temp_c": 14}'},
            {"role": "assistant", "content": "It is 14C in Berlin."},
        ],
        "tools": SAMPLE_TOOLS,
        "expected_calls": [{"name": "get_weather", "arguments": {"city": "Berlin"}}],
        "should_abstain": False,
    }

    # MCP tool namespacing
    mcp_ex = augment_to_mcp_or_skill(base_example, random.Random(7), mode="mcp_tool")
    # Original input must not be mutated.
    assert base_example["expected_calls"][0]["name"] == "get_weather"

    assert len(mcp_ex["tools"]) == 1
    namespaced = mcp_ex["tools"][0]["name"]
    assert namespaced.startswith("mcp__")
    assert namespaced.count("__") == 2
    assert namespaced.endswith("__get_weather")
    schema = mcp_ex["tools"][0]["inputSchema"]
    assert schema["type"] == "object"
    assert "city" in schema["properties"]
    assert schema["required"] == ["city"]
    assert mcp_ex["expected_calls"][0]["name"] == namespaced
    assistant_call = mcp_ex["messages"][2]["tool_calls"][0]
    assert assistant_call["name"] == namespaced
    assert assistant_call["arguments"] == {"city": "Berlin"}

    # Formatted MCP example renders cleanly with <tools> and <tool_call>.
    formatted_mcp = format_chat_example(mcp_ex["messages"], tools=mcp_ex["tools"])
    assert namespaced in formatted_mcp
    assert "inputSchema" in formatted_mcp

    # MCP resource read/list pattern
    res_ex = augment_to_mcp_or_skill(base_example, random.Random(11), mode="mcp_resource")
    res_tool_names = [t["name"] for t in res_ex["tools"]]
    assert any(n.startswith("mcp__") and n.endswith("__read_resource") for n in res_tool_names)
    assert any(n.startswith("mcp__") and n.endswith("__list_resources") for n in res_tool_names)
    assert any(
        tc["name"].endswith("__read_resource")
        for m in res_ex["messages"]
        if m["role"] == "assistant"
        for tc in m.get("tool_calls", [])
    )

    # Skill routing progressive disclosure
    skill_ex = augment_to_mcp_or_skill(base_example, random.Random(13), mode="skill_route")
    skill_tool_names = [t.get("name") or t["function"]["name"] for t in skill_ex["tools"]]
    assert "read_skill" in skill_tool_names

    assistant_calls = [
        tc["name"]
        for m in skill_ex["messages"]
        if m["role"] == "assistant"
        for tc in m.get("tool_calls", [])
    ]
    assert len(assistant_calls) >= 2
    assert assistant_calls[0] == "read_skill"
    assert assistant_calls[1] == "get_weather"
    assert skill_ex["expected_calls"][0]["name"] == "read_skill"
    assert skill_ex["expected_calls"][1]["name"] == "get_weather"

    # Simulated instructions appear in <tool_response> turn right after read_skill.
    first_tool_idx = next(i for i, m in enumerate(skill_ex["messages"]) if m["role"] == "tool")
    assert "get_weather" in skill_ex["messages"][first_tool_idx]["content"]

    with pytest.raises(ValueError):
        augment_to_mcp_or_skill(base_example, random.Random(0), mode="unknown_mode")


def test_normalize_tool_record_handles_all_three_schemas() -> None:
    # 1. Hermes function-calling-v1 schema
    hermes_row = {
        "id": "h-101",
        "conversations": [
            {
                "from": "system",
                "value": (
                    "You are a function calling AI model.\n"
                    "<tools>\n"
                    + json.dumps(SAMPLE_TOOLS[0])
                    + "\n</tools>"
                ),
            },
            {"from": "human", "value": "Weather in Rome?"},
            {
                "from": "gpt",
                "value": '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Rome"}}\n</tool_call>',
            },
            {"from": "tool", "value": '<tool_response>\n{"temp_c": 24}\n</tool_response>'},
            {"from": "gpt", "value": "Rome is 24C."},
        ],
    }
    hermes_rec = normalize_tool_record("NousResearch/hermes-function-calling-v1", hermes_row)
    assert hermes_rec is not None
    assert hermes_rec["id"] == "hermes:h-101"
    assert len(hermes_rec["tools"]) == 1
    assert hermes_rec["tools"][0]["function"]["name"] == "get_weather"
    assert hermes_rec["expected_calls"] == [{"name": "get_weather", "arguments": {"city": "Rome"}}]
    assert hermes_rec["should_abstain"] is False
    assert hermes_rec["messages"][3]["role"] == "tool"
    assert "<tool_response>" not in hermes_rec["messages"][3]["content"]

    # 2. ToolACE schema (parallel calls + type: dict normalization)
    toolace_row = {
        "system": (
            "You are an expert in composing functions.\n"
            "Here is a list of functions in JSON format that you can invoke:\n"
            '[{"name": "get_weather", "description": "Get weather", '
            '"parameters": {"type": "dict", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]'
        ),
        "conversations": [
            {"from": "user", "value": "Compare weather in Oslo and Lisbon."},
            {"from": "assistant", "value": '[get_weather(city="Oslo"), get_weather(city="Lisbon")]'},
            {"from": "tool", "value": '[{"temp_c": 5}, {"temp_c": 22}]'},
            {"from": "assistant", "value": "Oslo is 5C and Lisbon is 22C."},
        ],
    }
    toolace_rec = normalize_tool_record("Team-ACE/ToolACE", toolace_row)
    assert toolace_rec is not None
    assert toolace_rec["id"].startswith("toolace:")
    assert toolace_rec["tools"][0]["function"]["parameters"]["type"] == "object"
    assert toolace_rec["expected_calls"] == [
        {"name": "get_weather", "arguments": {"city": "Oslo"}},
        {"name": "get_weather", "arguments": {"city": "Lisbon"}},
    ]
    assert toolace_rec["should_abstain"] is False

    # 3. Glaive function-calling-v2 schema (tool call)
    glaive_row = {
        "system": (
            "SYSTEM: You are a helpful assistant with access to the following functions. Use them if required -\n"
            + json.dumps(
                {
                    "name": "get_weather",
                    "description": "Get weather for a location.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                }
            )
        ),
        "chat": (
            "USER: What is the weather in Madrid?\n\n"
            'ASSISTANT: <functioncall> {"name": "get_weather", "arguments": \'{"city": "Madrid"}\'} <|endoftext|>\n\n'
            'FUNCTION RESPONSE: {"temp_c": 27}\n\n'
            "ASSISTANT: It is 27C in Madrid. <|endoftext|>"
        ),
    }
    glaive_rec = normalize_tool_record("glaiveai/glaive-function-calling-v2", glaive_row)
    assert glaive_rec is not None
    assert glaive_rec["id"].startswith("glaive:")
    assert len(glaive_rec["tools"]) == 1
    assert glaive_rec["expected_calls"] == [{"name": "get_weather", "arguments": {"city": "Madrid"}}]
    assert glaive_rec["should_abstain"] is False

    # 4. Glaive no-tool abstention row
    glaive_abstain_row = {
        "system": (
            "SYSTEM: You are a helpful assistant with access to the following functions. Use them if required -\n"
            + json.dumps(
                {
                    "name": "get_weather",
                    "description": "Get weather for a location.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                }
            )
        ),
        "chat": (
            "USER: Write a haiku about autumn.\n\n"
            "ASSISTANT: Crisp leaves drift slowly, golden light paints quiet streets, winter waits nearby. <|endoftext|>"
        ),
    }
    abstain_rec = normalize_tool_record("glaive-function-calling-v2", glaive_abstain_row)
    assert abstain_rec is not None
    assert abstain_rec["expected_calls"] == []
    assert abstain_rec["should_abstain"] is True
    assert len(abstain_rec["tools"]) == 1

    # Unknown dataset raises ValueError
    with pytest.raises(ValueError):
        normalize_tool_record("unknown/dataset", {})


def test_hermes_parallel_tool_response_blocks_preserved() -> None:
    row = {
        "id": "h-parallel",
        "conversations": [
            {"from": "human", "value": "Fetch two items."},
            {
                "from": "gpt",
                "value": (
                    '<tool_call>\n{"name": "f", "arguments": {"i": 1}}\n</tool_call>\n'
                    '<tool_call>\n{"name": "f", "arguments": {"i": 2}}\n</tool_call>'
                ),
            },
            {
                "from": "tool",
                "value": (
                    '<tool_response>\n{"r":1}\n</tool_response>\n'
                    '<tool_response>\n{"r":2}\n</tool_response>'
                ),
            },
            {"from": "gpt", "value": "Done."},
        ],
    }
    rec = normalize_tool_record("NousResearch/hermes-function-calling-v1", row)
    assert rec is not None
    tool_msg = next(m for m in rec["messages"] if m["role"] == "tool")
    assert '{"r":1}' in tool_msg["content"]
    assert '{"r":2}' in tool_msg["content"]
    assert "<tool_response>" not in tool_msg["content"]
    assert "</tool_response>" not in tool_msg["content"]


def test_jinja2_python_parity_unicode_punctuation_and_json_string_args() -> None:
    from jinja2.sandbox import SandboxedEnvironment

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search User's café <x> & more",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]
    messages = [
        {"role": "system", "content": "Help the user."},
        {"role": "user", "content": "Find User's café <x> & y"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "name": "search",
                    "arguments": {"query": "User's café <x> & y"},
                },
                {
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": '{"query": "User\'s café <x> & y"}',
                    },
                },
                {
                    "name": "search",
                    "arguments": "",
                },
            ],
        },
        {"role": "tool", "content": '{"hits": 1}'},
        {"role": "assistant", "content": "Found 1 result."},
    ]

    py_out = format_chat_example(messages, tools=tools)
    env = SandboxedEnvironment()
    j2_out = env.from_string(NON_THINKING_CHAT_TEMPLATE).render(
        messages=messages,
        tools=tools,
        add_generation_prompt=False,
    )
    assert j2_out == py_out
    assert "&lt;" not in j2_out
    assert "&gt;" not in j2_out
    assert "&amp;" not in j2_out

    # Ensure every emitted <tool_call> block parses cleanly as valid JSON with dict arguments.
    blocks = re.findall(r"<tool_call>\n(.*?)\n</tool_call>", py_out, flags=re.DOTALL)
    # First <tool_call> is the placeholder schema inside the system prompt.
    call_blocks = blocks[1:]
    assert len(call_blocks) == 3
    for blk in call_blocks:
        parsed = json.loads(blk)
        assert parsed["name"] == "search"
        assert isinstance(parsed["arguments"], dict)
    assert call_blocks[0] and json.loads(call_blocks[0])["arguments"]["query"] == "User's café <x> & y"
    assert json.loads(call_blocks[1])["arguments"]["query"] == "User's café <x> & y"
    assert json.loads(call_blocks[2])["arguments"] == {}


def test_mcp_resource_and_auto_preserve_abstention() -> None:
    abstain_example = {
        "id": "glaive:abstain_1",
        "messages": [
            {"role": "system", "content": "Use tools only when required."},
            {"role": "user", "content": "Tell me a short poem."},
            {"role": "assistant", "content": "Leaves fall gently down."},
        ],
        "tools": SAMPLE_TOOLS,
        "expected_calls": [],
        "should_abstain": True,
    }

    res_out = augment_to_mcp_or_skill(abstain_example, random.Random(3), mode="mcp_resource")
    assert res_out["should_abstain"] is True
    assert res_out["expected_calls"] == []
    assert res_out["augmentation"] == "none"
    assert len(res_out["messages"]) == len(abstain_example["messages"])

    for seed in range(25):
        auto_out = augment_to_mcp_or_skill(abstain_example, random.Random(seed), mode="auto")
        assert auto_out["should_abstain"] is True
        assert auto_out["expected_calls"] == []
        assert all(m["role"] != "tool" for m in auto_out["messages"])


def test_skill_route_preserves_uniform_tool_schema_style() -> None:
    # OpenAPI input -> read_skill wrapped in {"type": "function", "function": ...}
    openapi_example = {
        "id": "hermes:openapi_1",
        "messages": [
            {"role": "system", "content": "Helpful."},
            {"role": "user", "content": "Weather in Berlin?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"name": "get_weather", "arguments": {"city": "Berlin"}}],
            },
            {"role": "tool", "content": '{"temp_c": 14}'},
            {"role": "assistant", "content": "14C."},
        ],
        "tools": SAMPLE_TOOLS,
        "expected_calls": [{"name": "get_weather", "arguments": {"city": "Berlin"}}],
        "should_abstain": False,
    }
    openapi_out = augment_to_mcp_or_skill(openapi_example, random.Random(1), mode="skill_route")
    assert len(openapi_out["tools"]) == 2
    assert all(set(t.keys()) == {"type", "function"} for t in openapi_out["tools"])
    assert any(t["function"]["name"] == "read_skill" for t in openapi_out["tools"])

    # Flat MCP input -> read_skill uses flat {"name", "description", "inputSchema"}
    mcp_example = {
        "id": "hermes:mcp_1",
        "messages": [
            {"role": "system", "content": "Helpful."},
            {"role": "user", "content": "Weather in Berlin?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"name": "mcp__weather__get_weather", "arguments": {"city": "Berlin"}}],
            },
            {"role": "tool", "content": '{"temp_c": 14}'},
            {"role": "assistant", "content": "14C."},
        ],
        "tools": [
            {
                "name": "mcp__weather__get_weather",
                "description": "Fetch weather.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }
        ],
        "expected_calls": [{"name": "mcp__weather__get_weather", "arguments": {"city": "Berlin"}}],
        "should_abstain": False,
    }
    mcp_out = augment_to_mcp_or_skill(mcp_example, random.Random(2), mode="skill_route")
    assert len(mcp_out["tools"]) == 2
    assert all(set(t.keys()) == {"name", "description", "inputSchema"} for t in mcp_out["tools"])
    assert any(t["name"] == "read_skill" for t in mcp_out["tools"])


def test_glaive_functioncall_parses_with_trailing_braces() -> None:
    row = {
        "system": (
            "SYSTEM: You are a helpful assistant with access to the following functions. Use them if required -\n"
            + json.dumps(
                {
                    "name": "f",
                    "description": "Do f.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                }
            )
        ),
        "chat": (
            "USER: Run f.\n\n"
            'ASSISTANT: <functioncall> {"name":"f","arguments":{}} note {x} <|endoftext|>'
        ),
    }
    rec = normalize_tool_record("glaiveai/glaive-function-calling-v2", row)
    assert rec is not None
    assert rec["expected_calls"] == [{"name": "f", "arguments": {}}]
    assert rec["should_abstain"] is False
    assistant_msg = next(m for m in rec["messages"] if m["role"] == "assistant")
    assert assistant_msg["tool_calls"] == [{"name": "f", "arguments": {}}]
    assert assistant_msg["content"] == "note {x}"
