"""Tests for Task 11: math/tool verifiers, Stage 3a DPO, and Stage 3b GRPO trainers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import torch

from omni_llm.model.configuration_omni import OmniConfig
from omni_llm.model.modeling_omni import OmniForCausalLM
from omni_llm.training.checkpoint import find_latest_checkpoint, load_checkpoint
from omni_llm.training.dpo import compute_dpo_loss, run_dpo
from omni_llm.training.grpo import compute_group_advantages, run_grpo
from omni_llm.training.verifiers import (
    extract_math_answer,
    parse_tool_calls,
    verify_math_reward,
    verify_tool_reward,
)

_TINY_YAML = Path(__file__).resolve().parent.parent / "configs" / "tiny.yaml"


def _make_tiny_model(seed: int = 7) -> OmniForCausalLM:
    torch.manual_seed(seed)
    config = OmniConfig.from_yaml(_TINY_YAML)
    return OmniForCausalLM(config)


class _DummyTokenizer:
    """Minimal deterministic tokenizer for synthetic GRPO rollout tests."""

    eos_token_id: int | None = None

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self._idx = 0

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        text = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        return text


def test_math_verifier_boxed_and_hash_equivalence() -> None:
    assert extract_math_answer(r"Therefore the answer is \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
    assert extract_math_answer(r"First \boxed{3}, then actually \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
    assert extract_math_answer("Work...\n#### 42\n") == "42"
    assert extract_math_answer("No final marker here.") is None

    assert verify_math_reward(r"So we get \boxed{\frac{1}{2}}.", "0.5") == pytest.approx(1.0)
    assert verify_math_reward(r"Final: \boxed{2/4}", "0.5") == pytest.approx(1.0)
    assert verify_math_reward("Step 1\n#### 42", "42") == pytest.approx(1.0)
    assert verify_math_reward("Step 1\n#### 41", "42") == pytest.approx(0.0)
    assert verify_math_reward("No answer at all", "42") == pytest.approx(0.0)

    # Pathological input must never crash or hang.
    pathological = r"\boxed{" + ("(" * 400) + "x" + (")" * 400) + "}"
    assert verify_math_reward(pathological, "1") == pytest.approx(0.0)
    assert verify_math_reward(r"\boxed{9**9**9**9}", "1") == pytest.approx(0.0)
    # Fix Round 1 regressions: hardened AST/power/dot/underscore guards.
    assert verify_math_reward(r"\boxed{__import__('os')}", "1") == pytest.approx(0.0)
    assert verify_math_reward(r"\boxed{9**(99*99)}", "1") == pytest.approx(0.0)
    assert verify_math_reward(r"\boxed{x.y}", "1") == pytest.approx(0.0)
    assert verify_math_reward(r"\boxed{x**2 + y**2}", "y**2 + x**2") == pytest.approx(1.0)


def test_tool_verifier_valid_mcp_call_and_abstention() -> None:
    mcp_tools = [
        {
            "name": "mcp__github__search_issues",
            "description": "Search GitHub issues",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "open_only": {"type": "boolean"},
                },
                "required": ["query", "limit"],
            },
        }
    ]
    openapi_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "units": {"type": "string"},
                    },
                    "required": ["city"],
                },
            },
        }
    ]

    valid_completion = (
        '<tool_call>\n'
        '{"name": "mcp__github__search_issues", '
        '"arguments": {"query": "router bias", "limit": 5, "open_only": true}}\n'
        '</tool_call>'
    )
    res_ok = verify_tool_reward(
        completion=valid_completion,
        tools=mcp_tools,
        expected_calls=[{"name": "mcp__github__search_issues", "arguments": {"query": "router bias", "limit": 5}}],
        should_abstain=False,
    )
    assert res_ok["reward"] == pytest.approx(1.0)
    assert res_ok["json_valid"] is True
    assert res_ok["name_match"] is True
    assert res_ok["args_valid"] is True
    assert res_ok["abstained_correctly"] is False

    # OpenAPI schema validation works cleanly as well.
    res_openapi = verify_tool_reward(
        completion='<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>',
        tools=openapi_tools,
        expected_calls=[{"name": "get_weather", "arguments": {"city": "Paris"}}],
        should_abstain=False,
    )
    assert res_openapi["reward"] == pytest.approx(1.0)
    assert res_openapi["json_valid"] is True
    assert res_openapi["name_match"] is True
    assert res_openapi["args_valid"] is True

    # Invalid argument type (boolean passed where integer required) fails args_valid.
    bad_type = (
        '<tool_call>{"name": "mcp__github__search_issues", '
        '"arguments": {"query": "bug", "limit": true}}</tool_call>'
    )
    res_bad_type = verify_tool_reward(
        completion=bad_type,
        tools=mcp_tools,
        expected_calls=[{"name": "mcp__github__search_issues"}],
        should_abstain=False,
    )
    assert res_bad_type["json_valid"] is True
    assert res_bad_type["name_match"] is True
    assert res_bad_type["args_valid"] is False
    assert float(res_bad_type["reward"]) < 1.0

    # Proper no-call abstention scores 1.0.
    res_abstain = verify_tool_reward(
        completion="I do not need a tool to answer that. The capital of France is Paris.",
        tools=mcp_tools,
        expected_calls=[],
        should_abstain=True,
    )
    assert res_abstain["reward"] == pytest.approx(1.0)
    assert res_abstain["json_valid"] is True
    assert res_abstain["abstained_correctly"] is True

    # Spurious call when should_abstain=True scores 0.0.
    res_spurious = verify_tool_reward(
        completion=valid_completion,
        tools=mcp_tools,
        expected_calls=[],
        should_abstain=True,
    )
    assert res_spurious["reward"] == pytest.approx(0.0)
    assert res_spurious["abstained_correctly"] is False


def test_tool_verifier_survives_malformed_and_nested_json() -> None:
    tools = [
        {
            "name": "x",
            "inputSchema": {
                "type": "object",
                "properties": {"a": {"type": "array"}},
                "required": ["a"],
            },
        }
    ]
    cases = [
        '<tool_call>{"name": "x", "arguments": {"a": [1,',
        '<tool_call>{"name": "x", "arguments": {"a": [1, 2]}}',
        '<tool_call>{not valid json}</tool_call>',
        'Here is some prose. <tool_call>{"name": "x", "arguments": {"a": [1, 2]}}</tool_call> trailing <tool_call>{broken',
        'Extra prose before </tool_call> orphan closing tag.',
        '<tool_call>{"name": "x", "arguments": {"a": {"nested": ' + ('{"b":' * 20) + '1' + ('}' * 20) + '}}}</tool_call>',
    ]
    for idx, text in enumerate(cases):
        parsed, all_valid = parse_tool_calls(text)
        assert isinstance(parsed, list)
        res = verify_tool_reward(
            completion=text,
            tools=tools,
            expected_calls=[{"name": "x", "arguments": {"a": [1]}}],
            should_abstain=False,
        )
        assert isinstance(res["reward"], float)
        assert 0.0 <= res["reward"] <= 1.0
        if idx < 5:
            assert all_valid is False
            assert res["json_valid"] is False
        else:
            # Valid deeply nested JSON parses cleanly without raising, fails array type check.
            assert all_valid is True
            assert res["json_valid"] is True
            assert res["args_valid"] is False


def test_dpo_loss_and_trainer_step(tmp_path: Path) -> None:
    ref_c = torch.tensor([-1.5, -2.2], dtype=torch.float32)
    ref_r = torch.tensor([-3.0, -0.8], dtype=torch.float32)
    loss_eq = compute_dpo_loss(ref_c.clone(), ref_r.clone(), ref_c, ref_r, beta=0.1)
    assert math.isclose(float(loss_eq.item()), math.log(2.0), rel_tol=1e-6, abs_tol=1e-6)

    # Choosing the preferred completion more strongly than ref decreases loss below log(2).
    loss_better = compute_dpo_loss(ref_c + 1.0, ref_r - 1.0, ref_c, ref_r, beta=0.1)
    assert float(loss_better.item()) < math.log(2.0)

    model = _make_tiny_model(seed=11)
    vocab = model.config.vocab_size
    torch.manual_seed(123)
    pairs: list[dict[str, Any]] = []
    for _ in range(2):
        prompt = torch.randint(0, vocab, (4,), dtype=torch.long)
        chosen_resp = torch.randint(0, vocab, (5,), dtype=torch.long)
        rejected_resp = torch.randint(0, vocab, (5,), dtype=torch.long)
        chosen_ids = torch.cat([prompt, chosen_resp], dim=0)
        rejected_ids = torch.cat([prompt, rejected_resp], dim=0)
        chosen_labels = chosen_ids.clone()
        chosen_labels[: prompt.numel()] = -100
        rejected_labels = rejected_ids.clone()
        rejected_labels[: prompt.numel()] = -100
        pairs.append(
            {
                "chosen_input_ids": chosen_ids,
                "rejected_input_ids": rejected_ids,
                "chosen_labels": chosen_labels,
                "rejected_labels": rejected_labels,
            }
        )

    out_dir = tmp_path / "dpo_ckpt"
    summary = run_dpo(
        model=model,
        pairs_iter=iter(pairs),
        output_dir=out_dir,
        max_steps=2,
        beta=0.1,
        lr=5e-6,
    )
    assert summary["steps_run"] == 2
    assert len(summary["loss_history"]) == 2
    assert all(math.isfinite(x) for x in summary["loss_history"])
    # Step 0 has policy == ref before update, so its DPO loss should be log(2).
    assert math.isclose(summary["dpo_loss_history"][0], math.log(2.0), rel_tol=1e-4, abs_tol=1e-4)

    latest = find_latest_checkpoint(out_dir)
    assert latest is not None
    state = load_checkpoint(latest, model=_make_tiny_model(seed=0))
    assert int(state["step"]) == 2


def test_grpo_group_advantages_and_trainer_step(tmp_path: Path) -> None:
    adv_uniform = compute_group_advantages([1.0, 1.0, 1.0, 1.0])
    assert torch.allclose(adv_uniform, torch.zeros(4))

    adv_mixed = compute_group_advantages([0.0, 1.0, 0.0, 1.0])
    assert math.isclose(float(adv_mixed.mean().item()), 0.0, abs_tol=1e-6)
    assert float(adv_mixed[1].item()) > 0.0
    assert float(adv_mixed[0].item()) < 0.0

    model = _make_tiny_model(seed=19)
    vocab = model.config.vocab_size
    torch.manual_seed(77)

    math_tokenizer = _DummyTokenizer(
        [
            r"Computing... \boxed{\frac{1}{2}}",
            r"Wrong... \boxed{3}",
        ]
    )
    tool_tokenizer = _DummyTokenizer(
        [
            '<tool_call>{"name": "mcp__search__find", "arguments": {"q": "omni"}}</tool_call>',
            '<tool_call>{"name": "mcp__search__find", "arguments": {"q": [broken',
        ]
    )
    prompts: list[dict[str, Any]] = [
        {
            "task": "math",
            "input_ids": torch.randint(0, vocab, (4,), dtype=torch.long),
            "gold_answer": "0.5",
            "tokenizer": math_tokenizer,
        },
        {
            "task": "tool",
            "input_ids": torch.randint(0, vocab, (4,), dtype=torch.long),
            "tools": [
                {
                    "name": "mcp__search__find",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                        "required": ["q"],
                    },
                }
            ],
            "expected_calls": [{"name": "mcp__search__find", "arguments": {"q": "omni"}}],
            "should_abstain": False,
            "tokenizer": tool_tokenizer,
        },
    ]

    out_dir = tmp_path / "grpo_ckpt"
    summary = run_grpo(
        model=model,
        prompts_iter=iter(prompts),
        output_dir=out_dir,
        max_steps=2,
        group_size=4,
        kl_coef=0.02,
        num_loops=2,
        max_new_tokens=6,
    )
    assert summary["steps_run"] == 2
    assert len(summary["loss_history"]) == 2
    assert all(math.isfinite(x) for x in summary["loss_history"])
    assert len(summary["reward_history"]) == 2
    assert summary["checkpoint_path"] is not None

    latest = find_latest_checkpoint(out_dir)
    assert latest is not None
    state = load_checkpoint(latest, model=_make_tiny_model(seed=0))
    assert int(state["step"]) == 2


def test_grpo_eos_truncation_and_ref_model_kl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_tiny_model(seed=31)
    ref_model = _make_tiny_model(seed=99)
    eos_id = 3
    good_tok = 7
    after_eos_tok = 9
    prompt_ids = torch.tensor([1, 2, 4, 5], dtype=torch.long)

    # Sequence 0 has EOS before `after_eos_tok`; sequence 1 has no EOS.
    fake_sequences = torch.tensor(
        [
            [1, 2, 4, 5, good_tok, eos_id, after_eos_tok],
            [1, 2, 4, 5, good_tok, 8, 6],
        ],
        dtype=torch.long,
    )
    monkeypatch.setattr(model, "generate_tokens", lambda **kwargs: fake_sequences.clone())

    decoded_inputs: list[list[int]] = []

    def _decode_fn(token_ids: list[int]) -> str:
        decoded_inputs.append(list(token_ids))
        # If token after EOS leaked into decoding, it would flip the reward to 0.0.
        if after_eos_tok in token_ids:
            return r"\boxed{999}"
        return r"\boxed{1}" if token_ids == [good_tok] else r"\boxed{0}"

    prompts = [
        {
            "task": "math",
            "input_ids": prompt_ids,
            "gold_answer": "1",
            "eos_token_id": eos_id,
            "decode_fn": _decode_fn,
        }
    ]

    summary = run_grpo(
        model=model,
        prompts_iter=iter(prompts),
        output_dir=tmp_path / "grpo_ref_ckpt",
        max_steps=1,
        group_size=2,
        kl_coef=0.02,
        num_loops=2,
        max_new_tokens=3,
        ref_model=ref_model,
    )
    assert decoded_inputs == [[good_tok], [good_tok, 8, 6]]
    assert summary["reward_history"] == [pytest.approx(0.5)]
    assert summary["kl_history"][0] > 0.0


def test_math_verifier_raw_gsm8k_and_numinamath_gold_answers() -> None:
    assert verify_math_reward("Reasoning...\n#### 42", "Step 1: 6*7=42\n#### 42") == pytest.approx(1.0)
    assert verify_math_reward(r"Final: \boxed{42}", "Step 1: 6*7=42\n#### 42") == pytest.approx(1.0)
    assert verify_math_reward(r"Thus \boxed{\frac{1}{2}}", r"Detailed proof...\n\boxed{0.5}") == pytest.approx(1.0)
    assert verify_math_reward(r"Wrong \boxed{41}", "Step 1: 6*7=42\n#### 42") == pytest.approx(0.0)


def test_dpo_and_grpo_resume_grad_accum_and_ref_model(tmp_path: Path) -> None:
    vocab = 512
    torch.manual_seed(101)
    pairs = []
    for _ in range(8):
        p = torch.randint(0, vocab, (4,), dtype=torch.long)
        c = torch.cat([p, torch.randint(0, vocab, (4,), dtype=torch.long)])
        r = torch.cat([p, torch.randint(0, vocab, (4,), dtype=torch.long)])
        pairs.append({"chosen_input_ids": c, "rejected_input_ids": r, "prompt_len": 4})

    dpo_dir = tmp_path / "dpo_resume"
    ref_model = _make_tiny_model(seed=41)
    model_1 = _make_tiny_model(seed=41)
    res1 = run_dpo(
        model=model_1,
        pairs_iter=pairs,
        output_dir=dpo_dir,
        max_steps=1,
        grad_accum_steps=2,
        gradient_checkpointing=True,
        ref_model=ref_model,
    )
    assert res1["step"] == 1
    assert res1["steps_run"] == 1
    assert model_1.gradient_checkpointing is True

    # Resume to step 2 with fresh model + explicit ref_model.
    model_2 = _make_tiny_model(seed=99)
    res2 = run_dpo(
        model=model_2,
        pairs_iter=pairs,
        output_dir=dpo_dir,
        max_steps=2,
        grad_accum_steps=2,
        gradient_checkpointing=True,
        ref_model=ref_model,
    )
    assert res2["start_step"] == 1
    assert res2["step"] == 2
    assert res2["steps_run"] == 1
    assert res2["resumed_from"] == str(dpo_dir / "ckpt_step_1")
    assert len(res2["loss_history"]) == 1

    # GRPO resume + grad_accum_steps=2 + ref_model KL.
    prompts = [
        {
            "task": "math",
            "input_ids": torch.randint(0, vocab, (4,), dtype=torch.long),
            "gold_answer": "4",
            "decode_fn": lambda _ids, i=idx: "#### 4" if i % 2 == 0 else "#### 0",
        }
        for idx in range(6)
    ]
    grpo_dir = tmp_path / "grpo_resume"
    g_model_1 = _make_tiny_model(seed=51)
    g_ref = _make_tiny_model(seed=52)
    g1 = run_grpo(
        model=g_model_1,
        prompts_iter=prompts,
        output_dir=grpo_dir,
        max_steps=1,
        group_size=2,
        max_new_tokens=3,
        num_loops=1,
        grad_accum_steps=2,
        gradient_checkpointing=True,
        ref_model=g_ref,
    )
    assert g1["step"] == 1
    assert g1["steps_run"] == 1
    assert g1["kl_history"][0] > 0.0

    g_model_2 = _make_tiny_model(seed=99)
    g2 = run_grpo(
        model=g_model_2,
        prompts_iter=prompts,
        output_dir=grpo_dir,
        max_steps=2,
        group_size=2,
        max_new_tokens=3,
        num_loops=1,
        grad_accum_steps=2,
        gradient_checkpointing=True,
        ref_model=g_ref,
    )
    assert g2["start_step"] == 1
    assert g2["step"] == 2
    assert g2["steps_run"] == 1
    assert g2["resumed_from"] == str(grpo_dir / "ckpt_step_1")
    assert g2["kl_history"][0] > 0.0
