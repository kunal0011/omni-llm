from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from omni_llm.eval import (
    GateReport,
    check_base_gate,
    check_instruct_gate,
    compute_perplexity,
    evaluate_tool_compliance,
    run_loop_ablation,
)
from omni_llm.model.configuration_omni import OmniConfig
from omni_llm.model.modeling_omni import OmniForCausalLM

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def _make_tiny_model(seed: int = 0) -> OmniForCausalLM:
    torch.manual_seed(seed)
    cfg = OmniConfig.from_yaml(CONFIGS_DIR / "tiny.yaml")
    return OmniForCausalLM(cfg)


def test_perplexity_positive_and_finite() -> None:
    model = _make_tiny_model(seed=42)
    model.train()  # Verify compute_perplexity restores training mode in finally.

    batch = torch.randint(0, model.config.vocab_size, (2, 12))

    # Compute reference lm_loss directly in eval mode.
    model.eval()
    with torch.no_grad():
        ref_out = model(input_ids=batch, labels=batch)
    assert ref_out.lm_loss is not None
    expected_ppl = math.exp(float(ref_out.lm_loss.item()))

    model.train()
    ppl = compute_perplexity(model, [batch])

    assert model.training is True
    assert math.isfinite(ppl)
    assert ppl > 0.0
    assert ppl == pytest.approx(expected_ppl, rel=1e-6, abs=1e-6)

    # Verify explicit num_loops works and computes token-weighted mean across unequal batches.
    batch_b = torch.randint(0, model.config.vocab_size, (1, 20))
    model.eval()
    with torch.no_grad():
        out_a = model(input_ids=batch, labels=batch, num_loops=1)
        out_b = model(input_ids=batch_b, labels=batch_b, num_loops=1)
    assert out_a.lm_loss is not None and out_b.lm_loss is not None
    n_a = batch.shape[0] * (batch.shape[1] - 1)
    n_b = batch_b.shape[0] * (batch_b.shape[1] - 1)
    weighted_loss = (float(out_a.lm_loss.item()) * n_a + float(out_b.lm_loss.item()) * n_b) / (
        n_a + n_b
    )
    expected_weighted_ppl = math.exp(weighted_loss)

    model.train()
    multi_ppl = compute_perplexity(model, [batch, batch_b], num_loops=1)
    assert model.training is True
    assert multi_ppl == pytest.approx(expected_weighted_ppl, rel=1e-6, abs=1e-6)


def test_perplexity_restores_mode_on_error_and_rejects_empty() -> None:
    model = _make_tiny_model(seed=7)
    model.train()

    with pytest.raises(ValueError):
        compute_perplexity(model, [])
    assert model.training is True

    too_short = torch.randint(0, model.config.vocab_size, (1, 1))
    with pytest.raises(ValueError):
        compute_perplexity(model, [too_short])
    assert model.training is True


def test_tool_eval_computes_exact_compliance_rates() -> None:
    examples = [
        {
            "id": "valid_call",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "expected_calls": [{"name": "get_weather", "arguments": {"city": "Tokyo"}}],
            "should_abstain": False,
        },
        {
            "id": "valid_skill_route",
            "augmentation": "skill_route",
            "skill_name": "deploy_workflow",
            "tools": [
                {
                    "name": "read_skill",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}},
                        "required": ["name"],
                    },
                }
            ],
            "expected_calls": [
                {"name": "read_skill", "arguments": {"name": "deploy_workflow"}}
            ],
            "should_abstain": False,
        },
        {
            "id": "valid_abstention",
            "tools": [
                {
                    "name": "get_weather",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                }
            ],
            "expected_calls": [],
            "should_abstain": True,
        },
        {
            "id": "broken_json",
            "tools": [
                {
                    "name": "search_docs",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                }
            ],
            "expected_calls": [{"name": "search_docs", "arguments": {"query": "omni"}}],
            "should_abstain": False,
        },
    ]

    outputs = {
        "valid_call": '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>',
        "valid_skill_route": '<tool_call>\n{"name": "read_skill", "arguments": {"name": "deploy_workflow"}}\n</tool_call>',
        "valid_abstention": "I cannot answer that using the available tools.",
        "broken_json": "<tool_call>{not valid json</tool_call>",
    }

    rates = evaluate_tool_compliance(examples, generate_fn=lambda ex: outputs[ex["id"]])

    assert set(rates.keys()) == {
        "json_valid_rate",
        "name_match_rate",
        "args_valid_rate",
        "abstention_rate",
        "skill_route_rate",
    }
    # 3 of 4 examples have valid JSON/formatting (valid_call, valid_skill_route, valid_abstention).
    assert rates["json_valid_rate"] == pytest.approx(3 / 4)
    # 2 of 3 non-abstention tool-call examples match expected tool name and schema args.
    assert rates["name_match_rate"] == pytest.approx(2 / 3)
    assert rates["args_valid_rate"] == pytest.approx(2 / 3)
    # 1 of 1 abstention examples abstained properly.
    assert rates["abstention_rate"] == pytest.approx(1.0)
    # 1 of 1 skill-route examples routed properly.
    assert rates["skill_route_rate"] == pytest.approx(1.0)


def test_tool_eval_empty_returns_zero_rates() -> None:
    rates = evaluate_tool_compliance([], generate_fn=lambda ex: "")
    assert rates == {
        "json_valid_rate": 0.0,
        "name_match_rate": 0.0,
        "args_valid_rate": 0.0,
        "abstention_rate": 0.0,
        "skill_route_rate": 0.0,
    }


def test_loop_ablation_reports_all_three_counts() -> None:
    model = _make_tiny_model(seed=11)
    model.train()  # Verify run_loop_ablation restores training mode in finally.

    eval_batches = [
        torch.randint(0, model.config.vocab_size, (2, 10)),
        torch.randint(0, model.config.vocab_size, (2, 14)),
    ]

    results = run_loop_ablation(model, eval_batches, loop_counts=(1, 2, 3))

    assert model.training is True
    assert set(results.keys()) == {1, 2, 3}
    for k in (1, 2, 3):
        entry = results[k]
        assert set(entry.keys()) == {"ppl", "latency_ms", "tokens_per_sec"}
        assert math.isfinite(entry["ppl"]) and entry["ppl"] > 0.0
        assert math.isfinite(entry["latency_ms"]) and entry["latency_ms"] > 0.0
        assert math.isfinite(entry["tokens_per_sec"]) and entry["tokens_per_sec"] > 0.0
        expected_ppl = compute_perplexity(model, eval_batches, num_loops=k)
        assert entry["ppl"] == pytest.approx(expected_ppl, rel=1e-6, abs=1e-6)


def test_loop_ablation_warmup_and_single_eval_toggle() -> None:
    model = _make_tiny_model(seed=19)
    model.train()

    eval_batches = [
        torch.randint(0, model.config.vocab_size, (2, 8)),
        torch.randint(0, model.config.vocab_size, (2, 12)),
    ]

    forward_calls: list[int | None] = []
    orig_forward = model.forward

    def _counting_forward(*args, **kwargs):
        forward_calls.append(kwargs.get("num_loops"))
        return orig_forward(*args, **kwargs)

    train_calls: list[bool] = []
    orig_train = model.train

    def _counting_train(mode: bool = True):
        train_calls.append(mode)
        return orig_train(mode)

    model.forward = _counting_forward  # type: ignore[method-assign]
    model.train = _counting_train  # type: ignore[method-assign]
    try:
        results = run_loop_ablation(model, eval_batches, loop_counts=(1, 2, 3))
    finally:
        model.forward = orig_forward  # type: ignore[method-assign]
        model.train = orig_train  # type: ignore[method-assign]

    assert model.training is True
    assert set(results.keys()) == {1, 2, 3}
    # 1 warmup + 2 eval batches = 3 forward calls per loop count.
    assert forward_calls == [1, 1, 1, 2, 2, 2, 3, 3, 3]
    # model.eval() (train(False)) once on entry and model.train(True) once in finally.
    assert train_calls == [False, True]

    # Error path still restores model.training.
    with pytest.raises(ValueError):
        run_loop_ablation(model, [torch.randint(0, model.config.vocab_size, (1, 1))])
    assert model.training is True


def test_base_and_instruct_gates_pass_and_fail_thresholds() -> None:
    # Base gate: passing case.
    base_ok = check_base_gate(
        {"ppl_1x": 11.0, "ppl_3x": 10.0},
        seed_ppl=9.0,  # 1.25 * 9.0 = 11.25 >= 10.0
        step0_ppl=12.0,  # 10.0 < 12.0
    )
    assert isinstance(base_ok, GateReport)
    assert base_ok.passed is True
    assert base_ok.failures == []

    # Base gate: exact boundary pass for ppl_3x == ppl_1x and ppl_3x == 1.25 * seed_ppl.
    base_boundary = check_base_gate(
        {"ppl_1x": 10.0, "ppl_3x": 10.0},
        seed_ppl=8.0,  # 1.25 * 8.0 = 10.0
        step0_ppl=10.1,
    )
    assert base_boundary.passed is True

    # Base gate: fails when ppl_3x > ppl_1x.
    base_loop_regress = check_base_gate(
        {"ppl_1x": 9.5, "ppl_3x": 10.0},
        seed_ppl=9.0,
        step0_ppl=12.0,
    )
    assert base_loop_regress.passed is False
    assert any("ppl_1x" in f for f in base_loop_regress.failures)

    # Base gate: fails when ppl_3x > 1.25 * seed_ppl.
    base_seed_regress = check_base_gate(
        {"ppl_1x": 12.0, "ppl_3x": 11.5},
        seed_ppl=9.0,  # 1.25 * 9.0 = 11.25 < 11.5
        step0_ppl=12.0,
    )
    assert base_seed_regress.passed is False
    assert any("seed_ppl" in f for f in base_seed_regress.failures)

    # Base gate: fails when ppl_3x >= step0_ppl (strict inequality).
    base_step0_tie = check_base_gate(
        {"ppl_1x": 13.0, "ppl_3x": 12.0},
        seed_ppl=10.0,
        step0_ppl=12.0,
    )
    assert base_step0_tie.passed is False
    assert any("step0_ppl" in f for f in base_step0_tie.failures)

    # Instruct gate: passing case.
    good_tool_metrics = {
        "json_valid_rate": 0.90,
        "name_match_rate": 0.85,
        "args_valid_rate": 0.80,
        "abstention_rate": 0.75,
        "skill_route_rate": 0.80,
    }
    instruct_ok = check_instruct_gate(good_tool_metrics)
    assert isinstance(instruct_ok, GateReport)
    assert instruct_ok.passed is True
    assert instruct_ok.failures == []

    # Instruct gate: dropping any single threshold fails with clear reason.
    drops = {
        "json_valid_rate": 0.89,
        "name_match_rate": 0.84,
        "args_valid_rate": 0.79,
        "abstention_rate": 0.70,
    }
    for key, bad_val in drops.items():
        mutated = dict(good_tool_metrics)
        mutated[key] = bad_val
        report = check_instruct_gate(mutated)
        assert report.passed is False, f"Expected failure when {key}={bad_val}"
        assert any(key in f for f in report.failures)

    # Instruct gate: missing required metric fails.
    missing = dict(good_tool_metrics)
    del missing["abstention_rate"]
    missing_report = check_instruct_gate(missing)
    assert missing_report.passed is False
    assert any("abstention_rate" in f for f in missing_report.failures)
