"""Unit tests for resilient HF streaming, sequence packing, and preflight validation."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
import torch

from omni_llm.data.preflight import PreflightResult, validate_stage
from omni_llm.data.streaming import (
    STAGE_REGISTRIES,
    DatasetSourceSpec,
    MixedStreamingLoader,
    PackedSequenceStream,
    get_stage_specs,
)


class _WordTokenizer:
    """Deterministic in-memory tokenizer with zero network access."""

    _TOK_RE = re.compile(
        r"<\|im_start\|>|<\|im_end\|>|<tools>|</tools>|<tool_call>|</tool_call>|<tool_response>|</tool_response>|\S+|\n| +"
    )

    def __init__(self, eos_token_id: int = 2) -> None:
        self._vocab: dict[str, int] = {"<|pad|>": 0, "<|im_start|>": 1, "<|im_end|>": eos_token_id}
        self._inv: dict[int, str] = {0: "<|pad|>", 1: "<|im_start|>", eos_token_id: "<|im_end|>"}
        self.eos_token_id = eos_token_id

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for tok in self._TOK_RE.findall(text):
            if tok not in self._vocab:
                idx = len(self._vocab)
                self._vocab[tok] = idx
                self._inv[idx] = tok
            ids.append(self._vocab[tok])
        return ids

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self._inv.get(tid, "?") for tid in token_ids)


def test_sequence_packing_inserts_eos_and_resumes_exact() -> None:
    tok = _WordTokenizer(eos_token_id=2)
    docs = [{"text": f"doc_{i} alpha beta gamma delta"} for i in range(25)]
    seq_len = 16

    stream = PackedSequenceStream(
        source=lambda: iter(docs),
        tokenizer=tok,
        seq_len=seq_len,
        column="text",
        eos_token_id=tok.eos_token_id,
        seed=42,
    )
    it = iter(stream)

    first_batch = next(it)
    second_batch = next(it)

    assert set(first_batch.keys()) == {"input_ids", "labels"}
    assert first_batch["input_ids"].shape == (seq_len,)
    assert first_batch["labels"].shape == (seq_len,)
    assert first_batch["input_ids"].dtype == torch.long
    assert first_batch["labels"].dtype == torch.long

    # Document-boundary EOS token must appear in the packed stream.
    combined_ids = torch.cat([first_batch["input_ids"], second_batch["input_ids"]]).tolist()
    assert tok.eos_token_id in combined_ids

    # Snapshot mid-stream and round-trip through JSON to verify serializability.
    raw_state = stream.state_dict()
    snapshot = json.loads(json.dumps(raw_state))

    expected_rest = list(it)
    assert len(expected_rest) >= 3

    # Resume in a brand-new PackedSequenceStream instance.
    resumed_stream = PackedSequenceStream(
        source=lambda: iter(docs),
        tokenizer=tok,
        seq_len=seq_len,
        column="text",
        eos_token_id=tok.eos_token_id,
        seed=42,
    )
    resumed_stream.load_state_dict(snapshot)
    resumed_rest = list(resumed_stream)

    assert len(resumed_rest) == len(expected_rest)
    for orig, res in zip(expected_rest, resumed_rest):
        assert torch.equal(orig["input_ids"], res["input_ids"])
        assert torch.equal(orig["labels"], res["labels"])


def test_exclude_sources_filters_subset_rows() -> None:
    tok = _WordTokenizer(eos_token_id=2)
    rows = [
        {"source": "keep_me", "text": "ALLOWED_TOKEN_ONE"},
        {"source": "drop_me", "text": "BLOCKED_TOKEN_SECRET"},
        {"source": "keep_me", "text": "ALLOWED_TOKEN_TWO"},
        {"source": "also_drop", "text": "BLOCKED_TOKEN_OTHER"},
        {"source": "keep_me", "text": "ALLOWED_TOKEN_THREE"},
    ]

    stream = PackedSequenceStream(
        source=lambda: iter(rows),
        tokenizer=tok,
        seq_len=6,
        column="text",
        exclude_sources=("drop_me", "also_drop"),
    )
    batches = list(stream)
    assert len(batches) >= 1

    all_ids = [tid for b in batches for tid in b["input_ids"].tolist()]
    decoded = tok.decode(all_ids)
    assert "ALLOWED_TOKEN_ONE" in decoded
    assert "ALLOWED_TOKEN_TWO" in decoded
    assert "BLOCKED_TOKEN_SECRET" not in decoded
    assert "BLOCKED_TOKEN_OTHER" not in decoded


def test_fineweb_edu_train_skips_first_2000_holdout_docs() -> None:
    tok = _WordTokenizer(eos_token_id=2)
    total_docs = 2010
    rows = [{"text": f"FW_DOC_{i:04d}"} for i in range(total_docs)]
    fw_spec = next(s for s in STAGE_REGISTRIES["pretrain"] if s.name == "HuggingFaceFW/fineweb-edu")
    assert fw_spec.holdout_docs == 2000

    # Eval stream must ONLY contain docs [0..1999].
    eval_stream = PackedSequenceStream(
        source=lambda: iter(rows),
        tokenizer=tok,
        seq_len=2,  # exactly 1 doc token + 1 EOS token per batch
        spec=fw_spec,
        split_mode="eval",
    )
    eval_batches = list(eval_stream)
    eval_texts = [tok.decode([b["input_ids"][0].item()]) for b in eval_batches]
    assert len(eval_texts) == 2000
    assert eval_texts[0] == "FW_DOC_0000"
    assert eval_texts[-1] == "FW_DOC_1999"
    assert not any(int(t.split("_")[-1]) >= 2000 for t in eval_texts)

    # Train stream must SKIP docs [0..1999] and start at doc 2000.
    train_stream = PackedSequenceStream(
        source=lambda: iter(rows),
        tokenizer=tok,
        seq_len=2,
        spec=fw_spec,
        split_mode="train",
    )
    train_batches = list(train_stream)
    train_texts = [tok.decode([b["input_ids"][0].item()]) for b in train_batches]
    assert len(train_texts) == 10
    assert train_texts[0] == "FW_DOC_2000"
    assert train_texts[-1] == "FW_DOC_2009"
    assert set(eval_texts).isdisjoint(set(train_texts))


def test_preflight_passes_valid_and_fails_missing_column() -> None:
    def _valid_sft_loader(spec: DatasetSourceSpec) -> list[dict[str, Any]]:
        if "hermes" in spec.name.lower():
            return [
                {
                    "id": f"h{i}",
                    "conversations": [
                        {
                            "from": "system",
                            "value": (
                                '<tools>\n{"type":"function","function":{"name":"ping","description":"Ping",'
                                '"parameters":{"type":"object","properties":{"host":{"type":"string"}},"required":["host"]}}}\n</tools>'
                            ),
                        },
                        {"from": "human", "value": "Ping localhost"},
                        {
                            "from": "gpt",
                            "value": '<tool_call>\n{"name": "ping", "arguments": {"host": "localhost"}}\n</tool_call>',
                        },
                    ],
                }
                for i in range(5)
            ]
        if "toolace" in spec.name.lower():
            return [
                {
                    "id": f"t{i}",
                    "system": '[{"name":"add","description":"Add","parameters":{"type":"dict","properties":{"a":{"type":"integer"}},"required":["a"]}}]',
                    "conversations": [
                        {"from": "user", "value": "Add 1"},
                        {"from": "assistant", "value": "[add(a=1)]"},
                    ],
                }
                for i in range(5)
            ]
        if "glaive" in spec.name.lower():
            return [
                {
                    "id": f"g{i}",
                    "system": 'SYSTEM: You have tools - {"name": "lookup", "description": "Lookup", "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}}',
                    "chat": 'USER: Lookup item 42\nASSISTANT: <functioncall> {"name": "lookup", "arguments": {"id": "42"}} <|endoftext|>',
                }
                for i in range(5)
            ]
        return [
            {
                "source": "demo",
                "messages": [
                    {"role": "user", "content": f"Hello {i}"},
                    {"role": "assistant", "content": f"Hi {i}"},
                ],
            }
            for i in range(5)
        ]

    ok_results = validate_stage("sft", samples=3, loader_fn=_valid_sft_loader)
    assert len(ok_results) == len(STAGE_REGISTRIES["sft"])
    assert all(isinstance(r, PreflightResult) and r.ok for r in ok_results)
    assert all(r.samples_checked == 3 for r in ok_results)

    # Missing "messages" on SFT dataset should fail with diagnostic error.
    def _missing_messages_loader(spec: DatasetSourceSpec) -> list[dict[str, Any]]:
        if spec.name == "allenai/tulu-3-sft-mixture":
            return [{"prompt": "no messages key here"}]
        return _valid_sft_loader(spec)

    bad_sft = validate_stage("sft", samples=1, loader_fn=_missing_messages_loader)
    tulu_res = next(r for r in bad_sft if r.dataset == "allenai/tulu-3-sft-mixture")
    assert not tulu_res.ok
    assert any("messages" in err.lower() for err in tulu_res.errors)

    # Empty text on pretrain dataset should fail with diagnostic error.
    def _empty_text_loader(spec: DatasetSourceSpec) -> list[dict[str, Any]]:
        if spec.name == "HuggingFaceFW/fineweb-edu":
            return [{"text": "   "}]
        return [{"text": "valid pretraining document"}]

    bad_pretrain = validate_stage("pretrain", samples=1, loader_fn=_empty_text_loader)
    fw_res = next(r for r in bad_pretrain if r.dataset == "HuggingFaceFW/fineweb-edu")
    assert not fw_res.ok
    assert any("empty" in err.lower() for err in fw_res.errors)


def test_preflight_retries_transient_error() -> None:
    calls: dict[str, int] = {}
    sleeps: list[float] = []

    def _flaky_loader(spec: DatasetSourceSpec) -> list[dict[str, Any]]:
        calls[spec.name] = calls.get(spec.name, 0) + 1
        if spec.name == "HuggingFaceFW/fineweb-edu" and calls[spec.name] < 3:
            raise ConnectionError(f"transient network failure #{calls[spec.name]}")
        return [{"text": "valid document text"} for _ in range(3)]

    results = validate_stage(
        "pretrain",
        samples=2,
        loader_fn=_flaky_loader,
        backoff_base=0.1,
        sleep_fn=sleeps.append,
    )
    assert all(r.ok for r in results)
    fw_res = next(r for r in results if r.dataset == "HuggingFaceFW/fineweb-edu")
    assert calls["HuggingFaceFW/fineweb-edu"] == 3
    assert fw_res.attempts == 3
    assert len(sleeps) == 2
    assert sleeps[1] > sleeps[0]


def test_stage_registries_match_spec_mix() -> None:
    pretrain = STAGE_REGISTRIES["pretrain"]
    assert [(s.name, s.config, s.weight) for s in pretrain] == [
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", 0.50),
        ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.30),
        ("open-web-math/open-web-math", "default", 0.20),
    ]
    assert pretrain[0].holdout_docs == 2000

    sft = get_stage_specs("sft", exclude_sources=["noisy_subset"])
    assert sum(s.weight for s in sft) == pytest.approx(1.0)
    tulu = next(s for s in sft if s.name == "allenai/tulu-3-sft-mixture")
    assert "noisy_subset" in tulu.exclude_sources

    tool_specs = [s for s in sft if s.is_tool]
    assert len(tool_specs) == 3
    assert sum(s.weight for s in tool_specs) == pytest.approx(0.20)
    assert all(s.holdout_count == 500 and s.dataset_size_hint is not None for s in tool_specs)

    assert [s.name for s in STAGE_REGISTRIES["dpo"]] == ["HuggingFaceH4/ultrafeedback_binarized"]
    grpo = STAGE_REGISTRIES["grpo"]
    assert sum(s.weight for s in grpo) == pytest.approx(1.0)
    assert any(s.name == "openai/gsm8k" and s.config == "main" for s in grpo)
    assert any(s.name == "AI-MO/NuminaMath-CoT" for s in grpo)
    assert any(s.is_tool for s in grpo)


def test_mixed_streaming_loader_deterministic_resume() -> None:
    tok = _WordTokenizer(eos_token_id=2)
    specs = [
        DatasetSourceSpec(
            name="source_a",
            config=None,
            split="train",
            column="text",
            weight=0.7,
            stage="pretrain",
            license="Apache 2.0",
        ),
        DatasetSourceSpec(
            name="source_b",
            config=None,
            split="train",
            column="text",
            weight=0.3,
            stage="pretrain",
            license="Apache 2.0",
        ),
    ]
    factories = {
        "source_a": lambda: [{"text": f"A_{i} w1 w2 w3"} for i in range(20)],
        "source_b": lambda: [{"text": f"B_{i} x1 x2 x3"} for i in range(20)],
    }

    loader = MixedStreamingLoader(specs, tok, seq_len=8, seed=7, source_factories=factories)
    it = iter(loader)
    _ = next(it)
    _ = next(it)
    _ = next(it)
    state = json.loads(json.dumps(loader.state_dict()))
    expected = list(it)
    assert len(expected) >= 4

    resumed = MixedStreamingLoader(specs, tok, seq_len=8, seed=7, source_factories=factories)
    resumed.load_state_dict(state)
    got = list(resumed)
    assert len(got) == len(expected)
    for orig, res in zip(expected, got):
        assert torch.equal(orig["input_ids"], res["input_ids"])
        assert torch.equal(orig["labels"], res["labels"])


def test_reiteration_resets_doc_index_and_preserves_holdout_split() -> None:
    tok = _WordTokenizer(eos_token_id=2)
    rows = [{"text": f"FW_DOC_{i:04d}"} for i in range(15)]
    fw_spec = DatasetSourceSpec(
        name="HuggingFaceFW/fineweb-edu",
        config="sample-10BT",
        split="train",
        column="text",
        weight=1.0,
        stage="pretrain",
        license="ODC-By-1.0",
        holdout_docs=10,
    )

    train_stream = PackedSequenceStream(
        source=lambda: iter(rows),
        tokenizer=tok,
        seq_len=2,
        spec=fw_spec,
        split_mode="train",
        cycle=False,
    )
    first_train = [tok.decode([b["input_ids"][0].item()]) for b in train_stream]
    post_exhaust_state = train_stream.state_dict()
    assert post_exhaust_state["doc_index"] == 15

    second_train = [tok.decode([b["input_ids"][0].item()]) for b in train_stream]
    expected_train = [f"FW_DOC_{i:04d}" for i in range(10, 15)]
    assert first_train == expected_train
    assert second_train == expected_train

    eval_stream = PackedSequenceStream(
        source=lambda: iter(rows),
        tokenizer=tok,
        seq_len=2,
        spec=fw_spec,
        split_mode="eval",
        cycle=False,
    )
    first_eval = [tok.decode([b["input_ids"][0].item()]) for b in eval_stream]
    second_eval = [tok.decode([b["input_ids"][0].item()]) for b in eval_stream]
    expected_eval = [f"FW_DOC_{i:04d}" for i in range(10)]
    assert first_eval == expected_eval
    assert second_eval == expected_eval


def test_tool_spec_name_without_is_tool_flag_requires_dataset_size_hint() -> None:
    tok = _WordTokenizer(eos_token_id=2)
    tool_spec = DatasetSourceSpec(
        name="NousResearch/hermes-function-calling-v1",
        config=None,
        split="train",
        column="conversations",
        weight=0.07,
        stage="sft",
        license="Apache 2.0",
        is_tool=False,
        holdout_count=500,
        dataset_size_hint=None,
    )

    with pytest.raises(ValueError, match="dataset_size_hint"):
        PackedSequenceStream(
            source=lambda: iter([]),
            tokenizer=tok,
            seq_len=16,
            spec=tool_spec,
        )


def test_packed_stream_skips_all_ignore_index_chunks() -> None:
    from omni_llm.data.templates import IGNORE_INDEX

    tok = _WordTokenizer(eos_token_id=2)
    long_prompt = " ".join(f"word{i}" for i in range(40))
    rows = [
        {
            "messages": [
                {"role": "user", "content": long_prompt},
                {"role": "assistant", "content": "truncated away"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "short reply ok alpha beta"},
            ]
        },
    ]
    stream = PackedSequenceStream(
        source=lambda: iter(rows),
        tokenizer=tok,
        seq_len=16,
        column="messages",
        drop_last=False,
    )
    chunks = list(stream)
    assert len(chunks) >= 1
    for chunk in chunks:
        assert any(int(v) != IGNORE_INDEX for v in chunk["labels"][1:].tolist())

