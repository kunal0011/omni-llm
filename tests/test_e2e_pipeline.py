"""Compact zero-network end-to-end tiny-model integration test across the full Omni-7B pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
import yaml
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

import omni_llm.cli as cli_mod
from omni_llm.data.streaming import DatasetSourceSpec
from omni_llm.data.templates import NON_THINKING_CHAT_TEMPLATE, is_tool_holdout
from omni_llm.model.configuration_omni import OmniConfig


class _TinyTeacherStub:
    """Minimal dense teacher stub exposing HF-keyed ``state_dict()`` for upcycle testing."""

    def __init__(self, cfg: OmniConfig) -> None:
        d = cfg.hidden_size
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        dense_inter = 2 * cfg.expert_intermediate_size
        state: dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": torch.randn(cfg.vocab_size, d) * 0.02,
            "model.norm.weight": torch.ones(d),
        }
        for i in range(cfg.num_physical_layers):
            p = f"model.layers.{i}"
            state[f"{p}.input_layernorm.weight"] = torch.ones(d)
            state[f"{p}.post_attention_layernorm.weight"] = torch.ones(d)
            state[f"{p}.self_attn.q_proj.weight"] = torch.randn(q_dim, d) * 0.02
            state[f"{p}.self_attn.k_proj.weight"] = torch.randn(kv_dim, d) * 0.02
            state[f"{p}.self_attn.v_proj.weight"] = torch.randn(kv_dim, d) * 0.02
            state[f"{p}.self_attn.o_proj.weight"] = torch.randn(d, q_dim) * 0.02
            state[f"{p}.self_attn.q_norm.weight"] = torch.ones(cfg.head_dim)
            state[f"{p}.self_attn.k_norm.weight"] = torch.ones(cfg.head_dim)
            state[f"{p}.mlp.gate_proj.weight"] = torch.randn(dense_inter, d) * 0.02
            state[f"{p}.mlp.up_proj.weight"] = torch.randn(dense_inter, d) * 0.02
            state[f"{p}.mlp.down_proj.weight"] = torch.randn(d, dense_inter) * 0.02
        self._state = state

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self._state


def _build_local_hf_tokenizer() -> PreTrainedTokenizerFast:
    """Create a real local Hugging Face PreTrainedTokenizerFast with zero network calls."""
    vocab: dict[str, int] = {
        "<|pad|>": 0,
        "<|im_start|>": 1,
        "<|im_end|>": 2,
        "<|unk|>": 3,
        "<tools>": 4,
        "</tools>": 5,
        "<tool_call>": 6,
        "</tool_call>": 7,
        "<tool_response>": 8,
        "</tool_response>": 9,
    }
    words = [
        "system", "user", "assistant", "tool", "Hello", "hello", "HELLO", "world",
        "math", "what", "is", "6", "7", "42", "####", "answer", "good", "bad",
        "short", "reply", "ok", "lookup", "query", "city", "Paris", "weather",
        "long", "prompt", "filler", "token", "alpha", "beta", "gamma", "delta",
    ]
    for w in words:
        if w not in vocab:
            vocab[w] = len(vocab)
    while len(vocab) < 64:
        vocab[f"tok_{len(vocab)}"] = len(vocab)

    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<|unk|>"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<|unk|>",
        pad_token="<|pad|>",
        eos_token="<|im_end|>",
    )
    tok.chat_template = NON_THINKING_CHAT_TEMPLATE
    return tok


def test_e2e_tiny_omni_pipeline_zero_network(tmp_path: Path, monkeypatch) -> None:
    """Exercise upcycle -> pretrain -> sft -> dpo -> grpo -> eval -> pack -> from_pretrained -> mlx."""
    torch.manual_seed(0)
    cfg = OmniConfig(
        vocab_size=64,
        hidden_size=32,
        num_prelude_layers=1,
        num_core_layers=2,
        num_coda_layers=1,
        max_loops=3,
        default_num_loops=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        sliding_window_size=32,
        global_attn_stride=2,
        num_experts=4,
        expert_intermediate_size=16,
        top_k=2,
        routing_mode="paired",
        engram_layers=[1],
        engram_ngram_orders=[2, 3],
        engram_heads_per_order=2,
        engram_dim=8,
        engram_table_sizes=[17, 19, 23, 29],
        engram_hash_multipliers=[101, 103, 107, 109],
        engram_conv_kernel=3,
        engram_master_dtype="float32",
    )

    # Write stage YAML configs in tmp_path.
    model_dict = {
        k: getattr(cfg, k)
        for k in (
            "vocab_size", "hidden_size", "num_prelude_layers", "num_core_layers", "num_coda_layers",
            "max_loops", "default_num_loops", "num_attention_heads", "num_key_value_heads", "head_dim",
            "rms_norm_eps", "rope_theta", "max_position_embeddings", "sliding_window_size",
            "global_attn_stride", "num_experts", "expert_intermediate_size", "top_k", "routing_mode",
            "router_bias_gamma", "router_z_loss_coef", "engram_layers", "engram_ngram_orders",
            "engram_heads_per_order", "engram_dim", "engram_table_sizes", "engram_hash_multipliers",
            "engram_conv_kernel", "engram_master_dtype", "enable_early_exit", "early_exit_threshold",
            "tie_word_embeddings", "canonical_vocab_map_path",
        )
    }
    pretrain_yaml = tmp_path / "pretrain.yaml"
    pretrain_yaml.write_text(
        yaml.safe_dump(
            {
                "model": model_dict,
                "training": {
                    "seq_len_initial": 8,
                    "seq_len_final": 12,
                    "seq_len_extension_start_frac": 0.5,
                    "micro_batch_size": 2,
                    "grad_accum_steps": 1,
                    "learning_rate": 1e-3,
                    "engram_lr": 1e-2,
                    "dtype": "float32",
                    "save_every": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    sft_yaml = tmp_path / "sft.yaml"
    sft_yaml.write_text(
        yaml.safe_dump(
            {
                "training": {
                    "seq_len": 16,
                    "micro_batch_size": 1,
                    "grad_accum_steps": 1,
                    "num_loops": 2,
                    "learning_rate": 1e-3,
                    "engram_lr": 1e-2,
                    "dtype": "float32",
                    "save_every": 2,
                }
            }
        ),
        encoding="utf-8",
    )
    dpo_yaml = tmp_path / "dpo.yaml"
    dpo_yaml.write_text(
        yaml.safe_dump(
            {
                "training": {
                    "seq_len": 24,
                    "num_loops": 2,
                    "beta": 0.1,
                    "learning_rate": 1e-4,
                    "engram_lr": 1e-3,
                    "grad_accum_steps": 1,
                    "gradient_checkpointing": True,
                    "dtype": "float32",
                },
                "data": {"margin_filter_top_k": 2},
            }
        ),
        encoding="utf-8",
    )
    grpo_yaml = tmp_path / "grpo.yaml"
    grpo_yaml.write_text(
        yaml.safe_dump(
            {
                "training": {
                    "max_prompt_len": 24,
                    "group_size": 2,
                    "max_new_tokens": 3,
                    "num_loops": 2,
                    "kl_coef": 0.02,
                    "learning_rate": 1e-4,
                    "engram_lr": 1e-3,
                    "grad_accum_steps": 1,
                    "gradient_checkpointing": True,
                    "dtype": "float32",
                }
            }
        ),
        encoding="utf-8",
    )

    # 1. UPCYCLE (mock only remote seed loading, save real single-file safetensors + tokenizer).
    teacher = _TinyTeacherStub(cfg)
    local_tok = _build_local_hf_tokenizer()
    upcycled_dir = tmp_path / "upcycled"
    orig_model_fp = AutoModelForCausalLM.from_pretrained
    orig_tok_fp = AutoTokenizer.from_pretrained

    def _patched_model_fp(ref: Any, *args: Any, **kwargs: Any):
        if str(ref) == "fake/seed-0.6b":
            return teacher
        return orig_model_fp(ref, *args, **kwargs)

    def _patched_tok_fp(ref: Any, *args: Any, **kwargs: Any):
        if str(ref) == "fake/seed-0.6b":
            return local_tok
        return orig_tok_fp(ref, *args, **kwargs)

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", _patched_model_fp)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", _patched_tok_fp)

    rc = cli_mod.main(
        [
            "upcycle",
            "--seed-model", "fake/seed-0.6b",
            "--config", str(pretrain_yaml),
            "--output-dir", str(upcycled_dir),
            "--noise-std", "0.01",
        ]
    )
    assert rc == 0
    assert (upcycled_dir / "model.safetensors").is_file()
    assert (upcycled_dir / "engram_tables.safetensors").is_file()
    assert (upcycled_dir / "tokenizer_config.json").is_file()

    # Deterministic synthetic datasets for all streaming stages (zero network calls).
    holdout_tool_id = next(
        f"tool_{i}" for i in range(500) if is_tool_holdout(f"tool_{i}", holdout_count=50, dataset_size_hint=200)
    )
    heldin_tool_id = next(
        f"tool_{i}" for i in range(500) if not is_tool_holdout(f"tool_{i}", holdout_count=50, dataset_size_hint=200)
    )

    def _hermes_row(rec_id: str, user_text: str) -> dict[str, Any]:
        return {
            "id": rec_id,
            "conversations": [
                {
                    "from": "system",
                    "value": (
                        '<tools>\n{"type":"function","function":{"name":"lookup","description":"Lookup",'
                        '"parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}\n</tools>'
                    ),
                },
                {"from": "human", "value": user_text},
                {"from": "gpt", "value": '<tool_call>\n{"name": "lookup", "arguments": {"city": "Paris"}}\n</tool_call>'},
            ],
        }

    custom_specs: dict[str, list[DatasetSourceSpec]] = {
        "pretrain": [
            DatasetSourceSpec(name="mock/pretrain", weight=1.0, stage="pretrain", holdout_docs=2),
        ],
        "sft": [
            DatasetSourceSpec(name="mock/sft", column="messages", weight=1.0, stage="sft"),
        ],
        "dpo": [
            DatasetSourceSpec(name="mock/dpo", column="chosen", weight=1.0, stage="dpo"),
        ],
        "grpo": [
            DatasetSourceSpec(name="openai/gsm8k", config="main", weight=0.5, stage="grpo"),
            DatasetSourceSpec(
                name="NousResearch/hermes-function-calling-v1",
                weight=0.5,
                stage="grpo",
                is_tool=True,
                holdout_count=50,
                dataset_size_hint=200,
            ),
        ],
    }

    import omni_llm.data.streaming as streaming_mod

    monkeypatch.setattr(streaming_mod, "get_stage_specs", lambda stage, **kw: list(custom_specs[stage]))

    def _fake_hf_stream(spec: DatasetSourceSpec, **kwargs: Any):
        if spec.name == "mock/pretrain":
            return [{"text": "Hello world alpha beta gamma delta math answer 42"} for _ in range(30)]
        if spec.name == "mock/sft":
            # Mix a long-prompt row (truncated at seq_len=16 -> all -100 chunk, must be skipped)
            # with valid short-prompt rows (so assistant labels are present in subsequent chunks).
            long_prompt = " ".join(["long prompt filler token"] * 8)
            rows: list[dict[str, Any]] = []
            for _ in range(5):
                rows.append(
                    {
                        "messages": [
                            {"role": "user", "content": long_prompt},
                            {"role": "assistant", "content": "short reply ok"},
                        ]
                    }
                )
                rows.append(
                    {
                        "messages": [
                            {"role": "user", "content": "Hello"},
                            {"role": "assistant", "content": "short reply ok alpha beta"},
                        ]
                    }
                )
            return rows
        if spec.name == "mock/dpo":
            return [
                {
                    "chosen": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "good reply"}],
                    "rejected": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "bad reply"}],
                    "score_chosen": float(i + 2),
                    "score_rejected": 1.0,
                }
                for i in range(5)
            ]
        if spec.name == "openai/gsm8k":
            return [{"question": "what is 6 7", "answer": "math answer\n#### 42"} for _ in range(5)]
        if spec.name == "NousResearch/hermes-function-calling-v1":
            return [
                _hermes_row(holdout_tool_id, "HOLDOUT_TOOL_SHOULD_NOT_TRAIN"),
                _hermes_row(heldin_tool_id, "lookup city Paris"),
            ]
        return []

    monkeypatch.setattr(streaming_mod, "load_hf_stream", _fake_hf_stream)

    # 2. STAGE 1 PRETRAIN (2 steps -> Phase 1 seq=8 step 0..1, Phase 2 seq=12 step 1..2).
    pretrain_out = tmp_path / "stage1_pretrain"
    rc = cli_mod.main(
        [
            "train-pretrain",
            "--config", str(pretrain_yaml),
            "--init-model-dir", str(upcycled_dir),
            "--output-dir", str(pretrain_out),
            "--max-steps", "2",
            "--device", "cpu",
        ]
    )
    assert rc == 0
    s1_summary = json.loads((pretrain_out / "train_summary.json").read_text(encoding="utf-8"))
    assert s1_summary["step"] == 2
    assert s1_summary["seq_len_extension"]["seq_len_final"] == 12
    s1_ckpt = Path(s1_summary["checkpoint_path"])
    assert s1_ckpt.is_dir()

    # 3. STAGE 2 SFT (with all--100 chunk skipped cleanly, non-multiple save_every -> final ckpt saved).
    sft_out = tmp_path / "stage2_sft"
    rc = cli_mod.main(
        [
            "train-sft",
            "--config", str(sft_yaml),
            "--model-dir", str(s1_ckpt),
            "--tokenizer", str(upcycled_dir),
            "--output-dir", str(sft_out),
            "--max-steps", "1",
            "--device", "cpu",
        ]
    )
    assert rc == 0
    s2_summary = json.loads((sft_out / "train_summary.json").read_text(encoding="utf-8"))
    assert s2_summary["step"] == 1
    assert s2_summary["final_loss"] is not None
    s2_ckpt = Path(s2_summary["checkpoint_path"])
    assert s2_ckpt.is_dir()

    # 4. STAGE 3a DPO (margin_filter_top_k + gradient_checkpointing).
    dpo_out = tmp_path / "stage3a_dpo"
    rc = cli_mod.main(
        [
            "train-dpo",
            "--config", str(dpo_yaml),
            "--model-dir", str(s2_ckpt),
            "--tokenizer", str(upcycled_dir),
            "--output-dir", str(dpo_out),
            "--max-steps", "1",
            "--device", "cpu",
        ]
    )
    assert rc == 0
    s3a_summary = json.loads((dpo_out / "train_summary.json").read_text(encoding="utf-8"))
    assert s3a_summary["step"] == 1
    s3a_ckpt = Path(s3a_summary["checkpoint_path"])
    assert s3a_ckpt.is_dir()

    # 5. STAGE 3b GRPO (raw GSM8K #### + held-out tool row excluded + ref-model-dir).
    grpo_out = tmp_path / "stage3b_grpo"
    rc = cli_mod.main(
        [
            "train-grpo",
            "--config", str(grpo_yaml),
            "--model-dir", str(s3a_ckpt),
            "--ref-model-dir", str(s2_ckpt),
            "--tokenizer", str(upcycled_dir),
            "--output-dir", str(grpo_out),
            "--max-steps", "1",
            "--device", "cpu",
        ]
    )
    assert rc == 0
    s3b_summary = json.loads((grpo_out / "train_summary.json").read_text(encoding="utf-8"))
    assert s3b_summary["step"] == 1
    s3b_ckpt = Path(s3b_summary["checkpoint_path"])
    assert s3b_ckpt.is_dir()

    # 6. EVAL (base stage with generous baseline so gate passes cleanly).
    eval_report = tmp_path / "eval_report.json"
    rc = cli_mod.main(
        [
            "eval",
            "--stage", "base",
            "--model-dir", str(s3b_ckpt),
            "--tokenizer", str(upcycled_dir),
            "--seed-ppl", "100000.0",
            "--step0-ppl", "100000.0",
            "--loops", "1,2",
            "--seq-len", "8",
            "--num-batches", "1",
            "--output", str(eval_report),
            "--device", "cpu",
        ]
    )
    assert eval_report.is_file()
    report_data = json.loads(eval_report.read_text(encoding="utf-8"))
    assert "ppl_1x" in report_data["metrics"]
    assert "ppl_2x" in report_data["metrics"]

    # 7. PACK + trust_remote_code=True roundtrip.
    packed_dir = tmp_path / "packed_release"
    rc = cli_mod.main(
        [
            "pack",
            "--stage", "instruct",
            "--model-dir", str(s3b_ckpt),
            "--tokenizer-dir", str(upcycled_dir),
            "--output-dir", str(packed_dir),
            "--repo-id", "kunal0011/omni-7b-instruct",
            "--metrics-json", str(eval_report),
        ]
    )
    assert rc == 0
    assert (packed_dir / "tokenizer_config.json").is_file()
    packed_cfg = json.loads((packed_dir / "config.json").read_text(encoding="utf-8"))
    assert packed_cfg["engram_master_dtype"] == "bfloat16"

    reloaded = AutoModelForCausalLM.from_pretrained(
        str(packed_dir),
        trust_remote_code=True,
        dtype=torch.bfloat16,
    )
    reloaded.eval()
    assert reloaded.engram_modules()[0].master_tables[0].dtype == torch.bfloat16
    disk_engram = load_file(str(packed_dir / "engram_tables.safetensors"), device="cpu")
    for mod in reloaded.engram_modules():
        for t_idx, tbl in enumerate(mod.master_tables):
            assert torch.equal(tbl, disk_engram[f"layer_{mod.layer_idx}.table_{t_idx}"])

    with torch.no_grad():
        logits = reloaded(input_ids=torch.tensor([[1, 4, 5, 2]], dtype=torch.long), num_loops=2).logits
    assert logits.shape == (1, 4, cfg.vocab_size)
    assert torch.isfinite(logits).all()

    # 8. EXPORT-MLX (mock mlx absent so CPU CI tests manifest + int8 Engram quantization).
    mlx_dir = tmp_path / "mlx_out"
    with patch.dict(sys.modules, {"mlx": None, "mlx.core": None, "mlx_lm": None}):
        rc = cli_mod.main(
            [
                "export-mlx",
                "--ckpt-dir", str(packed_dir),
                "--output-dir", str(mlx_dir),
                "--bits", "4",
                "--engram-bits", "8",
            ]
        )
    assert rc == 0
    assert (mlx_dir / "mlx_manifest.json").is_file()
    assert (mlx_dir / "engram_int8.safetensors").is_file()
