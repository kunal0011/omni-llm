"""Tests for paired sparse upcycling and step-0 parity gate."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from omni_llm.model.attention import RMSNorm, RotaryEmbedding, apply_rotary_pos_emb
from omni_llm.model.configuration_omni import OmniConfig
from omni_llm.model.upcycle import (
    LAYER_MAP_28_TO_24,
    check_step0_parity,
    upcycle_from_teacher,
)


class _TinyDenseDecoderLayer(nn.Module):
    """Minimal dense GQA + QK-Norm + SwiGLU decoder layer matching HF state-dict keys."""

    def __init__(self, config: OmniConfig, dense_intermediate_size: int) -> None:
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads

        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(config.hidden_size, q_dim, bias=False)
        self.self_attn.k_proj = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.self_attn.v_proj = nn.Linear(config.hidden_size, kv_dim, bias=False)
        self.self_attn.o_proj = nn.Linear(q_dim, config.hidden_size, bias=False)
        self.self_attn.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.self_attn.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(
            head_dim=self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            theta=config.rope_theta,
        )

        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(config.hidden_size, dense_intermediate_size, bias=False)
        self.mlp.up_proj = nn.Linear(config.hidden_size, dense_intermediate_size, bias=False)
        self.mlp.down_proj = nn.Linear(dense_intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        bsz, seq_len, _ = hidden_states.shape
        residual = hidden_states
        h = self.input_layernorm(hidden_states)

        q = self.self_attn.q_proj(h).view(bsz, seq_len, self.num_attention_heads, self.head_dim)
        k = self.self_attn.k_proj(h).view(bsz, seq_len, self.num_key_value_heads, self.head_dim)
        v = self.self_attn.v_proj(h).view(bsz, seq_len, self.num_key_value_heads, self.head_dim)
        q = self.self_attn.q_norm(q).transpose(1, 2)
        k = self.self_attn.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = self.rotary_emb(seq_len, offset=0, device=q.device, dtype=q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if self.num_key_value_groups > 1:
            k = k.repeat_interleave(self.num_key_value_groups, dim=1)
            v = v.repeat_interleave(self.num_key_value_groups, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(bsz, seq_len, self.num_attention_heads * self.head_dim)
        )
        hidden_states = residual + self.self_attn.o_proj(attn_out)

        residual = hidden_states
        h = self.post_attention_layernorm(hidden_states)
        mlp_out = self.mlp.down_proj(F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h))
        return residual + mlp_out


class _TinyDenseTeacher(nn.Module):
    """In-memory synthetic dense causal LM with HF-compatible parameter names."""

    def __init__(self, config: OmniConfig, num_layers: int | None = None) -> None:
        super().__init__()
        layers = config.num_physical_layers if num_layers is None else num_layers
        dense_inter = 2 * config.expert_intermediate_size

        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.model.layers = nn.ModuleList(
            [_TinyDenseDecoderLayer(config, dense_inter) for _ in range(layers)]
        )
        self.model.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: Tensor) -> Tensor:
        hidden_states = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            hidden_states = layer(hidden_states)
        hidden_states = self.model.norm(hidden_states)
        return self.lm_head(hidden_states)


def _make_tiny_config(
    *,
    num_prelude_layers: int = 1,
    num_core_layers: int = 2,
    num_coda_layers: int = 1,
    num_experts: int = 4,
    engram_layers: list[int] | None = None,
    global_attn_stride: int = 1,
    max_loops: int = 3,
    default_num_loops: int = 3,
) -> OmniConfig:
    layers = [1] if engram_layers is None else engram_layers
    table_count = len(layers) * 2 * 2
    return OmniConfig(
        vocab_size=64,
        hidden_size=32,
        num_prelude_layers=num_prelude_layers,
        num_core_layers=num_core_layers,
        num_coda_layers=num_coda_layers,
        max_loops=max_loops,
        default_num_loops=default_num_loops,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        sliding_window_size=64,
        global_attn_stride=global_attn_stride,
        num_experts=num_experts,
        expert_intermediate_size=12,
        top_k=2,
        routing_mode="paired",
        engram_layers=layers,
        engram_ngram_orders=[2, 3],
        engram_heads_per_order=2,
        engram_dim=8,
        engram_table_sizes=[17 + 2 * i for i in range(table_count)],
        engram_hash_multipliers=[101 + 2 * i for i in range(table_count)],
        engram_conv_kernel=3,
    )


def _compute_ppl(logits: Tensor, input_ids: Tensor) -> float:
    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    nll = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="mean",
    )
    return float(math.exp(nll.item()))


def test_layer_map_28_to_24_exact() -> None:
    expected = [
        0, 1, 2, 3, 4, 5,
        6, 7, 9, 10, 12, 13, 14, 16, 17, 19, 20, 21,
        22, 23, 24, 25, 26, 27,
    ]
    assert len(LAYER_MAP_28_TO_24) == 24
    assert LAYER_MAP_28_TO_24 == expected


def test_zero_noise_upcycle_matches_dense_teacher_exact() -> None:
    torch.manual_seed(0)
    config = _make_tiny_config(
        num_prelude_layers=1,
        num_core_layers=2,
        num_coda_layers=1,
        num_experts=6,
        engram_layers=[1],
        global_attn_stride=1,
    )
    teacher = _TinyDenseTeacher(config).eval()
    student = upcycle_from_teacher(
        teacher.state_dict(),
        config,
        layer_map=list(range(config.num_physical_layers)),
        noise_std=0.0,
        seed=42,
    ).eval()

    # Verify step-0 identity initializations are preserved.
    assert torch.all(student.loop_gate[1:] == 0.0)
    for mod in student.engram_modules():
        assert torch.all(mod.beta == 0.0)
    for layer in student.layers:
        assert torch.all(layer.mlp.gate_scale == 0.0)

    input_ids = torch.randint(0, config.vocab_size, (2, 12))
    with torch.no_grad():
        teacher_logits = teacher(input_ids)
        student_out = student(input_ids=input_ids, num_loops=1)
        student_out_default = student(input_ids=input_ids)

    assert student_out.logits is not None
    assert student_out_default.logits is not None
    assert torch.allclose(student_out.logits, teacher_logits, atol=1e-4)
    assert torch.allclose(student_out_default.logits, teacher_logits, atol=1e-4)


def test_nonzero_noise_breaks_expert_symmetry() -> None:
    torch.manual_seed(7)
    config = _make_tiny_config(num_experts=6)
    teacher = _TinyDenseTeacher(config).eval()
    state = teacher.state_dict()

    student_a = upcycle_from_teacher(state, config, noise_std=0.01, seed=123)
    student_b = upcycle_from_teacher(state, config, noise_std=0.01, seed=123)
    student_c = upcycle_from_teacher(state, config, noise_std=0.01, seed=999)

    half = config.num_experts // 2
    for layer_idx in range(config.num_physical_layers):
        experts_a = student_a.layers[layer_idx].mlp.experts
        experts_b = student_b.layers[layer_idx].mlp.experts
        experts_c = student_c.layers[layer_idx].mlp.experts

        # Experts within Group A must differ from each other.
        for i in range(half):
            for j in range(i + 1, half):
                assert not torch.equal(experts_a[i].gate_proj.weight, experts_a[j].gate_proj.weight)
                assert not torch.equal(experts_a[i].up_proj.weight, experts_a[j].up_proj.weight)
                assert not torch.equal(experts_a[i].down_proj.weight, experts_a[j].down_proj.weight)

        # Same seed must produce identical expert weights.
        for i in range(config.num_experts):
            assert torch.equal(experts_a[i].gate_proj.weight, experts_b[i].gate_proj.weight)
            assert torch.equal(experts_a[i].up_proj.weight, experts_b[i].up_proj.weight)
            assert torch.equal(experts_a[i].down_proj.weight, experts_b[i].down_proj.weight)

        # Different seed must produce different expert noise.
        assert not torch.equal(experts_a[0].gate_proj.weight, experts_c[0].gate_proj.weight)


def test_step0_parity_gate_finite_and_bounded() -> None:
    torch.manual_seed(11)
    config = _make_tiny_config(global_attn_stride=1)
    teacher = _TinyDenseTeacher(config).eval()
    student = upcycle_from_teacher(
        teacher.state_dict(),
        config,
        noise_std=0.0,
        seed=42,
    ).eval()

    batch = torch.randint(0, config.vocab_size, (2, 10))
    with torch.no_grad():
        teacher_ppl = _compute_ppl(teacher(batch), batch)

    # Exact parity passes with ratio ~= 1.0 <= 2.5.
    res_pass = check_step0_parity(student, [batch], teacher_ppl=teacher_ppl, max_ppl_ratio=2.5)
    assert res_pass["passed"] is True
    assert res_pass["finite_logits"] is True
    assert float(res_pass["ppl_ratio"]) <= 2.5
    assert math.isclose(float(res_pass["ppl_ratio"]), 1.0, rel_tol=1e-3, abs_tol=1e-3)

    # Ratio exceeding threshold fails.
    res_high_ratio = check_step0_parity(
        student,
        [batch],
        teacher_ppl=teacher_ppl / 10.0,
        max_ppl_ratio=2.5,
    )
    assert res_high_ratio["passed"] is False
    assert res_high_ratio["finite_logits"] is True
    assert float(res_high_ratio["ppl_ratio"]) > 2.5

    # NaN logits fail.
    with torch.no_grad():
        student.norm.weight.fill_(float("nan"))
    res_nan = check_step0_parity(student, [batch], teacher_ppl=teacher_ppl, max_ppl_ratio=2.5)
    assert res_nan["passed"] is False
    assert res_nan["finite_logits"] is False

    # Inf logits fail.
    with torch.no_grad():
        student.norm.weight.fill_(float("inf"))
    res_inf = check_step0_parity(student, [batch], teacher_ppl=teacher_ppl, max_ppl_ratio=2.5)
    assert res_inf["passed"] is False
    assert res_inf["finite_logits"] is False


def test_upcycle_from_hf_saves_single_bf16_file_canonical_map_and_tokenizer(
    tmp_path, monkeypatch
) -> None:
    import json
    from pathlib import Path
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from omni_llm.data.templates import NON_THINKING_CHAT_TEMPLATE
    from omni_llm.model.upcycle import upcycle_from_hf

    torch.manual_seed(17)
    config = _make_tiny_config(global_attn_stride=1)
    teacher = _TinyDenseTeacher(config).eval()

    captured_kwargs: dict = {}

    def _fake_model_from_pretrained(model_id: str, **kwargs):
        captured_kwargs.update(kwargs)
        return teacher

    class _FakeSeedTokenizer:
        eos_token = "<|im_end|>"
        eos_token_id = 2
        pad_token = None
        pad_token_id = None
        chat_template = None

        def get_vocab(self) -> dict[str, int]:
            return {
                "<|pad|>": 0,
                "<|im_start|>": 1,
                "<|im_end|>": 2,
                "Hello": 5,
                " hello": 9,
                "HELLO": 12,
                "world": 15,
            }

        def save_pretrained(self, save_dir: str) -> None:
            p = Path(save_dir)
            (p / "tokenizer_config.json").write_text(
                json.dumps(
                    {
                        "eos_token": self.eos_token,
                        "pad_token": self.pad_token,
                        "chat_template": self.chat_template,
                    }
                ),
                encoding="utf-8",
            )
            (p / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", _fake_model_from_pretrained)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: _FakeSeedTokenizer())

    out_dir = upcycle_from_hf("fake/dense-seed", config, tmp_path / "upcycled", noise_std=0.0, seed=42)

    assert captured_kwargs.get("dtype") == torch.bfloat16
    assert "torch_dtype" not in captured_kwargs
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "model.safetensors").is_file()
    assert not (out_dir / "model.safetensors.index.json").exists()
    assert (out_dir / "engram_tables.safetensors").is_file()
    assert (out_dir / "tokenizer_config.json").is_file()

    weights = load_file(str(out_dir / "model.safetensors"), device="cpu")
    assert "embed_tokens.weight" in weights
    assert "lm_head.weight" not in weights
    for k, v in weights.items():
        if v.is_floating_point():
            assert v.dtype == torch.bfloat16, f"{k} expected bfloat16, got {v.dtype}"

    # Canonical vocab map collapsed Hello / " hello" / HELLO to token id 5.
    canon = weights["layers.1.engram.canonical_id"]
    assert canon.dtype == torch.int32
    assert int(canon[5].item()) == 5
    assert int(canon[9].item()) == 5
    assert int(canon[12].item()) == 5
    assert int(canon[15].item()) == 15

    engram = load_file(str(out_dir / "engram_tables.safetensors"), device="cpu")
    assert engram and all(t.dtype == torch.bfloat16 for t in engram.values())

    tok_cfg = json.loads((out_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert tok_cfg["chat_template"] == NON_THINKING_CHAT_TEMPLATE
    assert tok_cfg["pad_token"] == "<|im_end|>"
