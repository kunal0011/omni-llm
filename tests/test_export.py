from __future__ import annotations

import ast
import base64
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file

from omni_llm.data.templates import NON_THINKING_CHAT_TEMPLATE
from omni_llm.export.export_mlx import (
    _is_quantizable_backbone_tensor,
    dequantize_engram_int8,
    export_mlx_bundle,
    quantize_engram_int8,
)
from omni_llm.export.pack_hf import package_hf_repo, render_model_card
from omni_llm.model.configuration_omni import OmniConfig
from omni_llm.model.modeling_omni import OmniForCausalLM

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"
REQUIRED_PY_FILES = (
    "configuration_omni.py",
    "modeling_omni.py",
    "attention.py",
    "moe.py",
    "engram.py",
)
# Base64-encoded legacy brand markers so test source contains no literal legacy terms.
FORBIDDEN_BRAND_TOKENS = tuple(
    base64.b64decode(item).decode("ascii")
    for item in ("cXdlbg==", "ZGVlcHNlZWs=", "ZGV2bG9n", "Y2xhd2Q=")
)


def _make_tiny_model(seed: int = 7) -> OmniForCausalLM:
    torch.manual_seed(seed)
    cfg = OmniConfig.from_yaml(CONFIGS_DIR / "tiny.yaml")
    model = OmniForCausalLM(cfg)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(seed + 100)
        for mod in model.engram_modules():
            for tbl in mod.master_tables:
                tbl.copy_(torch.randn(tbl.shape, generator=gen) * 0.2)
    return model


def _sample_loop_ablation() -> dict[int, dict[str, float]]:
    return {
        1: {"ppl": 18.4, "latency_ms": 12.1, "tokens_per_sec": 820.5},
        2: {"ppl": 16.9, "latency_ms": 19.7, "tokens_per_sec": 504.2},
        3: {"ppl": 15.8, "latency_ms": 27.3, "tokens_per_sec": 361.0},
    }


def _sample_metrics() -> dict[str, float]:
    return {
        "ppl_3x": 15.8,
        "json_valid_rate": 0.96,
        "name_match_rate": 0.91,
        "args_valid_rate": 0.87,
        "abstention_rate": 0.83,
        "skill_route_rate": 0.85,
    }


def test_package_hf_repo_contains_required_artifacts_and_no_optim_state(
    tmp_path: Path,
) -> None:
    model = _make_tiny_model()
    tok_dir = tmp_path / "tokenizer_src"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text('{"version": "1.0"}\n', encoding="utf-8")
    (tok_dir / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|im_end|>"}), encoding="utf-8"
    )
    # Seed decoy training files and reserved release artifacts inside tokenizer_dir to prove exclusion.
    (tok_dir / "optimizer_gpu.pt").write_bytes(b"should-not-copy")
    (tok_dir / "engram_master_fp32.pt").write_bytes(b"should-not-copy")
    (tok_dir / "config.json").write_text('{"decoy": true}\n', encoding="utf-8")
    (tok_dir / "model.safetensors").write_bytes(b"corrupt-decoy-weights")

    out_dir = tmp_path / "hf_release"
    result = package_hf_repo(
        model=model,
        output_dir=out_dir,
        stage="instruct",
        repo_id="kunal0011/omni-7b-instruct",
        metrics=_sample_metrics(),
        loop_ablation=_sample_loop_ablation(),
        tokenizer_dir=tok_dir,
    )
    assert result == out_dir

    # Required files present.
    for filename in (
        *REQUIRED_PY_FILES,
        "config.json",
        "model.safetensors",
        "engram_tables.safetensors",
        "generation_config.json",
        "LICENSE",
        "README.md",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        assert (out_dir / filename).is_file(), f"Missing artifact: {filename}"

    # Zero optimizer or fp32 master files anywhere in the release dir.
    names = [p.name for p in out_dir.rglob("*")]
    assert not any(n.startswith("optimizer_") and n.endswith(".pt") for n in names)
    assert "engram_master_fp32.pt" not in names

    # config.json carries auto_map for trust_remote_code=True (not overwritten by decoy tokenizer_dir file).
    config_data = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert "decoy" not in config_data
    assert config_data["auto_map"]["AutoConfig"] == "configuration_omni.OmniConfig"
    assert config_data["auto_map"]["AutoModelForCausalLM"] == "modeling_omni.OmniForCausalLM"

    # generation_config.json must not leak MoE routing top_k.
    gen_data = json.loads((out_dir / "generation_config.json").read_text(encoding="utf-8"))
    assert "top_k" not in gen_data

    # tokenizer_config.json carries the non-thinking ChatML/Hermes chat_template.
    tok_cfg = json.loads((out_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert tok_cfg["chat_template"] == NON_THINKING_CHAT_TEMPLATE

    # model.safetensors: tied weights deduped and all floating tensors stored in bfloat16.
    model_tensors = load_file(str(out_dir / "model.safetensors"), device="cpu")
    assert "embed_tokens.weight" in model_tensors
    assert "lm_head.weight" not in model_tensors
    for name, tensor in model_tensors.items():
        if tensor.is_floating_point():
            assert tensor.dtype == torch.bfloat16, f"{name} has dtype {tensor.dtype}, expected bfloat16"

    # engram_tables.safetensors strictly in bfloat16.
    engram_tensors = load_file(str(out_dir / "engram_tables.safetensors"), device="cpu")
    assert engram_tensors
    for name, tensor in engram_tensors.items():
        assert tensor.dtype == torch.bfloat16, f"{name} has dtype {tensor.dtype}, expected bfloat16"

    # Copied Python modeling files must be standalone: valid syntax & zero omni_llm.model.* imports.
    for py_name in REQUIRED_PY_FILES:
        source = (out_dir / py_name).read_text(encoding="utf-8")
        assert "omni_llm.model." not in source, f"Unrewritten omni_llm.model. import in {py_name}"
        tree = ast.parse(source, filename=py_name)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("omni_llm.model"), (
                    f"AST found omni_llm.model import in {py_name}: {node.module}"
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("omni_llm.model"), (
                        f"AST found omni_llm.model import in {py_name}: {alias.name}"
                    )


def test_model_card_discloses_licenses_mlx_and_ablation() -> None:
    cfg = OmniConfig.from_yaml(CONFIGS_DIR / "tiny.yaml")
    card = render_model_card(
        stage="instruct",
        repo_id="kunal0011/omni-7b-instruct",
        config=cfg,
        metrics=_sample_metrics(),
        loop_ablation=_sample_loop_ablation(),
    )

    assert "Omni-7B" in card
    assert "kunal0011/omni-7b-instruct" in card
    assert "Apache 2.0" in card
    assert "apache-2.0" in card
    assert "ODC-By-1.0" in card
    assert "MLX" in card
    assert "non-thinking" in card.lower()
    assert "1×" in card
    assert "2×" in card
    assert "3×" in card
    assert "json_valid_rate" in card
    assert "0.9600" in card or "96.0%" in card
    assert "name_match_rate" in card
    assert "args_valid_rate" in card
    assert "abstention_rate" in card
    assert "skill_route_rate" in card

    lower_card = card.lower()
    for token in FORBIDDEN_BRAND_TOKENS:
        assert token not in lower_card, f"Found forbidden brand token {token!r} in Model Card"


def test_engram_int8_quantization_roundtrip_error_bounded() -> None:
    torch.manual_seed(123)
    tensor = torch.randn(257, 16, dtype=torch.float32) * 0.5
    # Include an all-zero row to exercise zero-scale guard cleanly.
    tensor[0].zero_()

    q, scales = quantize_engram_int8(tensor)
    assert q.shape == tensor.shape
    assert q.dtype == torch.int8
    assert scales.shape == (tensor.shape[0],)
    assert scales.dtype == torch.float16
    assert int(q.min().item()) >= -127
    assert int(q.max().item()) <= 127

    recon = dequantize_engram_int8(q, scales)
    assert recon.shape == tensor.shape
    assert recon.dtype == torch.float32
    assert torch.all(recon[0] == 0.0)

    # Max relative error normalized by per-row L-inf norm stays well under 2%.
    row_max = tensor.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    max_rel_err = ((recon - tensor).abs() / row_max).max().item()
    assert max_rel_err < 0.02, f"Max relative error {max_rel_err:.4%} exceeded 2%"


def test_mlx_backbone_quantization_eligibility() -> None:
    assert _is_quantizable_backbone_tensor("layers.0.self_attn.q_proj.weight", (128, 64))
    assert _is_quantizable_backbone_tensor("layers.0.mlp.experts.0.gate_proj.weight", (256, 128))
    assert _is_quantizable_backbone_tensor("embed_tokens.weight", (512, 64))

    assert not _is_quantizable_backbone_tensor("loop_embed", (3, 64))
    assert not _is_quantizable_backbone_tensor("loop_gate", (3, 12))
    assert not _is_quantizable_backbone_tensor("layers.0.mlp.expert_bias", (3, 64))
    assert not _is_quantizable_backbone_tensor("layers.0.mlp.router.weight", (16, 64))
    assert not _is_quantizable_backbone_tensor("exit_gate.weight", (3, 64))
    assert not _is_quantizable_backbone_tensor("layers.0.engram.beta", (1, 64))
    assert not _is_quantizable_backbone_tensor("layers.0.engram.canonical_id", (512, 64))
    assert not _is_quantizable_backbone_tensor("layers.0.input_layernorm.weight", (64, 64))
    assert not _is_quantizable_backbone_tensor("norm.weight", (64, 64))
    assert not _is_quantizable_backbone_tensor("layers.0.self_attn.q_proj.weight", (128, 32))
    assert not _is_quantizable_backbone_tensor("layers.0.self_attn.q_proj.bias", (128, 64))


def test_export_mlx_bundle_writes_manifest_and_quantized_engram(tmp_path: Path) -> None:
    model = _make_tiny_model(seed=11)
    ckpt_dir = tmp_path / "hf_ckpt"
    package_hf_repo(
        model=model,
        output_dir=ckpt_dir,
        stage="base",
        repo_id="kunal0011/omni-7b-base",
        metrics={"ppl_3x": 19.2},
        loop_ablation=_sample_loop_ablation(),
    )
    # Place decoy training files in ckpt_dir to verify they never leak into MLX output.
    (ckpt_dir / "optimizer_gpu.pt").write_bytes(b"ignore")
    (ckpt_dir / "engram_master_fp32.pt").write_bytes(b"ignore")

    mlx_out = tmp_path / "mlx_bundle"
    with patch.dict(sys.modules, {"mlx": None, "mlx.core": None, "mlx_lm": None}):
        bundle_path = export_mlx_bundle(ckpt_dir=ckpt_dir, output_dir=mlx_out, bits=4, engram_bits=8)

    assert bundle_path == mlx_out
    assert (mlx_out / "mlx_manifest.json").is_file()
    assert (mlx_out / "engram_int8.safetensors").is_file()

    out_names = {p.name for p in mlx_out.rglob("*")}
    assert "optimizer_gpu.pt" not in out_names
    assert "engram_master_fp32.pt" not in out_names

    manifest = json.loads((mlx_out / "mlx_manifest.json").read_text(encoding="utf-8"))
    assert manifest["backbone_bits"] == 4
    assert manifest["engram_bits"] == 8
    assert manifest["engram_file"] == "engram_int8.safetensors"
    assert manifest["runtime"] == "mlx-only"
    assert manifest["architecture"]["max_loops"] == model.config.max_loops
    assert manifest["architecture"]["routing_mode"] == model.config.routing_mode
    assert manifest["architecture"]["global_attn_stride"] == model.config.global_attn_stride
    assert manifest["backbone_quantize"]["status"] == "skipped"
    assert manifest["engram_tables"]

    quant_tensors = load_file(str(mlx_out / "engram_int8.safetensors"), device="cpu")
    raw_engram = load_file(str(ckpt_dir / "engram_tables.safetensors"), device="cpu")
    for table_name, raw_t in raw_engram.items():
        q_key = f"{table_name}.q"
        s_key = f"{table_name}.scale"
        assert q_key in quant_tensors
        assert s_key in quant_tensors
        assert quant_tensors[q_key].dtype == torch.int8
        assert quant_tensors[s_key].dtype == torch.float16
        assert quant_tensors[q_key].shape == raw_t.shape
        assert quant_tensors[s_key].shape == (raw_t.shape[0],)


def test_from_pretrained_trust_remote_code_restores_engram_bf16_and_logits(
    tmp_path: Path,
) -> None:
    from transformers import AutoModelForCausalLM

    model = _make_tiny_model(seed=29)
    with torch.no_grad():
        for mod in model.engram_modules():
            mod.beta.fill_(0.75)
            for idx, tbl in enumerate(mod.master_tables):
                tbl.fill_(0.1 * (idx + 1))

    assert model.config.engram_master_dtype == "float32"
    out_dir = tmp_path / "hf_packed_roundtrip"
    package_hf_repo(
        model=model,
        output_dir=out_dir,
        stage="instruct",
        repo_id="kunal0011/omni-7b-instruct",
        metrics=_sample_metrics(),
        loop_ablation=_sample_loop_ablation(),
    )

    # Caller's in-memory config stays float32 while packed release config.json uses bfloat16.
    assert model.config.engram_master_dtype == "float32"
    packed_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert packed_cfg["engram_master_dtype"] == "bfloat16"

    reloaded = AutoModelForCausalLM.from_pretrained(
        str(out_dir),
        trust_remote_code=True,
        dtype=torch.bfloat16,
    )
    reloaded.eval()

    assert reloaded.config.engram_master_dtype == "bfloat16"
    orig_mods = model.engram_modules()
    rel_mods = reloaded.engram_modules()
    assert len(orig_mods) == len(rel_mods) > 0
    for orig_mod, rel_mod in zip(orig_mods, rel_mods):
        for orig_tbl, rel_tbl in zip(orig_mod.master_tables, rel_mod.master_tables):
            assert rel_tbl.device.type == "cpu"
            assert rel_tbl.dtype == torch.bfloat16
            assert torch.equal(rel_tbl, orig_tbl.to(torch.bfloat16))

    # Build a bfloat16 reference copy with bf16-roundtripped Engram tables and check logit parity.
    ref_model = model.to(dtype=torch.bfloat16).eval()
    ref_model.load_engram_tables(ref_model.export_engram_bf16())
    input_ids = torch.randint(0, model.config.vocab_size, (2, 10))
    with torch.no_grad():
        ref_logits = ref_model(input_ids=input_ids, num_loops=3).logits
        rel_logits = reloaded(input_ids=input_ids, num_loops=3).logits
    assert torch.allclose(ref_logits, rel_logits, atol=1e-3, rtol=1e-3)

    # Zeroing Engram tables on reloaded must change logits, proving non-random Engram restoration.
    with torch.no_grad():
        for mod in rel_mods:
            for tbl in mod.master_tables:
                tbl.zero_()
        zero_logits = reloaded(input_ids=input_ids, num_loops=3).logits
    assert not torch.allclose(rel_logits, zero_logits, atol=1e-4)
