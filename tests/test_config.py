from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from transformers import GenerationConfig

from omni_llm.model.configuration_omni import OmniConfig, generate_engram_primes

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def test_tiny_yaml_loads_and_validates() -> None:
    cfg = OmniConfig.from_yaml(CONFIGS_DIR / "tiny.yaml")
    assert cfg.model_type == "omni_llm"
    assert cfg.num_physical_layers == 4
    assert cfg.logical_layer_count() == 8
    assert cfg.logical_layer_count(1) == 4
    assert cfg.logical_layer_count(2) == 6
    assert cfg.logical_layer_count(3) == 8
    assert cfg.num_experts == 4
    assert cfg.routing_mode == "paired"
    assert cfg.hidden_size == 64
    assert cfg.vocab_size == 512
    assert cfg.engram_layers == [0]
    assert cfg.engram_ngram_orders == [2, 3]
    assert cfg.engram_heads_per_order == 4
    assert cfg.engram_dim == 8
    assert len(cfg.engram_table_sizes) == 8
    assert len(set(cfg.engram_table_sizes)) == 8
    assert cfg.engram_table_sizes[0] == 257
    assert all(_is_prime(p) for p in cfg.engram_table_sizes)
    assert len(cfg.engram_hash_multipliers) == 8
    assert len(set(cfg.engram_hash_multipliers)) == 8
    assert all(m % 2 == 1 and m > 0 for m in cfg.engram_hash_multipliers)
    assert cfg.is_core_layer(0) is False
    assert cfg.is_core_layer(1) is True
    assert cfg.is_core_layer(2) is True
    assert cfg.is_core_layer(3) is False


def test_base_7b_exact_parameter_counts() -> None:
    cfg = OmniConfig.from_yaml(CONFIGS_DIR / "base_7b.yaml")
    counts = cfg.estimate_parameter_counts()

    assert abs(counts["grand_total"] - 7_243_000_000) <= 5_000_000
    assert abs(counts["gpu_total"] - 2_123_000_000) <= 5_000_000
    assert abs(counts["gpu_active_1x"] - 537_730_000) <= 2_000_000
    assert abs(counts["gpu_effective_3x"] - 915_670_000) <= 2_000_000
    assert abs(counts["engram_tables"] - 5_120_000_000) <= 5_000_000

    assert len(cfg.engram_table_sizes) == 16
    assert len(set(cfg.engram_table_sizes)) == 16
    assert cfg.engram_table_sizes[0] == 2_500_009
    assert all(_is_prime(p) for p in cfg.engram_table_sizes)
    assert cfg.engram_table_sizes == generate_engram_primes(16, start=2_500_009)
    assert len(cfg.engram_hash_multipliers) == 16
    assert len(set(cfg.engram_hash_multipliers)) == 16
    assert all(m % 2 == 1 and m > 0 for m in cfg.engram_hash_multipliers)

    raw = yaml.safe_load((CONFIGS_DIR / "base_7b.yaml").read_text())
    assert set(["a100_40gb", "a100_80gb", "h100_80gb"]).issubset(raw["profiles"].keys())


def test_hybrid_attention_pattern_7b() -> None:
    cfg = OmniConfig.from_yaml(CONFIGS_DIR / "base_7b.yaml")
    global_layers = [i for i in range(cfg.num_physical_layers) if cfg.is_global_attention(i)]
    assert global_layers == [3, 7, 11, 15, 19, 23]


def test_config_roundtrip_json(tmp_path: Path) -> None:
    cfg = OmniConfig.from_yaml(CONFIGS_DIR / "tiny.yaml")
    cfg.save_pretrained(tmp_path)
    loaded = OmniConfig.from_pretrained(tmp_path)

    assert loaded.model_type == "omni_llm"
    assert loaded.auto_map == {
        "AutoConfig": "configuration_omni.OmniConfig",
        "AutoModelForCausalLM": "modeling_omni.OmniForCausalLM",
    }
    for field_name in (
        "vocab_size",
        "hidden_size",
        "num_prelude_layers",
        "num_core_layers",
        "num_coda_layers",
        "max_loops",
        "default_num_loops",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "rms_norm_eps",
        "rope_theta",
        "max_position_embeddings",
        "sliding_window_size",
        "global_attn_stride",
        "num_experts",
        "expert_intermediate_size",
        "top_k",
        "routing_mode",
        "router_bias_gamma",
        "router_z_loss_coef",
        "engram_layers",
        "engram_ngram_orders",
        "engram_heads_per_order",
        "engram_dim",
        "engram_table_sizes",
        "engram_hash_multipliers",
        "engram_conv_kernel",
        "engram_master_dtype",
        "enable_early_exit",
        "early_exit_threshold",
        "tie_word_embeddings",
        "canonical_vocab_map_path",
    ):
        assert getattr(loaded, field_name) == getattr(cfg, field_name)


def test_invalid_expert_count_rejected() -> None:
    with pytest.raises(ValueError, match="even"):
        OmniConfig(routing_mode="paired", num_experts=5)


def test_stage_configs_parse() -> None:
    for name in ("sft_7b.yaml", "dpo_7b.yaml", "grpo_7b.yaml"):
        raw = yaml.safe_load((CONFIGS_DIR / name).read_text())
        assert isinstance(raw, dict)
        assert "stage" in raw
        assert "model_config" in raw


def test_from_yaml_rejects_unknown_model_keys(tmp_path: Path) -> None:
    raw = yaml.safe_load((CONFIGS_DIR / "tiny.yaml").read_text())
    raw["model"]["sliding_window"] = 32
    bad_yaml = tmp_path / "bad_tiny.yaml"
    bad_yaml.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValueError, match="sliding_window"):
        OmniConfig.from_yaml(bad_yaml)


def test_default_generation_config_excludes_moe_top_k() -> None:
    cfg = OmniConfig.from_yaml(CONFIGS_DIR / "tiny.yaml")
    assert cfg.top_k == 2
    gc = cfg.default_generation_config()
    assert gc.top_k == GenerationConfig().top_k

