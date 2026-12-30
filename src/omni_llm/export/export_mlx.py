"""Native Apple M4 Pro MLX-only export utilities for Omni-7B."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

_ARCH_MANIFEST_KEYS: tuple[str, ...] = (
    "num_prelude_layers",
    "num_core_layers",
    "num_coda_layers",
    "max_loops",
    "default_num_loops",
    "hidden_size",
    "vocab_size",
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
    "engram_layers",
    "engram_ngram_orders",
    "engram_heads_per_order",
    "engram_dim",
    "engram_table_sizes",
    "engram_hash_multipliers",
    "engram_conv_kernel",
    "tie_word_embeddings",
)

_TOKENIZER_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
)


def quantize_engram_int8(tensor: Tensor) -> tuple[Tensor, Tensor]:
    """Quantize a 2D Engram table using per-row symmetric INT8 ``[-127, 127]`` and ``float16`` scales."""
    if tensor.ndim != 2:
        raise ValueError(f"Expected 2D tensor [rows, dim], got shape {tuple(tensor.shape)}")
    if not tensor.is_floating_point():
        raise TypeError(f"Expected floating-point tensor, got dtype {tensor.dtype}")

    t_fp32 = tensor.detach().to(device="cpu", dtype=torch.float32)
    abs_max = t_fp32.abs().amax(dim=-1, keepdim=True)
    scales_fp32 = torch.where(abs_max > 0, abs_max / 127.0, torch.ones_like(abs_max))
    scales_fp16 = scales_fp32.to(dtype=torch.float16)

    # Quantize against the exact stored float16 scale to match dequantization.
    denom = scales_fp16.to(dtype=torch.float32)
    scaled = torch.where(denom > 0, t_fp32 / denom, torch.zeros_like(t_fp32))
    q = torch.clamp(torch.round(scaled), -127.0, 127.0).to(dtype=torch.int8).contiguous()
    return q, scales_fp16.squeeze(-1).contiguous()


def dequantize_engram_int8(q: Tensor, scales: Tensor) -> Tensor:
    """Dequantize per-row symmetric INT8 Engram weights back to ``float32``."""
    if q.ndim != 2:
        raise ValueError(f"Expected 2D quantized tensor [rows, dim], got shape {tuple(q.shape)}")
    if q.dtype != torch.int8:
        raise TypeError(f"Expected int8 quantized tensor, got dtype {q.dtype}")
    if scales.ndim != 1 or scales.shape[0] != q.shape[0]:
        raise ValueError(
            f"Expected 1D scales of length {q.shape[0]}, got shape {tuple(scales.shape)}"
        )

    return (
        q.detach().to(device="cpu", dtype=torch.float32)
        * scales.detach().to(device="cpu", dtype=torch.float32).unsqueeze(-1)
    ).contiguous()


_NON_QUANTIZABLE_SEGMENTS: frozenset[str] = frozenset(
    {
        "loop_embed",
        "loop_gate",
        "expert_bias",
        "router",
        "exit_gate",
        "beta",
        "canonical_id",
        "norm",
    }
)


def _is_quantizable_backbone_tensor(
    name: str,
    shape: tuple[int, ...],
    group_size: int = 64,
) -> bool:
    """Return True only for 2D ``*.weight`` linear/embedding tensors safe for MLX quantization."""
    if not name.endswith(".weight"):
        return False
    if len(shape) != 2 or shape[-1] % group_size != 0:
        return False
    parts = name.split(".")
    for part in parts:
        if part in _NON_QUANTIZABLE_SEGMENTS or "norm" in part:
            return False
    return True


def _try_quantize_mlx_backbone(ckpt_dir: Path, output_dir: Path, bits: int) -> dict[str, Any]:
    """Lazily invoke ``mlx.core`` weight quantization only when MLX is installed."""
    try:
        import mlx.core as mx  # type: ignore[import-not-found]
    except ImportError:
        return {
            "status": "skipped",
            "reason": "mlx is not installed in this environment",
            "backbone_quantized": False,
        }

    model_file = ckpt_dir / "model.safetensors"
    if not model_file.is_file():
        return {
            "status": "skipped",
            "reason": f"missing {model_file.name}",
            "backbone_quantized": False,
        }

    raw_weights = mx.load(str(model_file))
    quantized_weights: dict[str, Any] = {}
    quant_group_size = 64
    for name, arr in raw_weights.items():
        if _is_quantizable_backbone_tensor(name, tuple(arr.shape), group_size=quant_group_size):
            w_q, scales, biases = mx.quantize(arr, group_size=quant_group_size, bits=bits)
            stem = name[:-7]
            quantized_weights[f"{stem}.weight"] = w_q
            quantized_weights[f"{stem}.scales"] = scales
            quantized_weights[f"{stem}.biases"] = biases
        else:
            quantized_weights[name] = arr

    backbone_path = output_dir / f"backbone_q{bits}.safetensors"
    mx.save_safetensors(str(backbone_path), quantized_weights)
    return {
        "status": "completed",
        "backbone_quantized": True,
        "backbone_file": backbone_path.name,
        "group_size": quant_group_size,
    }


def export_mlx_bundle(
    ckpt_dir: Path,
    output_dir: Path,
    bits: int = 4,
    engram_bits: int = 8,
) -> Path:
    """Export an MLX-only Apple Silicon bundle with quantized ``engram_int8.safetensors`` and manifest.

    ``mlx`` is imported lazily inside the backbone quantization helper so CPU-only CI runs
    cleanly with zero Apple Silicon dependencies.
    """
    if bits not in (4, 8):
        raise ValueError(f"Unsupported backbone quantization bits={bits}; expected 4 or 8")
    if engram_bits != 8:
        raise ValueError(f"Unsupported engram_bits={engram_bits}; only 8-bit per-row INT8 is supported")

    ckpt_path = Path(ckpt_dir)
    out_path = Path(output_dir)
    if not ckpt_path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_path}")

    config_path = ckpt_path / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config.json in checkpoint directory: {ckpt_path}")
    config_data = json.loads(config_path.read_text(encoding="utf-8"))

    engram_path = ckpt_path / "engram_tables.safetensors"
    if not engram_path.is_file():
        raise FileNotFoundError(
            f"Missing engram_tables.safetensors in checkpoint directory: {ckpt_path}"
        )

    out_path.mkdir(parents=True, exist_ok=True)

    raw_engram = load_file(str(engram_path), device="cpu")
    quantized_engram: dict[str, Tensor] = {}
    engram_metadata: list[dict[str, Any]] = []
    for table_name in sorted(raw_engram.keys()):
        q, scales = quantize_engram_int8(raw_engram[table_name])
        q_key = f"{table_name}.q"
        scale_key = f"{table_name}.scale"
        quantized_engram[q_key] = q
        quantized_engram[scale_key] = scales
        engram_metadata.append(
            {
                "name": table_name,
                "shape": list(raw_engram[table_name].shape),
                "q_key": q_key,
                "scale_key": scale_key,
            }
        )

    engram_out_name = "engram_int8.safetensors"
    save_file(
        quantized_engram,
        str(out_path / engram_out_name),
        metadata={"format": "pt", "quant": "per_row_symmetric_int8_fp16_scale"},
    )

    backbone_result = _try_quantize_mlx_backbone(ckpt_path, out_path, bits=bits)

    shutil.copy2(config_path, out_path / "config.json")
    for tok_file in _TOKENIZER_FILES:
        src = ckpt_path / tok_file
        if src.is_file():
            shutil.copy2(src, out_path / tok_file)

    architecture = {key: config_data[key] for key in _ARCH_MANIFEST_KEYS if key in config_data}
    manifest: dict[str, Any] = {
        "format": "omni-mlx-v1",
        "runtime": "mlx-only",
        "model_type": config_data.get("model_type", "omni_llm"),
        "backbone_bits": int(bits),
        "engram_bits": int(engram_bits),
        "engram_file": engram_out_name,
        "engram_quantization": "per_row_symmetric_int8_fp16_scale",
        "engram_tables": engram_metadata,
        "backbone_quantize": backbone_result,
        "architecture": architecture,
        "runtime_notes": (
            "Exact local Apple Silicon runtime uses native MLX only (4-bit/8-bit backbone + mmap "
            "per-row symmetric INT8 Engram tables with float16 scales). Supports 1x/2x/3x looped core "
            "(loop_embed[k], tanh(loop_gate[k, i])), paired Group A/B MoE routing with per-loop "
            "expert_bias, and hybrid sliding-window + global GQA with QK-Norm. Standard GGUF "
            "runtimes are not supported."
        ),
    }
    (out_path / "mlx_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_path


__all__ = [
    "dequantize_engram_int8",
    "export_mlx_bundle",
    "quantize_engram_int8",
]
