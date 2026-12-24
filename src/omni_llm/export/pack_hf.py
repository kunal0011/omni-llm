"""Hugging Face Hub packaging, standalone remote-code rewriting, and Model Card rendering."""

from __future__ import annotations

import ast
import copy
import fnmatch
import json
import re
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

from omni_llm.data.streaming import STAGE_REGISTRIES
from omni_llm.data.templates import NON_THINKING_CHAT_TEMPLATE
from omni_llm.model.configuration_omni import OmniConfig
from omni_llm.model.modeling_omni import OmniForCausalLM
from omni_llm.training.checkpoint import HF_RELEASE_IGNORE_PATTERNS, _collect_tied_skip_keys

STANDALONE_MODEL_FILES: tuple[str, ...] = (
    "configuration_omni.py",
    "modeling_omni.py",
    "attention.py",
    "moe.py",
    "engram.py",
)

_RELATIVE_IMPORT_FROM_RE = re.compile(
    r"^(\s*)from\s+omni_llm\.model\.([A-Za-z_][A-Za-z0-9_]*)\s+import\s+",
    re.MULTILINE,
)

_FORBIDDEN_FILENAMES = (
    "engram_master_fp32.pt",
)

RESERVED_RELEASE_FILES: frozenset[str] = frozenset(
    (
        *STANDALONE_MODEL_FILES,
        "config.json",
        "model.safetensors",
        "engram_tables.safetensors",
        "generation_config.json",
        "LICENSE",
        "README.md",
    )
)


def _rewrite_model_imports_to_relative(source: str, filename: str) -> str:
    """Rewrite ``from omni_llm.model.<mod> import`` statements to sibling-relative imports."""
    rewritten = _RELATIVE_IMPORT_FROM_RE.sub(r"\1from .\2 import ", source)
    tree = ast.parse(rewritten, filename=filename)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("omni_llm.model"):
            raise ValueError(
                f"Unrewritten omni_llm.model import remained in {filename}: {node.module}"
            )
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("omni_llm.model"):
                    raise ValueError(
                        f"Unsupported direct omni_llm.model import in {filename}: {alias.name}"
                    )
    return rewritten


def _is_ignored_release_file(name: str) -> bool:
    if name in _FORBIDDEN_FILENAMES:
        return True
    return any(fnmatch.fnmatch(name, pattern) for pattern in HF_RELEASE_IGNORE_PATTERNS)


def _format_param_count(count: int) -> str:
    if count >= 1_000_000_000:
        return f"{count / 1_000_000_000:.3f}B"
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    return f"{count:,}"


def _format_metric_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if value != value:  # NaN check
            return "N/A"
        return f"{value:.4f}"
    if isinstance(value, int):
        return str(value)
    return str(value)


def _lookup_loop_row(loop_ablation: dict[Any, Any], loop_count: int) -> dict[str, Any]:
    candidates: tuple[Any, ...] = (
        loop_count,
        str(loop_count),
        f"{loop_count}x",
        f"{loop_count}×",
    )
    for key in candidates:
        if key in loop_ablation and isinstance(loop_ablation[key], dict):
            return loop_ablation[key]
    return {}


def _build_dataset_license_table() -> list[str]:
    lines = [
        "| Stage | Dataset | Config | Split | Mix | License |",
        "|---|---|---|---|---|---|",
    ]
    seen: set[tuple[str, str, str | None]] = set()
    for stage_name, specs in STAGE_REGISTRIES.items():
        for spec in specs:
            dedup_key = (stage_name, spec.name, spec.config)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            cfg_label = spec.config if spec.config else "default"
            mix_label = f"{spec.weight * 100:.0f}%"
            lines.append(
                f"| `{stage_name}` | `{spec.name}` | `{cfg_label}` | `{spec.split}` | {mix_label} | `{spec.license}` |"
            )
    return lines


def _flatten_metrics(metrics: dict[str, Any], prefix: str = "") -> list[tuple[str, Any]]:
    rows: list[tuple[str, Any]] = []
    for key, value in metrics.items():
        label = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            rows.extend(_flatten_metrics(value, prefix=label))
        else:
            rows.append((label, value))
    return rows


def render_model_card(
    stage: str,
    repo_id: str,
    config: OmniConfig,
    metrics: dict[str, Any],
    loop_ablation: dict[Any, Any],
) -> str:
    """Render a Hugging Face Model Card for an Omni-7B release checkpoint."""
    stage_norm = str(stage).strip().lower() or "release"
    params = config.estimate_parameter_counts()
    logical_3x = config.logical_layer_count(config.default_num_loops)

    lines: list[str] = [
        "---",
        "license: apache-2.0",
        "library_name: transformers",
        "pipeline_tag: text-generation",
        "tags:",
        "  - omni-7b",
        "  - moe",
        "  - looped-transformer",
        "  - engram",
        "  - tool-calling",
        "  - mcp",
        "  - mlx",
        f"  - {stage_norm}",
        "---",
        "",
        f"# Omni-7B ({stage_norm}) — `{repo_id}`",
        "",
        "Omni-7B is a Looped Transformer + Paired Sparse Mixture-of-Experts (MoE) + Host-Offloaded Engram N-Gram language model with native tool-calling, MCP schema, and skill-routing capabilities.",
        "",
        "## Architecture Summary",
        "",
        f"- **Layout:** `{config.num_prelude_layers}` prelude + `{config.num_core_layers} × {config.default_num_loops}` looped core + `{config.num_coda_layers}` coda (`{config.num_physical_layers}` physical layers, `{logical_3x}` logical steps at default `{config.default_num_loops}×`).",
        f"- **Hidden Size / Vocab:** `d_model = {config.hidden_size}`, `vocab_size = {config.vocab_size:,}` (tied input/output embeddings).",
        f"- **Attention:** Hybrid local sliding-window (`window = {config.sliding_window_size}`) + global GQA (`{config.num_attention_heads}` Q / `{config.num_key_value_heads}` KV heads, `head_dim = {config.head_dim}`, global stride `{config.global_attn_stride}`, QK-Norm, RoPE `theta = {config.rope_theta:g}`).",
        f"- **Sparse MoE:** `{config.num_experts}` SwiGLU experts (`d_exp = {config.expert_intermediate_size}`), `top_k = {config.top_k}`, `routing_mode = {config.routing_mode}` with aux-loss-free per-loop router bias.",
        f"- **Host-Offloaded Engram:** Layers `{config.engram_layers}`, orders `{config.engram_ngram_orders}`, `{config.engram_heads_per_order}` hash heads/order (`{config.engram_table_count}` prime tables, `d_mem = {config.engram_dim}`), exported strictly in `bfloat16` (`engram_tables.safetensors`).",
        "- **Chat & Tool Mode:** Default **non-thinking** ChatML + Hermes tool mode (`<tools>`, `<tool_call>`, `<tool_response>`) with zero forced reasoning-tag wrappers.",
        "",
        "| Component | Parameters | Placement |",
        "|---|---|---|",
        f"| GPU Total | `{_format_param_count(params['gpu_total'])}` | GPU (`bfloat16`) |",
        f"| GPU Active (`1×`) | `{_format_param_count(params['gpu_active_1x'])}` | GPU |",
        f"| GPU Effective Active (`{config.default_num_loops}×`) | `{_format_param_count(params['gpu_effective_3x'])}` | GPU |",
        f"| Host Engram Tables | `{_format_param_count(params['engram_tables'])}` | Host CPU RAM (`bfloat16` / `mmap`) |",
        f"| **Grand Total** | **`{_format_param_count(params['grand_total'])}`** | **GPU + Host** |",
        "",
        "## Local Runtime Note (MLX-Only Exact Support)",
        "",
        "Exact local inference on Apple Silicon (e.g., Apple M4 Pro) is provided exclusively by **native MLX** via `export_mlx.py` (4-bit MLX GPU backbone + `mmap` per-row symmetric INT8 Engram tables with `float16` scales) alongside Hugging Face `trust_remote_code=True`.",
        "Standard GGUF runtimes are not supported because stock GGUF kernels do not implement host-offloaded Engram tables, paired Group A/B sigmoid routing with per-loop bias, `loop_embed[k]`, `tanh(loop_gate[k, i])`, or hybrid per-layer sliding-window attention.",
        "",
        "## Loop Ablation (`1×` / `2×` / `3×`)",
        "",
        "| Loops | Perplexity | Latency (ms) | Throughput (tokens/s) |",
        "|---|---|---|---|",
    ]

    for k in (1, 2, 3):
        row = _lookup_loop_row(loop_ablation, k)
        ppl_str = _format_metric_value(row["ppl"]) if "ppl" in row else "N/A"
        lat_str = _format_metric_value(row["latency_ms"]) if "latency_ms" in row else "N/A"
        tps_str = _format_metric_value(row["tokens_per_sec"]) if "tokens_per_sec" in row else "N/A"
        lines.append(f"| `{k}×` | {ppl_str} | {lat_str} | {tps_str} |")

    lines.extend(
        [
            "",
            "## Evaluation & Tool / MCP Compliance Metrics",
            "",
            "| Metric | Value |",
            "|---|---|",
        ]
    )

    metric_rows = _flatten_metrics(metrics)
    if metric_rows:
        for key, value in metric_rows:
            lines.append(f"| `{key}` | {_format_metric_value(value)} |")
    else:
        lines.append("| `status` | No metrics recorded |")

    lines.extend(
        [
            "",
            "## Usage (`transformers`)",
            "",
            "```python",
            "from transformers import AutoModelForCausalLM, AutoTokenizer",
            "",
            f'repo_id = "{repo_id}"',
            "tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)",
            "model = AutoModelForCausalLM.from_pretrained(repo_id, trust_remote_code=True)",
            "```",
            "",
            "## Licensing & Upstream Dataset Attributions",
            "",
            "Omni-7B model code and released weights are licensed under **Apache 2.0**.",
            "Upstream training datasets retain their original licenses, listed below (including `ODC-By-1.0`, `Apache 2.0`, and `MIT` datasets):",
            "",
            *_build_dataset_license_table(),
            "",
            "Release archives intentionally omit optimizer state files (`optimizer_*.pt`) and full-precision training master tables (`engram_master_fp32.pt`).",
            "",
        ]
    )

    return "\n".join(lines)


def package_hf_repo(
    model: OmniForCausalLM,
    output_dir: Path,
    stage: str,
    repo_id: str,
    metrics: dict[str, Any],
    loop_ablation: dict[Any, Any],
    tokenizer_dir: Path | None = None,
) -> Path:
    """Package a self-contained Hugging Face Hub repo directory with standalone remote code.

    All floating-point weights in ``model.safetensors`` (with tied weights deduplicated)
    and all Engram tables in ``engram_tables.safetensors`` are exported strictly in
    ``bfloat16``. Optimizer states and ``engram_master_fp32.pt`` are never written or copied.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Copy standalone model Python files with sibling-relative imports.
    model_src_dir = Path(__file__).resolve().parent.parent / "model"
    for filename in STANDALONE_MODEL_FILES:
        src_file = model_src_dir / filename
        if not src_file.is_file():
            raise FileNotFoundError(f"Required modeling file not found: {src_file}")
        source = src_file.read_text(encoding="utf-8")
        rewritten = _rewrite_model_imports_to_relative(source, filename=filename)
        (out / filename).write_text(rewritten, encoding="utf-8")

    # 2. Save config.json (carrying auto_map for trust_remote_code=True and bf16 Engram inference dtype).
    release_config = copy.deepcopy(model.config)
    release_config.engram_master_dtype = "bfloat16"
    release_config.to_json_file(str(out / "config.json"))

    # 3. Save generation_config.json without leaking MoE routing top_k.
    gen_config = model.config.default_generation_config()
    gen_payload = gen_config.to_diff_dict()
    gen_payload.pop("top_k", None)
    (out / "generation_config.json").write_text(
        json.dumps(gen_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # 4. Save model.safetensors (tied weights deduped, floating-point tensors strictly bf16).
    raw_state = model.state_dict()
    skip_tied = _collect_tied_skip_keys(model, raw_state)
    model_tensors: dict[str, torch.Tensor] = {}
    for key, tensor in raw_state.items():
        if key in skip_tied:
            continue
        cpu_t = tensor.detach().to(device="cpu")
        if cpu_t.is_floating_point():
            cpu_t = cpu_t.to(dtype=torch.bfloat16)
        model_tensors[key] = cpu_t.contiguous()
    save_file(model_tensors, str(out / "model.safetensors"), metadata={"format": "pt"})

    # 5. Save engram_tables.safetensors strictly in bfloat16.
    engram_bf16 = {
        key: tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        for key, tensor in model.export_engram_bf16().items()
    }
    if engram_bf16:
        save_file(engram_bf16, str(out / "engram_tables.safetensors"), metadata={"format": "pt"})

    # 6. Copy Apache 2.0 LICENSE from repository root.
    license_src = Path(__file__).resolve().parents[3] / "LICENSE"
    if not license_src.is_file():
        raise FileNotFoundError(f"Repository LICENSE file not found: {license_src}")
    shutil.copy2(license_src, out / "LICENSE")

    # 7. Optionally copy tokenizer files and enforce NON_THINKING_CHAT_TEMPLATE.
    if tokenizer_dir is not None:
        tok_src = Path(tokenizer_dir)
        if not tok_src.is_dir():
            raise FileNotFoundError(f"Tokenizer directory not found: {tok_src}")
        for entry in tok_src.iterdir():
            if (
                not entry.is_file()
                or entry.name in RESERVED_RELEASE_FILES
                or _is_ignored_release_file(entry.name)
            ):
                continue
            shutil.copy2(entry, out / entry.name)

        tok_cfg_path = out / "tokenizer_config.json"
        if tok_cfg_path.is_file():
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        else:
            tok_cfg = {}
        tok_cfg["chat_template"] = NON_THINKING_CHAT_TEMPLATE
        tok_cfg_path.write_text(
            json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    # 8. Write README.md Model Card.
    readme_text = render_model_card(
        stage=stage,
        repo_id=repo_id,
        config=model.config,
        metrics=metrics,
        loop_ablation=loop_ablation,
    )
    (out / "README.md").write_text(readme_text, encoding="utf-8")

    return out


__all__ = [
    "STANDALONE_MODEL_FILES",
    "package_hf_repo",
    "render_model_card",
]
