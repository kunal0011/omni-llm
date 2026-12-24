"""Paired sparse upcycling from a dense GQA+QK-Norm causal LM to OmniForCausalLM."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from omni_llm.model.configuration_omni import OmniConfig
from omni_llm.model.modeling_omni import OmniForCausalLM

# 28-layer dense teacher -> 24 physical Omni layers (6 prelude + 12 core + 6 coda).
LAYER_MAP_28_TO_24: list[int] = [
    0, 1, 2, 3, 4, 5,
    6, 7, 9, 10, 12, 13, 14, 16, 17, 19, 20, 21,
    22, 23, 24, 25, 26, 27,
]


def _get_required_tensor(state_dict: dict[str, Tensor], key: str) -> Tensor:
    if key not in state_dict:
        raise KeyError(f"Missing required dense teacher key: {key!r}")
    return state_dict[key]


def _copy_checked(dst: Tensor, src: Tensor, key: str) -> None:
    if dst.shape != src.shape:
        raise ValueError(
            f"Shape mismatch for {key!r}: teacher has {tuple(src.shape)}, "
            f"target expects {tuple(dst.shape)}"
        )
    dst.copy_(src.detach().to(device=dst.device, dtype=dst.dtype))


def _copy_with_noise(
    dst: Tensor,
    src: Tensor,
    key: str,
    generator: torch.Generator,
    noise_std: float,
) -> None:
    if dst.shape != src.shape:
        raise ValueError(
            f"Shape mismatch for {key!r}: teacher has {tuple(src.shape)}, "
            f"target expects {tuple(dst.shape)}"
        )
    src_cpu_f32 = src.detach().to(device="cpu", dtype=torch.float32)
    if noise_std == 0.0:
        dst.copy_(src.detach().to(device=dst.device, dtype=dst.dtype))
        return

    tensor_std = float(src_cpu_f32.std().item()) if src_cpu_f32.numel() > 1 else 0.0
    if tensor_std > 0.0:
        noise = torch.randn(src_cpu_f32.shape, generator=generator, dtype=torch.float32)
        src_cpu_f32 = src_cpu_f32 + noise * (float(noise_std) * tensor_std)
    dst.copy_(src_cpu_f32.to(device=dst.device, dtype=dst.dtype))


def _resolve_layer_map(
    teacher_state_dict: dict[str, Tensor],
    target_config: OmniConfig,
    layer_map: list[int] | None,
) -> list[int]:
    n_target = target_config.num_physical_layers
    if layer_map is not None:
        resolved = [int(i) for i in layer_map]
    elif n_target == len(LAYER_MAP_28_TO_24) and "model.layers.27.input_layernorm.weight" in teacher_state_dict:
        resolved = list(LAYER_MAP_28_TO_24)
    else:
        resolved = list(range(n_target))

    if len(resolved) != n_target:
        raise ValueError(
            f"layer_map length ({len(resolved)}) must equal target num_physical_layers ({n_target})"
        )
    return resolved


def upcycle_from_teacher(
    teacher_state_dict: dict[str, Tensor],
    target_config: OmniConfig,
    layer_map: list[int] | None = None,
    noise_std: float = 0.01,
    seed: int = 42,
) -> OmniForCausalLM:
    """Upcycle a dense HF-keyed GQA+QK-Norm causal LM state dict into ``OmniForCausalLM``.

    Each dense SwiGLU MLP with intermediate width ``2 * d_exp`` is split into:
      - Group A (experts ``0 .. E/2 - 1``): rows/cols ``[0 : d_exp]``
      - Group B (experts ``E/2 .. E - 1``): rows/cols ``[d_exp : 2 * d_exp]``

    ``down_proj`` is intentionally left unscaled (``1.0``) so that with
    ``noise_std=0.0``, ``gate_scale=0.0``, ``beta=0.0``, and ``loop_gate[1:]=0.0``,
    the upcycled model matches the dense teacher exactly at step 0.
    """
    noise_std_f = float(noise_std)
    if noise_std_f < 0.0 or not math.isfinite(noise_std_f):
        raise ValueError(f"noise_std must be a finite non-negative float, got {noise_std}")
    if target_config.num_experts % 2 != 0:
        raise ValueError(
            f"Paired sparse upcycling requires an even num_experts, got {target_config.num_experts}"
        )

    resolved_map = _resolve_layer_map(teacher_state_dict, target_config, layer_map)
    model = OmniForCausalLM(target_config)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))

    d_model = target_config.hidden_size
    d_exp = target_config.expert_intermediate_size
    half_experts = target_config.num_experts // 2

    with torch.no_grad():
        embed_src = _get_required_tensor(teacher_state_dict, "model.embed_tokens.weight")
        _copy_checked(model.embed_tokens.weight, embed_src, "model.embed_tokens.weight")
        if target_config.tie_word_embeddings:
            model.tie_weights()
        elif "lm_head.weight" in teacher_state_dict:
            _copy_checked(model.lm_head.weight, teacher_state_dict["lm_head.weight"], "lm_head.weight")
        else:
            _copy_checked(model.lm_head.weight, embed_src, "model.embed_tokens.weight")

        norm_src = _get_required_tensor(teacher_state_dict, "model.norm.weight")
        _copy_checked(model.norm.weight, norm_src, "model.norm.weight")

        for dst_idx, src_idx in enumerate(resolved_map):
            prefix = f"model.layers.{src_idx}"
            dst_layer = model.layers[dst_idx]

            _copy_checked(
                dst_layer.input_layernorm.weight,
                _get_required_tensor(teacher_state_dict, f"{prefix}.input_layernorm.weight"),
                f"{prefix}.input_layernorm.weight",
            )
            _copy_checked(
                dst_layer.post_attention_layernorm.weight,
                _get_required_tensor(teacher_state_dict, f"{prefix}.post_attention_layernorm.weight"),
                f"{prefix}.post_attention_layernorm.weight",
            )

            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                key = f"{prefix}.self_attn.{proj}.weight"
                _copy_checked(
                    getattr(dst_layer.self_attn, proj).weight,
                    _get_required_tensor(teacher_state_dict, key),
                    key,
                )

            for qk_norm in ("q_norm", "k_norm"):
                key = f"{prefix}.self_attn.{qk_norm}.weight"
                _copy_checked(
                    getattr(dst_layer.self_attn, qk_norm).weight,
                    _get_required_tensor(teacher_state_dict, key),
                    key,
                )

            gate_key = f"{prefix}.mlp.gate_proj.weight"
            up_key = f"{prefix}.mlp.up_proj.weight"
            down_key = f"{prefix}.mlp.down_proj.weight"
            gate_src = _get_required_tensor(teacher_state_dict, gate_key)
            up_src = _get_required_tensor(teacher_state_dict, up_key)
            down_src = _get_required_tensor(teacher_state_dict, down_key)

            expected_gate_shape = (2 * d_exp, d_model)
            expected_down_shape = (d_model, 2 * d_exp)
            if gate_src.shape != expected_gate_shape:
                raise ValueError(
                    f"Shape mismatch for {gate_key!r}: teacher has {tuple(gate_src.shape)}, "
                    f"expected {expected_gate_shape} (2 * expert_intermediate_size, hidden_size)"
                )
            if up_src.shape != expected_gate_shape:
                raise ValueError(
                    f"Shape mismatch for {up_key!r}: teacher has {tuple(up_src.shape)}, "
                    f"expected {expected_gate_shape} (2 * expert_intermediate_size, hidden_size)"
                )
            if down_src.shape != expected_down_shape:
                raise ValueError(
                    f"Shape mismatch for {down_key!r}: teacher has {tuple(down_src.shape)}, "
                    f"expected {expected_down_shape} (hidden_size, 2 * expert_intermediate_size)"
                )

            # Group A: [0 : d_exp]
            gate_a = gate_src[:d_exp, :]
            up_a = up_src[:d_exp, :]
            down_a = down_src[:, :d_exp]
            for expert_idx in range(half_experts):
                expert = dst_layer.mlp.experts[expert_idx]
                _copy_with_noise(expert.gate_proj.weight, gate_a, gate_key, generator, noise_std_f)
                _copy_with_noise(expert.up_proj.weight, up_a, up_key, generator, noise_std_f)
                _copy_with_noise(expert.down_proj.weight, down_a, down_key, generator, noise_std_f)

            # Group B: [d_exp : 2 * d_exp] (down_proj kept unscaled at 1.0)
            gate_b = gate_src[d_exp : 2 * d_exp, :]
            up_b = up_src[d_exp : 2 * d_exp, :]
            down_b = down_src[:, d_exp : 2 * d_exp]
            for expert_idx in range(half_experts, target_config.num_experts):
                expert = dst_layer.mlp.experts[expert_idx]
                _copy_with_noise(expert.gate_proj.weight, gate_b, gate_key, generator, noise_std_f)
                _copy_with_noise(expert.up_proj.weight, up_b, up_key, generator, noise_std_f)
                _copy_with_noise(expert.down_proj.weight, down_b, down_key, generator, noise_std_f)

            dst_layer.mlp.gate_scale.zero_()
            dst_layer.mlp.expert_bias.zero_()
            if dst_layer.engram is not None:
                dst_layer.engram.beta.zero_()

        model.loop_embed.zero_()
        model.loop_gate.zero_()

    return model


def upcycle_from_hf(
    seed_model_id: str,
    target_config: OmniConfig,
    output_dir: str | Path,
    noise_std: float = 0.01,
    seed: int = 42,
) -> Path:
    """Load a dense teacher lazily from Hugging Face, upcycle, and save backbone + Engram + tokenizer."""
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from omni_llm.data.templates import NON_THINKING_CHAT_TEMPLATE
    from omni_llm.model.engram import install_canonical_vocab_map
    from omni_llm.training.checkpoint import _collect_tied_skip_keys

    teacher = AutoModelForCausalLM.from_pretrained(
        seed_model_id,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    teacher_state_dict = teacher.state_dict()
    model = upcycle_from_teacher(
        teacher_state_dict=teacher_state_dict,
        target_config=target_config,
        noise_std=noise_std,
        seed=seed,
    )
    del teacher_state_dict
    del teacher

    tokenizer = AutoTokenizer.from_pretrained(seed_model_id, trust_remote_code=True)
    install_canonical_vocab_map(model, tokenizer)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Save config.json.
    model.config.to_json_file(str(out_path / "config.json"))

    # Save single-file bfloat16 model.safetensors with tied weights deduplicated.
    raw_state = model.state_dict()
    skip_tied = _collect_tied_skip_keys(model, raw_state)
    model_tensors: dict[str, Tensor] = {}
    for key, tensor in raw_state.items():
        if key in skip_tied:
            continue
        cpu_t = tensor.detach().to(device="cpu")
        if cpu_t.is_floating_point():
            cpu_t = cpu_t.to(dtype=torch.bfloat16)
        model_tensors[key] = cpu_t.contiguous()
    save_file(model_tensors, str(out_path / "model.safetensors"), metadata={"format": "pt"})

    # Save bfloat16 Engram tables.
    engram_tables = model.export_engram_bf16()
    if engram_tables:
        save_file(engram_tables, str(out_path / "engram_tables.safetensors"), metadata={"format": "pt"})

    # Persist seed tokenizer with enforced non-thinking ChatML/Hermes chat template.
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = NON_THINKING_CHAT_TEMPLATE
    tokenizer.save_pretrained(str(out_path))

    return out_path


def check_step0_parity(
    model: OmniForCausalLM,
    eval_batches: Sequence[Tensor],
    teacher_ppl: float,
    max_ppl_ratio: float = 2.5,
) -> dict[str, float | bool]:
    """Verify finite logits and bounded perplexity ratio against the dense teacher at step 0."""
    if not eval_batches:
        raise ValueError("eval_batches must be non-empty")
    teacher_ppl_f = float(teacher_ppl)
    max_ratio_f = float(max_ppl_ratio)
    if teacher_ppl_f <= 0.0 or not math.isfinite(teacher_ppl_f):
        raise ValueError(f"teacher_ppl must be a positive finite float, got {teacher_ppl}")
    if max_ratio_f <= 0.0 or not math.isfinite(max_ratio_f):
        raise ValueError(f"max_ppl_ratio must be a positive finite float, got {max_ppl_ratio}")

    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    total_nll = 0.0
    total_tokens = 0
    finite_logits = True

    try:
        with torch.no_grad():
            for batch in eval_batches:
                if batch.ndim != 2 or batch.shape[1] < 2:
                    raise ValueError(
                        f"Expected 2D input_ids batch with seq_len >= 2, got shape {tuple(batch.shape)}"
                    )
                input_ids = batch.to(device=device)
                out = model(input_ids=input_ids)
                logits = out.logits if hasattr(out, "logits") else out[0]

                if not bool(torch.isfinite(logits).all().item()):
                    finite_logits = False

                shift_logits = logits[:, :-1, :].float().contiguous()
                shift_labels = input_ids[:, 1:].contiguous()
                nll_sum = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    reduction="sum",
                )
                total_nll += float(nll_sum.item())
                total_tokens += int(shift_labels.numel())
    finally:
        if was_training:
            model.train()

    mean_nll = total_nll / total_tokens if total_tokens > 0 else float("inf")
    if not math.isfinite(mean_nll):
        finite_logits = False
        student_ppl = float("inf")
        ppl_ratio = float("inf")
    elif mean_nll > 700.0:
        student_ppl = float("inf")
        ppl_ratio = float("inf")
    else:
        student_ppl = math.exp(mean_nll)
        ppl_ratio = student_ppl / teacher_ppl_f

    passed = bool(finite_logits and math.isfinite(ppl_ratio) and ppl_ratio <= max_ratio_f)
    return {
        "passed": passed,
        "finite_logits": bool(finite_logits),
        "student_ppl": float(student_ppl),
        "teacher_ppl": teacher_ppl_f,
        "ppl_ratio": float(ppl_ratio),
        "max_ppl_ratio": max_ratio_f,
        "mean_nll": float(mean_nll),
    }
