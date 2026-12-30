"""Native Apple Silicon MLX QLoRA trainer & PyTorch checkpoint merger for Omni-7B."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np
from safetensors.torch import load_file as pt_load_file, save_file as pt_save_file

from omni_llm.export.mlx_runtime import MlxLinearOrQuantized, MlxOmniForCausalLM
from omni_llm.training.verifiers import verify_math_reward, verify_tool_reward

DEFAULT_LORA_TARGETS: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "w_k", "w_v")


class MlxLoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen dense or affine-quantized MLX linear layer."""

    def __init__(
        self,
        base: MlxLinearOrQuantized,
        rank: int = 16,
        alpha: float = 32.0,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)

        out_dim = int(base.weight.shape[0])
        if base.is_quantized:
            in_dim = int(base.weight.shape[1]) * (32 // int(base.bits))
        else:
            in_dim = int(base.weight.shape[1])

        bound = 1.0 / math.sqrt(in_dim)
        self.lora_a = mx.random.uniform(low=-bound, high=bound, shape=(in_dim, self.rank)).astype(mx.float32)
        self.lora_b = mx.zeros((self.rank, out_dim), dtype=mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        base_out = self.base(x)
        x_f = x.astype(mx.float32)
        delta = mx.matmul(mx.matmul(x_f, self.lora_a), self.lora_b) * self.scale
        return base_out + delta.astype(base_out.dtype)


def apply_lora(
    model: MlxOmniForCausalLM,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    target_modules: Sequence[str] = DEFAULT_LORA_TARGETS,
    train_loop_and_router: bool = True,
) -> dict[str, Any]:
    """Attach LoRA adapters to targeted linear layers and freeze all base weights."""
    targets = set(target_modules)
    adapted_paths: list[str] = []

    for idx, layer in enumerate(model.layers):
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            if attr in targets:
                mod = getattr(layer.self_attn, attr)
                if isinstance(mod, MlxLinearOrQuantized):
                    setattr(layer.self_attn, attr, MlxLoRALinear(mod, rank=rank, alpha=alpha))
                    adapted_paths.append(f"layers.{idx}.self_attn.{attr}")
        if layer.engram is not None:
            for attr in ("w_k", "w_v"):
                if attr in targets:
                    mod = getattr(layer.engram, attr)
                    if isinstance(mod, MlxLinearOrQuantized):
                        setattr(layer.engram, attr, MlxLoRALinear(mod, rank=rank, alpha=alpha))
                        adapted_paths.append(f"layers.{idx}.engram.{attr}")
        if "router" in targets and isinstance(layer.mlp.router, MlxLinearOrQuantized):
            layer.mlp.router = MlxLoRALinear(layer.mlp.router, rank=rank, alpha=alpha)
            adapted_paths.append(f"layers.{idx}.mlp.router")
        adapted_expert = False
        for e_idx, expert in enumerate(layer.mlp.experts):
            for attr in ("gate_proj", "up_proj", "down_proj"):
                if attr in targets:
                    mod = getattr(expert, attr)
                    if isinstance(mod, MlxLinearOrQuantized):
                        setattr(expert, attr, MlxLoRALinear(mod, rank=rank, alpha=alpha))
                        adapted_paths.append(f"layers.{idx}.mlp.experts.{e_idx}.{attr}")
                        adapted_expert = True
        if adapted_expert:
            layer.mlp.invalidate_expert_cache()

    # Freeze everything first, then unfreeze strictly LoRA matrices (+ optional tiny scalars).
    model.freeze()
    for layer in model.layers:
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
            m = getattr(layer.self_attn, attr)
            if isinstance(m, MlxLoRALinear):
                m.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
        if layer.engram is not None:
            for attr in ("w_k", "w_v"):
                m = getattr(layer.engram, attr)
                if isinstance(m, MlxLoRALinear):
                    m.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
            if train_loop_and_router:
                layer.engram.unfreeze(keys=["beta"], recurse=False)
        if isinstance(layer.mlp.router, MlxLoRALinear):
            layer.mlp.router.unfreeze(keys=["lora_a", "lora_b"], recurse=False)
        elif train_loop_and_router and not layer.mlp.router.is_quantized:
            layer.mlp.router.unfreeze(keys=["weight"], recurse=False)
        if train_loop_and_router:
            layer.mlp.unfreeze(keys=["gate_scale"], recurse=False)
        for expert in layer.mlp.experts:
            for attr in ("gate_proj", "up_proj", "down_proj"):
                m = getattr(expert, attr)
                if isinstance(m, MlxLoRALinear):
                    m.unfreeze(keys=["lora_a", "lora_b"], recurse=False)

    if train_loop_and_router:
        model.unfreeze(keys=["loop_embed", "loop_gate"], recurse=False)

    trainable_count = sum(int(v.size) for _, v in tree_flatten(model.trainable_parameters()))
    return {
        "rank": int(rank),
        "alpha": float(alpha),
        "target_modules": sorted(targets),
        "train_loop_and_router": bool(train_loop_and_router),
        "adapted_layers": adapted_paths,
        "trainable_params": trainable_count,
    }


def save_lora_adapters(
    model: MlxOmniForCausalLM,
    output_dir: Path | str,
    step: int,
    metadata: dict[str, Any],
) -> Path:
    """Atomically save trainable LoRA/scalar weights and config metadata."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    flat_trainable = {k: v for k, v in tree_flatten(model.trainable_parameters())}
    mx.save_safetensors(str(out_dir / "adapters.safetensors"), flat_trainable)
    cfg_payload = {
        "format": "omni-mlx-lora-v1",
        "step": int(step),
        **metadata,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(cfg_payload, indent=2) + "\n", encoding="utf-8")
    (out_dir / "mlx_trainer_state.json").write_text(
        json.dumps({"step": int(step), "stage": metadata.get("stage")}, indent=2) + "\n",
        encoding="utf-8",
    )
    return out_dir


def load_lora_adapters(model: MlxOmniForCausalLM, adapter_dir: Path | str) -> dict[str, Any]:
    """Load saved LoRA adapters & trainable scalar parameters into an already-adapted model."""
    adir = Path(adapter_dir)
    weights = mx.load(str(adir / "adapters.safetensors"))
    model.load_weights(list(weights.items()), strict=False)
    mx.eval(model.trainable_parameters())
    cfg_path = adir / "adapter_config.json"
    return json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}


def merge_lora_to_pytorch_checkpoint(
    base_ckpt_dir: Path | str,
    adapter_dir: Path | str,
    output_ckpt_dir: Path | str,
) -> Path:
    """Merge MLX LoRA adapters back into a full bf16 PyTorch safetensors checkpoint."""
    import torch

    base_dir = Path(base_ckpt_dir)
    adir = Path(adapter_dir)
    out_dir = Path(output_ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter_cfg = json.loads((adir / "adapter_config.json").read_text(encoding="utf-8"))
    rank = int(adapter_cfg["rank"])
    alpha = float(adapter_cfg["alpha"])
    scale = alpha / float(rank)

    adapter_raw = pt_load_file(str(adir / "adapters.safetensors"), device="cpu")
    base_weights = pt_load_file(str(base_dir / "model.safetensors"), device="cpu")
    merged: dict[str, torch.Tensor] = dict(base_weights)

    lora_pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, tensor in adapter_raw.items():
        if key.endswith(".lora_a"):
            stem = key[: -len(".lora_a")]
            lora_pairs.setdefault(stem, {})["a"] = tensor.float()
        elif key.endswith(".lora_b"):
            stem = key[: -len(".lora_b")]
            lora_pairs.setdefault(stem, {})["b"] = tensor.float()
        else:
            # Unquantized trainable scalar/router tensors: copy directly into matching PyTorch key.
            if key in merged:
                merged[key] = tensor.to(dtype=merged[key].dtype).contiguous()

    for stem, pair in lora_pairs.items():
        w_key = f"{stem}.weight"
        if w_key not in merged:
            raise KeyError(f"Adapter target {w_key!r} missing from base checkpoint {base_dir}")
        a = pair["a"]  # [in_dim, r]
        b = pair["b"]  # [r, out_dim]
        delta = (a @ b).T * scale  # [out_dim, in_dim]
        orig_dtype = merged[w_key].dtype
        merged[w_key] = (merged[w_key].float() + delta).to(dtype=orig_dtype).contiguous()

    pt_save_file(merged, str(out_dir / "model.safetensors"), metadata={"format": "pt"})
    for fname in (
        "config.json",
        "engram_tables.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
    ):
        src = base_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)
    return out_dir


def chunked_ce_loss_mlx(
    model: MlxOmniForCausalLM,
    hidden_states: mx.array,
    labels: mx.array,
    *,
    chunk_size: int = 512,
) -> mx.array:
    """Compute shifted cross-entropy in token chunks without materializing full [B, T, V] logits."""
    shift_h = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
    shift_l = labels[:, 1:].reshape(-1)
    n_tok = int(shift_h.shape[0])
    valid_mask = (shift_l != -100).astype(mx.float32)
    valid_count = mx.sum(valid_mask)

    total_ce = mx.array(0.0, dtype=mx.float32)
    safe_labels = mx.where(shift_l != -100, shift_l, 0)

    for start in range(0, n_tok, int(chunk_size)):
        end = min(start + int(chunk_size), n_tok)
        h_c = shift_h[start:end]
        l_c = safe_labels[start:end]
        m_c = valid_mask[start:end]
        logits_c = model.project_logits(h_c).astype(mx.float32)
        ce_c = nn.losses.cross_entropy(logits_c, l_c, reduction="none") * m_c
        total_ce = total_ce + mx.sum(ce_c)

    return total_ce / mx.maximum(valid_count, mx.array(1.0, dtype=mx.float32))


def _cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int) -> float:
    if total_steps <= 1:
        return max_lr
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _clip_grad_tree(grads: dict[str, Any], max_norm: float) -> dict[str, Any]:
    flat = [v for _, v in tree_flatten(grads)]
    if not flat:
        return grads
    sq_sum = mx.array(0.0, dtype=mx.float32)
    for g in flat:
        g_f = g.astype(mx.float32)
        sq_sum = sq_sum + mx.sum(g_f * g_f)
    norm = mx.sqrt(sq_sum)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(float(max_norm), dtype=mx.float32) / (norm + 1e-6))
    return tree_map(lambda g: g * scale.astype(g.dtype), grads)


def _add_grad_trees(acc: dict[str, Any] | None, new: dict[str, Any]) -> dict[str, Any]:
    if acc is None:
        return new
    return tree_map(lambda a, b: a + b, acc, new)


def _normalize_batch_np(batch: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    ids = np.asarray(batch["input_ids"], dtype=np.int64)
    if ids.ndim == 1:
        ids = ids[None, :]
    raw_labels = batch.get("labels")
    labels = ids.copy() if raw_labels is None else np.asarray(raw_labels, dtype=np.int64)
    if labels.ndim == 1:
        labels = labels[None, :]
    raw_mask = batch.get("attention_mask")
    mask = None if raw_mask is None else np.asarray(raw_mask, dtype=np.int32)
    if mask is not None and mask.ndim == 1:
        mask = mask[None, :]
    return ids, labels, mask


def run_mlx_lm_train(
    model: MlxOmniForCausalLM,
    train_iter: Iterable[dict[str, Any]],
    output_dir: Path | str,
    max_steps: int,
    *,
    stage: str = "sft",
    num_loops: int = 3,
    lr: float = 1e-4,
    min_lr_ratio: float = 0.1,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.05,
    grad_accum_steps: int = 1,
    max_grad_norm: float = 1.0,
    save_every: int | None = None,
    log_every: int = 1,
    chunk_size: int = 512,
    lora_meta: dict[str, Any] | None = None,
    start_step: int = 0,
) -> dict[str, Any]:
    """Run MLX QLoRA Pretrain or SFT loop with chunked CE and live logging."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    total_steps = int(max_steps)
    grad_accum = max(1, int(grad_accum_steps))
    warmup_steps = int(round(total_steps * float(warmup_ratio)))
    min_lr = float(lr) * float(min_lr_ratio)

    optimizer = optim.AdamW(learning_rate=float(lr), weight_decay=float(weight_decay))
    meta = {**(lora_meta or {}), "stage": stage, "num_loops": int(num_loops)}

    def loss_fn(m: MlxOmniForCausalLM, ids: mx.array, labels: mx.array, mask: mx.array | None, hashes: dict[int, list[mx.array]]) -> tuple[mx.array, mx.array]:
        hidden, z_loss = m.forward_hidden(
            ids,
            attention_mask=mask,
            num_loops=int(num_loops),
            engram_hashes=hashes,
            training=True,
        )
        lm_loss = chunked_ce_loss_mlx(m, hidden, labels, chunk_size=chunk_size)
        return lm_loss + z_loss, lm_loss

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    it = iter(train_iter)
    step = int(start_step)
    loss_history: list[float] = []
    lm_history: list[float] = []
    stopped_reason = "completed"

    while step < total_steps:
        step_start = time.monotonic()
        step_lr = _cosine_lr(step, total_steps, float(lr), min_lr, warmup_steps)
        optimizer.learning_rate = step_lr

        accum_grads: dict[str, Any] | None = None
        step_loss = 0.0
        step_lm = 0.0
        micro_done = 0

        for _ in range(grad_accum):
            try:
                batch = next(it)
            except StopIteration:
                stopped_reason = "data_exhausted"
                break
            ids_np, labels_np, mask_np = _normalize_batch_np(batch)
            hashes = model.precompute_engram_hashes(ids_np)
            ids_mx = mx.array(ids_np, dtype=mx.int32)
            labels_mx = mx.array(labels_np, dtype=mx.int32)
            mask_mx = None if mask_np is None else mx.array(mask_np, dtype=mx.int32)

            (tot, lm), grads = loss_and_grad(model, ids_mx, labels_mx, mask_mx, hashes)
            mx.eval(tot, lm, grads)
            step_loss += float(tot.item())
            step_lm += float(lm.item())
            accum_grads = _add_grad_trees(accum_grads, grads)
            micro_done += 1

        if micro_done == 0:
            break

        inv = 1.0 / float(micro_done)
        scaled_grads = tree_map(lambda g: g * inv, accum_grads)
        clipped = _clip_grad_tree(scaled_grads, max_grad_norm)
        optimizer.update(model, clipped)
        mx.eval(model.trainable_parameters(), optimizer.state)

        mean_loss = step_loss * inv
        mean_lm = step_lm * inv
        loss_history.append(mean_loss)
        lm_history.append(mean_lm)
        step += 1

        if log_every > 0 and (step == start_step + 1 or step % log_every == 0 or step == total_steps):
            print(
                f"[mlx-{stage}] step={step}/{total_steps} loops={int(num_loops)} "
                f"loss={mean_loss:.4f} lm={mean_lm:.4f} lr={step_lr:.2e} "
                f"dt={time.monotonic() - step_start:.1f}s",
                flush=True,
            )

        if save_every is not None and save_every > 0 and step % int(save_every) == 0:
            save_lora_adapters(model, out_path, step=step, metadata=meta)

        if stopped_reason == "data_exhausted":
            break

    save_lora_adapters(model, out_path, step=step, metadata=meta)
    return {
        "stage": stage,
        "step": step,
        "start_step": int(start_step),
        "steps_run": step - int(start_step),
        "loss_history": loss_history,
        "lm_loss_history": lm_history,
        "final_loss": loss_history[-1] if loss_history else None,
        "stopped_reason": stopped_reason,
        "adapter_dir": str(out_path),
    }


def _seq_sum_logp_mlx(
    model: MlxOmniForCausalLM,
    ids_mx: mx.array,
    labels_mx: mx.array | None,
    mask_mx: mx.array | None,
    hashes: dict[int, list[mx.array]],
    *,
    num_loops: int,
    training: bool,
    chunk_size: int = 512,
) -> tuple[mx.array, mx.array]:
    hidden, z_loss = model.forward_hidden(
        ids_mx,
        attention_mask=mask_mx,
        num_loops=num_loops,
        engram_hashes=hashes,
        training=training,
    )
    shift_h = hidden[:, :-1, :]
    shift_t = ids_mx[:, 1:]
    if labels_mx is not None:
        valid = (labels_mx[:, 1:] != -100).astype(mx.float32)
    elif mask_mx is not None:
        valid = (mask_mx[:, 1:] != 0).astype(mx.float32)
    else:
        valid = mx.ones(shift_t.shape, dtype=mx.float32)

    bsz, seq_m1, d = shift_h.shape
    sum_logp = mx.zeros((bsz,), dtype=mx.float32)
    for start in range(0, seq_m1, int(chunk_size)):
        end = min(start + int(chunk_size), seq_m1)
        h_c = shift_h[:, start:end, :]
        t_c = shift_t[:, start:end]
        m_c = valid[:, start:end]
        logits_c = model.project_logits(h_c).astype(mx.float32)
        tok_lp = -nn.losses.cross_entropy(logits_c, t_c, reduction="none") * m_c
        sum_logp = sum_logp + mx.sum(tok_lp, axis=-1)
    return sum_logp, z_loss


def run_mlx_dpo(
    model: MlxOmniForCausalLM,
    pairs_iter: Iterable[dict[str, Any]],
    output_dir: Path | str,
    max_steps: int,
    *,
    beta: float = 0.1,
    num_loops: int = 3,
    lr: float = 2e-5,
    grad_accum_steps: int = 1,
    max_grad_norm: float = 1.0,
    save_every: int | None = None,
    log_every: int = 1,
    lora_meta: dict[str, Any] | None = None,
    start_step: int = 0,
) -> dict[str, Any]:
    """Run MLX QLoRA DPO with precomputed reference logprobs."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    total_steps = int(max_steps)
    grad_accum = max(1, int(grad_accum_steps))
    optimizer = optim.AdamW(learning_rate=float(lr), weight_decay=0.01)
    meta = {**(lora_meta or {}), "stage": "dpo", "beta": float(beta), "num_loops": int(num_loops)}

    # Precompute reference logprobs before updating any LoRA weights.
    cached: list[tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray | None, float, float]] = []
    target_pairs = total_steps * grad_accum
    for pair in pairs_iter:
        if len(cached) >= target_pairs:
            break
        c_ids = np.asarray(pair["chosen_input_ids"], dtype=np.int64)
        r_ids = np.asarray(pair["rejected_input_ids"], dtype=np.int64)
        if c_ids.ndim == 1:
            c_ids = c_ids[None, :]
        if r_ids.ndim == 1:
            r_ids = r_ids[None, :]
        c_lbl = None if pair.get("chosen_labels") is None else np.asarray(pair["chosen_labels"], dtype=np.int64)
        r_lbl = None if pair.get("rejected_labels") is None else np.asarray(pair["rejected_labels"], dtype=np.int64)
        if c_lbl is not None and c_lbl.ndim == 1:
            c_lbl = c_lbl[None, :]
        if r_lbl is not None and r_lbl.ndim == 1:
            r_lbl = r_lbl[None, :]

        c_lp, _ = _seq_sum_logp_mlx(
            model,
            mx.array(c_ids, dtype=mx.int32),
            None if c_lbl is None else mx.array(c_lbl, dtype=mx.int32),
            None,
            model.precompute_engram_hashes(c_ids),
            num_loops=int(num_loops),
            training=False,
        )
        r_lp, _ = _seq_sum_logp_mlx(
            model,
            mx.array(r_ids, dtype=mx.int32),
            None if r_lbl is None else mx.array(r_lbl, dtype=mx.int32),
            None,
            model.precompute_engram_hashes(r_ids),
            num_loops=int(num_loops),
            training=False,
        )
        mx.eval(c_lp, r_lp)
        cached.append((c_ids, c_lbl, r_ids, r_lbl, float(mx.mean(c_lp).item()), float(mx.mean(r_lp).item())))

    def loss_fn(
        m: MlxOmniForCausalLM,
        c_ids: mx.array,
        c_lbl: mx.array | None,
        c_h: dict[int, list[mx.array]],
        r_ids: mx.array,
        r_lbl: mx.array | None,
        r_h: dict[int, list[mx.array]],
        ref_c: float,
        ref_r: float,
    ) -> tuple[mx.array, mx.array]:
        pi_c, z_c = _seq_sum_logp_mlx(m, c_ids, c_lbl, None, c_h, num_loops=int(num_loops), training=True)
        pi_r, z_r = _seq_sum_logp_mlx(m, r_ids, r_lbl, None, r_h, num_loops=int(num_loops), training=True)
        logits = float(beta) * ((pi_c - ref_c) - (pi_r - ref_r))
        dpo_loss = mx.mean(-nn.log_sigmoid(logits))
        margin = mx.mean(logits)
        return dpo_loss + 0.5 * (z_c + z_r), margin

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    step = int(start_step)
    cursor = 0
    loss_history: list[float] = []
    margin_history: list[float] = []
    stopped_reason = "completed"

    while step < total_steps and cursor < len(cached):
        step_start = time.monotonic()
        accum_grads: dict[str, Any] | None = None
        step_loss = 0.0
        step_margin = 0.0
        done = 0
        for _ in range(grad_accum):
            if cursor >= len(cached):
                break
            c_ids, c_lbl, r_ids, r_lbl, ref_c, ref_r = cached[cursor]
            cursor += 1
            (tot, margin), grads = loss_and_grad(
                model,
                mx.array(c_ids, dtype=mx.int32),
                None if c_lbl is None else mx.array(c_lbl, dtype=mx.int32),
                model.precompute_engram_hashes(c_ids),
                mx.array(r_ids, dtype=mx.int32),
                None if r_lbl is None else mx.array(r_lbl, dtype=mx.int32),
                model.precompute_engram_hashes(r_ids),
                ref_c,
                ref_r,
            )
            mx.eval(tot, margin, grads)
            step_loss += float(tot.item())
            step_margin += float(margin.item())
            accum_grads = _add_grad_trees(accum_grads, grads)
            done += 1

        inv = 1.0 / float(done)
        clipped = _clip_grad_tree(tree_map(lambda g: g * inv, accum_grads), max_grad_norm)
        optimizer.update(model, clipped)
        mx.eval(model.trainable_parameters(), optimizer.state)

        mean_loss = step_loss * inv
        mean_margin = step_margin * inv
        loss_history.append(mean_loss)
        margin_history.append(mean_margin)
        step += 1

        if log_every > 0 and (step == start_step + 1 or step % log_every == 0 or step == total_steps):
            print(
                f"[mlx-dpo] step={step}/{total_steps} loss={mean_loss:.4f} "
                f"margin={mean_margin:.4f} dt={time.monotonic() - step_start:.1f}s",
                flush=True,
            )
        if save_every is not None and save_every > 0 and step % int(save_every) == 0:
            save_lora_adapters(model, out_path, step=step, metadata=meta)

    if step < total_steps:
        stopped_reason = "data_exhausted"
    save_lora_adapters(model, out_path, step=step, metadata=meta)
    return {
        "stage": "dpo",
        "step": step,
        "loss_history": loss_history,
        "reward_margin_history": margin_history,
        "final_loss": loss_history[-1] if loss_history else None,
        "stopped_reason": stopped_reason,
        "adapter_dir": str(out_path),
    }


def _score_grpo_completion(text: str, prompt: dict[str, Any]) -> float:
    if callable(prompt.get("reward_fn")):
        return float(prompt["reward_fn"](text, prompt))
    task = str(prompt.get("task", "")).lower()
    if task == "math" or (not task and "gold_answer" in prompt):
        return verify_math_reward(text, str(prompt.get("gold_answer", "")))
    if task == "tool" or (not task and ("tools" in prompt or "expected_calls" in prompt or "should_abstain" in prompt)):
        return float(
            verify_tool_reward(
                completion=text,
                tools=prompt.get("tools") or [],
                expected_calls=prompt.get("expected_calls") or [],
                should_abstain=bool(prompt.get("should_abstain", False)),
            )["reward"]
        )
    raise ValueError("GRPO prompt requires task='math'/'tool' or custom reward_fn")


def run_mlx_grpo(
    model: MlxOmniForCausalLM,
    prompts_iter: Iterable[dict[str, Any]],
    output_dir: Path | str,
    max_steps: int,
    *,
    group_size: int = 4,
    num_loops: int = 2,
    max_new_tokens: int = 64,
    lr: float = 5e-6,
    kl_coef: float = 0.02,
    clip_eps: float = 0.2,
    temperature: float = 0.8,
    top_p: float = 0.95,
    max_grad_norm: float = 1.0,
    tokenizer: Any = None,
    save_every: int | None = None,
    log_every: int = 1,
    lora_meta: dict[str, Any] | None = None,
    start_step: int = 0,
) -> dict[str, Any]:
    """Run MLX QLoRA verifiable GRPO with deterministic math & tool/MCP rewards."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    total_steps = int(max_steps)
    optimizer = optim.AdamW(learning_rate=float(lr), weight_decay=0.01)
    meta = {**(lora_meta or {}), "stage": "grpo", "num_loops": int(num_loops), "group_size": int(group_size)}

    def _resp_token_logps(m: MlxOmniForCausalLM, seqs: mx.array, prompt_len: int, hashes: dict[int, list[mx.array]], training: bool) -> tuple[mx.array, mx.array]:
        hidden, z_loss = m.forward_hidden(seqs, num_loops=int(num_loops), engram_hashes=hashes, training=training)
        start = max(0, prompt_len - 1)
        resp_h = hidden[:, start:-1, :]
        resp_t = seqs[:, prompt_len:]
        logits = m.project_logits(resp_h).astype(mx.float32)
        return -nn.losses.cross_entropy(logits, resp_t, reduction="none"), z_loss

    def loss_fn(
        m: MlxOmniForCausalLM,
        seqs: mx.array,
        prompt_len: int,
        hashes: dict[int, list[mx.array]],
        old_lp: mx.array,
        adv: mx.array,
        resp_mask: mx.array,
    ) -> tuple[mx.array, mx.array]:
        new_lp, z_loss = _resp_token_logps(m, seqs, prompt_len, hashes, training=True)
        log_ratio = mx.clip(new_lp - old_lp, -20.0, 20.0)
        ratio = mx.exp(log_ratio)
        surr1 = ratio * adv
        surr2 = mx.clip(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
        pg_loss = -mx.minimum(surr1, surr2)
        kl_diff = mx.clip(old_lp - new_lp, -20.0, 20.0)
        kl = mx.exp(kl_diff) - kl_diff - 1.0
        denom = mx.maximum(mx.sum(resp_mask), mx.array(1.0, dtype=mx.float32))
        total = mx.sum((pg_loss + float(kl_coef) * kl) * resp_mask) / denom + z_loss
        return total, mx.sum(kl * resp_mask) / denom

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    it = iter(prompts_iter)
    step = int(start_step)
    loss_history: list[float] = []
    reward_history: list[float] = []
    stopped_reason = "completed"

    while step < total_steps:
        step_start = time.monotonic()
        try:
            prompt = next(it)
        except StopIteration:
            stopped_reason = "data_exhausted"
            break

        p_ids = np.asarray(prompt["input_ids"], dtype=np.int64)
        if p_ids.ndim == 2:
            p_ids = p_ids[0]
        prompt_len = int(p_ids.shape[0])
        batch_prompts = np.tile(p_ids[None, :], (int(group_size), 1))
        tok = prompt.get("tokenizer", tokenizer)
        eos_id = prompt.get("eos_token_id", getattr(tok, "eos_token_id", None))

        seqs_np = model.generate_tokens(
            batch_prompts,
            max_new_tokens=int(max_new_tokens),
            num_loops=int(num_loops),
            temperature=float(temperature),
            top_p=float(top_p),
            eos_token_id=eos_id,
        )
        gen_len = int(seqs_np.shape[1]) - prompt_len
        if gen_len <= 0:
            continue

        rewards_np = np.zeros((int(group_size),), dtype=np.float32)
        resp_mask_np = np.ones((int(group_size), gen_len), dtype=np.float32)
        for g in range(int(group_size)):
            gen_ids = seqs_np[g, prompt_len:].tolist()
            if eos_id is not None and int(eos_id) in gen_ids:
                first_eos = gen_ids.index(int(eos_id))
                if first_eos + 1 < gen_len:
                    resp_mask_np[g, first_eos + 1 :] = 0.0
                gen_ids = gen_ids[:first_eos]
            text = (
                str(prompt["decode_fn"](gen_ids))
                if callable(prompt.get("decode_fn"))
                else (str(tok.decode(gen_ids, skip_special_tokens=True)) if tok is not None else " ".join(map(str, gen_ids)))
            )
            rewards_np[g] = _score_grpo_completion(text, prompt)

        adv_np = ((rewards_np - float(rewards_np.mean())) / (float(rewards_np.std()) + 1e-6))[:, None]
        hashes = model.precompute_engram_hashes(seqs_np)
        seqs_mx = mx.array(seqs_np, dtype=mx.int32)
        old_lp, _ = _resp_token_logps(model, seqs_mx, prompt_len, hashes, training=False)
        mx.eval(old_lp)
        old_lp = mx.stop_gradient(old_lp)

        (tot, mean_kl), grads = loss_and_grad(
            model,
            seqs_mx,
            prompt_len,
            hashes,
            old_lp,
            mx.array(adv_np, dtype=mx.float32),
            mx.array(resp_mask_np, dtype=mx.float32),
        )
        mx.eval(tot, mean_kl, grads)
        clipped = _clip_grad_tree(grads, max_grad_norm)
        optimizer.update(model, clipped)
        mx.eval(model.trainable_parameters(), optimizer.state)

        loss_val = float(tot.item())
        mean_rew = float(rewards_np.mean())
        loss_history.append(loss_val)
        reward_history.append(mean_rew)
        step += 1

        if log_every > 0 and (step == start_step + 1 or step % log_every == 0 or step == total_steps):
            print(
                f"[mlx-grpo] step={step}/{total_steps} loops={int(num_loops)} "
                f"loss={loss_val:.4f} reward={mean_rew:.4f} kl={float(mean_kl.item()):.4f} "
                f"dt={time.monotonic() - step_start:.1f}s",
                flush=True,
            )
        if save_every is not None and save_every > 0 and step % int(save_every) == 0:
            save_lora_adapters(model, out_path, step=step, metadata=meta)

    save_lora_adapters(model, out_path, step=step, metadata=meta)
    return {
        "stage": "grpo",
        "step": step,
        "loss_history": loss_history,
        "reward_history": reward_history,
        "final_loss": loss_history[-1] if loss_history else None,
        "stopped_reason": stopped_reason,
        "adapter_dir": str(out_path),
    }


__all__ = [
    "DEFAULT_LORA_TARGETS",
    "MlxLoRALinear",
    "apply_lora",
    "chunked_ce_loss_mlx",
    "load_lora_adapters",
    "merge_lora_to_pytorch_checkpoint",
    "run_mlx_dpo",
    "run_mlx_grpo",
    "run_mlx_lm_train",
    "save_lora_adapters",
]
