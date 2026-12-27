"""Host-offloaded Engram N-gram memory, sparse autograd, CPU row-wise Adagrad, and gated fusion."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from omni_llm.model.attention import RMSNorm

if TYPE_CHECKING:
    from omni_llm.model.configuration_omni import OmniConfig

_INT63_MASK = 0x7FFFFFFFFFFFFFFF
_WHITESPACE_RE = re.compile(r"\s+")
_STEP_MIX_PRIME = 2862933555777941757  # positive odd 63-bit multiplier for lag mixing
_BOS_MIX_PRIME = 7046029254386353131

_DTYPE_ALIASES: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
}


def _resolve_master_dtype(dtype_name: str) -> torch.dtype:
    key = str(dtype_name).lower()
    if key not in _DTYPE_ALIASES:
        raise ValueError(
            f"Unsupported engram_master_dtype {dtype_name!r}; expected one of {sorted(_DTYPE_ALIASES)}"
        )
    return _DTYPE_ALIASES[key]


def _normalize_token_string(token: str) -> str:
    text = unicodedata.normalize("NFKC", token)
    text = text.replace("\u0120", " ").replace("\u2581", " ")
    text = _WHITESPACE_RE.sub(" ", text).strip().lower()
    return text


def build_canonical_vocab_map(vocab: dict[str, int], pad_id: int = 0) -> torch.Tensor:
    """Build an ``int32[vocab_size]`` map collapsing NFKC, case, and whitespace variants."""
    if not vocab:
        return torch.empty(0, dtype=torch.int32)

    max_id = max(int(tid) for tid in vocab.values())
    if max_id < 0:
        raise ValueError(f"Token IDs must be non-negative, got max_id={max_id}")

    canonical_map = torch.full((max_id + 1,), int(pad_id), dtype=torch.int32)
    norm_to_canonical: dict[str, int] = {}

    for token, raw_id in sorted(vocab.items(), key=lambda kv: int(kv[1])):
        tid = int(raw_id)
        if tid < 0:
            raise ValueError(f"Token ID for {token!r} must be non-negative, got {tid}")
        norm = _normalize_token_string(token)
        canonical_id = norm_to_canonical.setdefault(norm, tid)
        canonical_map[tid] = canonical_id

    return canonical_map


def install_canonical_vocab_map(model: Any, tokenizer: Any) -> bool:
    """Compute and install the canonical vocab map on all Engram modules of ``model``."""
    engram_mods = model.engram_modules() if hasattr(model, "engram_modules") else []
    if not engram_mods or tokenizer is None or not hasattr(tokenizer, "get_vocab"):
        return False
    vocab = tokenizer.get_vocab()
    if not isinstance(vocab, dict) or not vocab:
        return False
    pad_id = getattr(tokenizer, "pad_token_id", None)
    pad_int = int(pad_id) if isinstance(pad_id, int) and pad_id >= 0 else 0
    canon_map = build_canonical_vocab_map(vocab, pad_id=pad_int)
    vocab_size = int(getattr(model.config, "vocab_size", canon_map.shape[0]))
    if canon_map.shape[0] < vocab_size:
        full_map = torch.arange(vocab_size, dtype=torch.int32)
        full_map[: canon_map.shape[0]] = canon_map
        canon_map = full_map
    elif canon_map.shape[0] > vocab_size:
        canon_map = canon_map[:vocab_size]
    for mod in engram_mods:
        mod.set_canonical_vocab_map(canon_map)
    return True


def compute_ngram_hashes(
    canonical_ids: Tensor,
    orders: Sequence[int],
    table_sizes: Sequence[int],
    multipliers: Sequence[int],
    bos_canonical_id: int = 0,
) -> list[Tensor]:
    """Compute causal multi-head multiplicative XOR rolling N-gram hashes.

    Returns one ``int64[B, T]`` index tensor per table with all values in ``[0, prime_size)``.
    """
    if canonical_ids.ndim != 2:
        raise ValueError(
            f"Expected 2D canonical_ids [B, T], got shape {tuple(canonical_ids.shape)}"
        )
    if not orders:
        raise ValueError("orders must be non-empty")
    if len(table_sizes) != len(multipliers):
        raise ValueError(
            f"table_sizes length ({len(table_sizes)}) must match multipliers length ({len(multipliers)})"
        )
    if len(table_sizes) == 0 or len(table_sizes) % len(orders) != 0:
        raise ValueError(
            f"table_sizes length ({len(table_sizes)}) must be a positive multiple of len(orders) ({len(orders)})"
        )

    orders_int = [int(n) for n in orders]
    if any(n < 1 for n in orders_int):
        raise ValueError(f"All N-gram orders must be >= 1, got {orders_int}")

    primes = [int(p) for p in table_sizes]
    if any(p <= 0 for p in primes):
        raise ValueError(f"All table_sizes must be positive, got {primes}")

    heads_per_order = len(primes) // len(orders_int)
    bsz, seq_len = canonical_ids.shape
    device = canonical_ids.device
    ids = canonical_ids.to(dtype=torch.int64)
    bos_id = int(bos_canonical_id)

    hashes: list[Tensor] = []
    for order_idx, n in enumerate(orders_int):
        for head_idx in range(heads_per_order):
            t_idx = order_idx * heads_per_order + head_idx
            prime = primes[t_idx]
            mult = int(multipliers[t_idx]) & _INT63_MASK
            if mult == 0:
                mult = 1

            acc = torch.zeros((bsz, seq_len), dtype=torch.int64, device=device)
            for lag in range(n - 1, -1, -1):
                if lag == 0:
                    tok = ids
                else:
                    tok = torch.full((bsz, seq_len), bos_id, dtype=torch.int64, device=device)
                    if lag < seq_len:
                        tok[:, lag:] = ids[:, :-lag]
                lag_mult = ((_STEP_MIX_PRIME * (lag + 1)) ^ _BOS_MIX_PRIME) & _INT63_MASK
                mixed_tok = (tok + 1) * lag_mult
                acc = ((acc * mult) ^ mixed_tok) & _INT63_MASK

            hashes.append(torch.remainder(acc, prime))

    return hashes


class HostOffloadedEmbeddingFn(torch.autograd.Function):
    """Unique-index host-to-device embedding lookup with sparse CPU gradient accumulation."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        dummy_grad_anchor: Tensor,
        indices: Tensor,
        master_table: Tensor,
        grad_queue: list[tuple[Tensor, Tensor]] | None = None,
        out_dtype: torch.dtype | None = None,
        grad_buffer: Tensor | None = None,
    ) -> Tensor:
        if master_table.ndim != 2:
            raise ValueError(
                f"Expected 2D master_table [V, D], got shape {tuple(master_table.shape)}"
            )
        if master_table.device.type != "cpu":
            raise ValueError(
                f"master_table must reside on CPU, got device {master_table.device}"
            )

        target_device = dummy_grad_anchor.device
        target_dtype = dummy_grad_anchor.dtype if out_dtype is None else out_dtype
        orig_shape = indices.shape
        embed_dim = master_table.shape[1]

        flat_idx_cpu = indices.detach().reshape(-1).to(device="cpu", dtype=torch.int64)
        unique_idx_cpu, inverse_cpu = torch.unique(flat_idx_cpu, return_inverse=True)

        unique_rows_cpu = master_table.index_select(0, unique_idx_cpu).to(dtype=target_dtype)

        if target_device.type == "cuda":
            unique_rows_dev = unique_rows_cpu.pin_memory().to(target_device, non_blocking=True)
            inverse_dev = inverse_cpu.pin_memory().to(target_device, non_blocking=True)
        else:
            unique_rows_dev = unique_rows_cpu.to(device=target_device)
            inverse_dev = inverse_cpu.to(device=target_device)

        out = unique_rows_dev.index_select(0, inverse_dev).reshape(*orig_shape, embed_dim)

        ctx.save_for_backward(inverse_dev)
        ctx.unique_idx_cpu = unique_idx_cpu
        ctx.grad_queue = grad_queue
        ctx.grad_buffer = grad_buffer
        ctx.embed_dim = embed_dim
        ctx.num_unique = int(unique_idx_cpu.numel())
        ctx.anchor_shape = dummy_grad_anchor.shape
        ctx.anchor_dtype = dummy_grad_anchor.dtype
        ctx.anchor_device = dummy_grad_anchor.device
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor):  # type: ignore[override]
        (inverse_dev,) = ctx.saved_tensors
        grad_flat = grad_output.reshape(-1, ctx.embed_dim).float()

        unique_grad = torch.zeros(
            (ctx.num_unique, ctx.embed_dim),
            device=grad_flat.device,
            dtype=torch.float32,
        )
        unique_grad.index_add_(0, inverse_dev, grad_flat)

        if unique_grad.device.type != "cpu":
            unique_grad_cpu = unique_grad.to("cpu", non_blocking=False)
        else:
            unique_grad_cpu = unique_grad

        if ctx.grad_queue is not None:
            ctx.grad_queue.append((ctx.unique_idx_cpu, unique_grad_cpu))
        if ctx.grad_buffer is not None:
            ctx.grad_buffer.index_add_(0, ctx.unique_idx_cpu, unique_grad_cpu)

        anchor_grad: Tensor | None = None
        if ctx.needs_input_grad[0]:
            anchor_grad = torch.zeros(
                ctx.anchor_shape,
                dtype=ctx.anchor_dtype,
                device=ctx.anchor_device,
            )
        return anchor_grad, None, None, None, None, None


class BatchedHostOffloadedEmbeddingFn(torch.autograd.Function):
    """Single H2D + single D2H transfer for all Engram tables of one injection layer."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        dummy_grad_anchor: Tensor,
        hash_indices_list: list[Tensor],
        master_tables: list[Tensor],
        grad_queues: list[list[tuple[Tensor, Tensor]]] | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> Tensor:
        target_device = dummy_grad_anchor.device
        target_dtype = dummy_grad_anchor.dtype if out_dtype is None else out_dtype
        num_tables = len(master_tables)
        orig_shape = hash_indices_list[0].shape
        embed_dim = master_tables[0].shape[1]

        unique_idxs: list[Tensor] = []
        inverses: list[Tensor] = []
        row_chunks: list[Tensor] = []

        for t in range(num_tables):
            flat_idx_cpu = hash_indices_list[t].detach().reshape(-1).to(device="cpu", dtype=torch.int64)
            u_idx, inv = torch.unique(flat_idx_cpu, return_inverse=True)
            unique_idxs.append(u_idx)
            inverses.append(inv)
            u_rows = master_tables[t].index_select(0, u_idx).to(dtype=target_dtype)
            row_chunks.append(u_rows.index_select(0, inv))

        cat_cpu = torch.cat(row_chunks, dim=-1).contiguous()
        if target_device.type == "cuda":
            out_dev = cat_cpu.pin_memory().to(target_device, non_blocking=True)
        else:
            out_dev = cat_cpu.to(device=target_device)

        ctx.unique_idxs = unique_idxs
        ctx.inverses = inverses
        ctx.grad_queues = grad_queues
        ctx.embed_dim = embed_dim
        ctx.num_tables = num_tables
        ctx.anchor_shape = dummy_grad_anchor.shape
        ctx.anchor_dtype = dummy_grad_anchor.dtype
        ctx.anchor_device = dummy_grad_anchor.device
        return out_dev.reshape(*orig_shape, num_tables * embed_dim)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor):  # type: ignore[override]
        if ctx.grad_queues is not None:
            grad_cpu = grad_output.detach().reshape(-1, ctx.num_tables * ctx.embed_dim).float()
            if grad_cpu.device.type != "cpu":
                grad_cpu = grad_cpu.to("cpu", non_blocking=False)
            head_grads = grad_cpu.split(ctx.embed_dim, dim=-1)
            for t in range(ctx.num_tables):
                u_idx = ctx.unique_idxs[t]
                inv = ctx.inverses[t]
                u_grad = torch.zeros((int(u_idx.numel()), ctx.embed_dim), dtype=torch.float32)
                u_grad.index_add_(0, inv, head_grads[t])
                ctx.grad_queues[t].append((u_idx, u_grad))

        anchor_grad: Tensor | None = None
        if ctx.needs_input_grad[0]:
            anchor_grad = torch.zeros(
                ctx.anchor_shape,
                dtype=ctx.anchor_dtype,
                device=ctx.anchor_device,
            )
        return anchor_grad, None, None, None, None


class RowWiseCPUAdagrad:
    """CPU row-wise Adagrad optimizer for host-offloaded fp32 Engram master tables.

    Maintains one ``fp32`` scalar sum-of-squares accumulator per table row
    (``0.160 GB`` total across 5.12B Engram parameters at ``d_mem=128``).
    Consumes either attached sparse gradient queues (drained on ``step``) or
    dense ``table.grad`` tensors (left intact until ``zero_grad``).
    """

    def __init__(
        self,
        num_tables: int | None = None,
        sparse_queues: list[list[tuple[Tensor, Tensor]]] | None = None,
    ) -> None:
        if (
            num_tables is not None
            and sparse_queues is not None
            and len(sparse_queues) != int(num_tables)
        ):
            raise ValueError(
                f"sparse_queues length ({len(sparse_queues)}) must match num_tables ({num_tables})"
            )
        self._accumulators: list[Tensor] = []
        self._sparse_queues: list[list[tuple[Tensor, Tensor]]] | None = sparse_queues
        self._step: int = 0

    def attach_queues(self, queues: list[list[tuple[Tensor, Tensor]]]) -> None:
        self._sparse_queues = queues

    def zero_grad(self, tables: list[Tensor] | None = None) -> None:
        if self._sparse_queues is not None:
            for queue in self._sparse_queues:
                queue.clear()
        if tables is not None:
            for table in tables:
                table.grad = None

    def _ensure_accumulators(self, tables: list[Tensor]) -> None:
        if len(self._accumulators) == len(tables):
            for idx, (acc, tbl) in enumerate(zip(self._accumulators, tables)):
                if acc.shape != (tbl.shape[0],):
                    raise ValueError(
                        f"Accumulator shape mismatch for table {idx}: "
                        f"expected {(tbl.shape[0],)}, got {tuple(acc.shape)}"
                    )
            return
        if not self._accumulators:
            self._accumulators = [
                torch.zeros(tbl.shape[0], device="cpu", dtype=torch.float32)
                for tbl in tables
            ]
            return
        raise ValueError(
            f"Expected {len(self._accumulators)} tables matching optimizer state, got {len(tables)}"
        )

    @staticmethod
    def _apply_row_update(
        table: Tensor,
        acc: Tensor,
        indices: Tensor,
        grads: Tensor,
        lr: float,
        eps: float,
    ) -> None:
        if indices.numel() == 0:
            return
        row_sq = grads.pow(2).mean(dim=-1)
        acc.index_add_(0, indices, row_sq)
        denom = acc.index_select(0, indices).sqrt().add_(eps).unsqueeze(-1)
        delta = -(lr * (grads / denom))
        if table.dtype == torch.float32:
            table.index_add_(0, indices, delta)
        else:
            updated = table.index_select(0, indices).float() + delta
            table.index_copy_(0, indices, updated.to(table.dtype))

    def step(self, tables: list[Tensor], lr: float, eps: float = 1e-8) -> None:
        if not tables:
            return
        lr_f = float(lr)
        eps_f = float(eps)

        with torch.no_grad():
            self._ensure_accumulators(tables)
            for idx, table in enumerate(tables):
                if table.device.type != "cpu":
                    raise ValueError(
                        f"Table {idx} must reside on CPU for RowWiseCPUAdagrad, got {table.device}"
                    )
                acc = self._accumulators[idx]

                has_queue = (
                    self._sparse_queues is not None
                    and idx < len(self._sparse_queues)
                    and len(self._sparse_queues[idx]) > 0
                )
                if has_queue:
                    assert self._sparse_queues is not None
                    entries = list(self._sparse_queues[idx])
                    self._sparse_queues[idx].clear()

                    all_idx = torch.cat(
                        [e[0].detach().to(device="cpu", dtype=torch.int64) for e in entries],
                        dim=0,
                    )
                    all_grad = torch.cat(
                        [e[1].detach().to(device="cpu", dtype=torch.float32) for e in entries],
                        dim=0,
                    )
                    unique_idx, inv = torch.unique(all_idx, return_inverse=True)
                    grad_unique = torch.zeros(
                        (unique_idx.numel(), table.shape[1]),
                        device="cpu",
                        dtype=torch.float32,
                    )
                    grad_unique.index_add_(0, inv, all_grad)
                    self._apply_row_update(table, acc, unique_idx, grad_unique, lr_f, eps_f)
                elif table.grad is not None:
                    grad_cpu = table.grad.detach().to(device="cpu", dtype=torch.float32)
                    active = grad_cpu.ne(0).any(dim=-1).nonzero(as_tuple=True)[0]
                    if active.numel() > 0:
                        grad_active = grad_cpu.index_select(0, active)
                        self._apply_row_update(table, acc, active, grad_active, lr_f, eps_f)

            self._step += 1

    def state_dict(self) -> dict[str, Any]:
        return {
            "step": int(self._step),
            "accumulators": [acc.detach().to(device="cpu", dtype=torch.float32).clone() for acc in self._accumulators],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if "accumulators" not in state or "step" not in state:
            raise ValueError("Invalid RowWiseCPUAdagrad state_dict: missing 'step' or 'accumulators'")
        self._step = int(state["step"])
        self._accumulators = [
            acc.detach().to(device="cpu", dtype=torch.float32).clone()
            for acc in state["accumulators"]
        ]


class EngramMemoryModule(nn.Module):
    """Host-offloaded Engram N-gram memory with GPU context-aware gated fusion.

    CPU ``master_tables`` are deliberately stored outside ``nn.Module.parameters()``
    and ``buffers()`` so ``model.to("cuda")`` and ``model.to(torch.bfloat16)`` never
    move or downcast host master weights.
    """

    canonical_id: Tensor

    def __init__(self, config: OmniConfig, layer_idx: int, bos_canonical_id: int = 0) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        if self.layer_idx not in config.engram_layers:
            raise ValueError(
                f"layer_idx {self.layer_idx} is not in config.engram_layers={config.engram_layers}"
            )

        self.layer_pos = config.engram_layers.index(self.layer_idx)
        self.hidden_size = int(config.hidden_size)
        self.orders = [int(n) for n in config.engram_ngram_orders]
        self.heads_per_order = int(config.engram_heads_per_order)
        self.tables_per_layer = len(self.orders) * self.heads_per_order
        self.engram_dim = int(config.engram_dim)
        self.engram_in_dim = self.tables_per_layer * self.engram_dim
        self.conv_kernel = int(config.engram_conv_kernel)
        if self.conv_kernel < 1:
            raise ValueError(f"engram_conv_kernel must be >= 1, got {self.conv_kernel}")
        self.master_dtype = _resolve_master_dtype(config.engram_master_dtype)
        self.bos_canonical_id = int(bos_canonical_id)

        start = self.layer_pos * self.tables_per_layer
        end = start + self.tables_per_layer
        self.table_sizes = [int(s) for s in config.engram_table_sizes[start:end]]
        self.hash_multipliers = [int(m) for m in config.engram_hash_multipliers[start:end]]

        # Stored outside nn.Module parameters/buffers so GPU moves & bf16 casts ignore them.
        self.master_tables: list[Tensor] = [
            torch.empty((size, self.engram_dim), device="cpu", dtype=self.master_dtype).normal_(
                mean=0.0, std=0.02
            )
            for size in self.table_sizes
        ]
        self.sparse_grad_queues: list[list[tuple[Tensor, Tensor]]] = [
            [] for _ in range(self.tables_per_layer)
        ]

        canonical_map = self._load_or_default_canonical_map(config)
        self.register_buffer("canonical_id", canonical_map, persistent=True)

        # Device-resident context-aware gated fusion modules.
        self.w_k = nn.Linear(self.engram_in_dim, self.hidden_size, bias=False)
        self.w_v = nn.Linear(self.engram_in_dim, self.hidden_size, bias=False)
        self.h_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        self.conv = nn.Conv1d(
            in_channels=self.hidden_size,
            out_channels=self.hidden_size,
            kernel_size=self.conv_kernel,
            groups=self.hidden_size,
            bias=False,
        )
        self.beta = nn.Parameter(torch.zeros(()))

    @staticmethod
    def _load_or_default_canonical_map(config: OmniConfig) -> Tensor:
        map_path = config.canonical_vocab_map_path
        if map_path is not None:
            path = Path(map_path)
            if path.is_file():
                loaded = torch.load(path, map_location="cpu", weights_only=True)
                if isinstance(loaded, Tensor) and loaded.shape == (config.vocab_size,):
                    return loaded.to(device="cpu", dtype=torch.int32).contiguous()
        return torch.arange(config.vocab_size, dtype=torch.int32, device="cpu")

    def _apply(self, fn, recurse: bool = True):  # type: ignore[override]
        prev_canonical = self.canonical_id
        super()._apply(fn, recurse=recurse)
        if self.canonical_id.dtype != torch.int32:
            self.canonical_id = prev_canonical.to(device=self.canonical_id.device, dtype=torch.int32)
        return self

    def set_canonical_vocab_map(self, canonical_map: Tensor) -> None:
        if canonical_map.ndim != 1:
            raise ValueError(
                f"Expected 1D canonical_map, got shape {tuple(canonical_map.shape)}"
            )
        self.canonical_id = (
            canonical_map.detach()
            .to(device=self.canonical_id.device, dtype=torch.int32)
            .contiguous()
            .clone()
        )

    def clear_grad_queues(self) -> None:
        for queue in self.sparse_grad_queues:
            queue.clear()

    def forward(self, hidden_states: Tensor, input_ids: Tensor) -> Tensor:
        ids_long = input_ids.detach().to(device=self.canonical_id.device, dtype=torch.int64)
        canon_cpu = (
            self.canonical_id.detach()
            .index_select(0, ids_long.reshape(-1))
            .reshape(ids_long.shape)
            .to(device="cpu", dtype=torch.int32)
        )
        hash_indices = compute_ngram_hashes(
            canon_cpu,
            orders=self.orders,
            table_sizes=self.table_sizes,
            multipliers=self.hash_multipliers,
            bos_canonical_id=self.bos_canonical_id,
        )

        record_grads = self.training and torch.is_grad_enabled()
        anchor = torch.zeros(
            (),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
            requires_grad=record_grads,
        )
        e_t = BatchedHostOffloadedEmbeddingFn.apply(
            anchor,
            hash_indices,
            self.master_tables,
            self.sparse_grad_queues if record_grads else None,
            hidden_states.dtype,
        )

        k = self.w_k(e_t)
        v = self.w_v(e_t)

        h_normed = self.h_norm(hidden_states)
        k_normed = self.k_norm(k)
        gate_logits = (h_normed * k_normed).sum(dim=-1, keepdim=True) * (
            1.0 / math.sqrt(self.hidden_size)
        )
        alpha = torch.sigmoid(gate_logits)
        u = alpha * v

        u_t = u.transpose(1, 2)
        if self.conv_kernel > 1:
            u_t = F.pad(u_t, (self.conv_kernel - 1, 0))
        conv_out = F.silu(self.conv(u_t)).transpose(1, 2) + u

        return hidden_states + self.beta.to(conv_out.dtype) * conv_out

    def export_bf16_tables(self) -> dict[str, Tensor]:
        """Export host master tables as CPU ``bfloat16`` tensors for inference/release."""
        return {
            f"layer_{self.layer_idx}.table_{t}": tbl.detach()
            .to(device="cpu", dtype=torch.bfloat16)
            .contiguous()
            for t, tbl in enumerate(self.master_tables)
        }

    def load_bf16_tables(self, tensors: dict[str, Tensor]) -> None:
        """Restore CPU ``master_tables`` in ``engram_master_dtype`` from exported tensors."""
        with torch.no_grad():
            for t in range(self.tables_per_layer):
                key = f"layer_{self.layer_idx}.table_{t}"
                if key not in tensors:
                    raise KeyError(f"Missing Engram table key {key!r}")
                src = tensors[key]
                expected_shape = self.master_tables[t].shape
                if src.shape != expected_shape:
                    raise ValueError(
                        f"Shape mismatch for {key!r}: expected {tuple(expected_shape)}, "
                        f"got {tuple(src.shape)}"
                    )
                self.master_tables[t].copy_(
                    src.detach().to(device="cpu", dtype=self.master_tables[t].dtype)
                )
