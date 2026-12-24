"""Resilient Hugging Face streaming, EOS document packing, and resumable mixture loading."""

from __future__ import annotations

import copy
import random
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch.utils.data import IterableDataset

from omni_llm.data.mcp_augment import augment_to_mcp_or_skill, normalize_tool_record
from omni_llm.data.templates import (
    IGNORE_INDEX,
    TokenizerProtocol,
    is_tool_holdout,
    tokenize_assistant_only,
)


@dataclass(frozen=True)
class DatasetSourceSpec:
    """Declarative specification for a streaming dataset source."""

    name: str
    config: str | None = None
    split: str = "train"
    column: str = "text"
    weight: float = 1.0
    stage: str = "pretrain"
    license: str = "unknown"
    exclude_sources: tuple[str, ...] = ()
    holdout_docs: int = 0
    is_tool: bool = False
    holdout_count: int = 0
    dataset_size_hint: int | None = None
    eval_split: str | None = None

    def __post_init__(self) -> None:
        if self.weight < 0:
            raise ValueError(f"weight must be non-negative, got {self.weight}")
        if self.holdout_docs < 0:
            raise ValueError(f"holdout_docs must be non-negative, got {self.holdout_docs}")
        if self.holdout_count < 0:
            raise ValueError(f"holdout_count must be non-negative, got {self.holdout_count}")
        if self.exclude_sources and not isinstance(self.exclude_sources, tuple):
            object.__setattr__(self, "exclude_sources", tuple(self.exclude_sources))


# Stage registries matching Spec §6 verbatim (all non-gated HF streaming datasets).
STAGE_REGISTRIES: dict[str, tuple[DatasetSourceSpec, ...]] = {
    "pretrain": (
        DatasetSourceSpec(
            name="HuggingFaceFW/fineweb-edu",
            config="sample-10BT",
            split="train",
            column="text",
            weight=0.50,
            stage="pretrain",
            license="ODC-By-1.0",
            holdout_docs=2000,
        ),
        DatasetSourceSpec(
            name="HuggingFaceTB/smollm-corpus",
            config="cosmopedia-v2",
            split="train",
            column="text",
            weight=0.30,
            stage="pretrain",
            license="Apache 2.0",
        ),
        DatasetSourceSpec(
            name="open-web-math/open-web-math",
            config="default",
            split="train",
            column="text",
            weight=0.20,
            stage="pretrain",
            license="ODC-By-1.0",
        ),
    ),
    "sft": (
        DatasetSourceSpec(
            name="allenai/tulu-3-sft-mixture",
            config=None,
            split="train",
            column="messages",
            weight=0.65,
            stage="sft",
            license="ODC-By-1.0",
        ),
        DatasetSourceSpec(
            name="HuggingFaceH4/ultrachat_200k",
            config=None,
            split="train_sft",
            eval_split="test_sft",
            column="messages",
            weight=0.15,
            stage="sft",
            license="MIT",
        ),
        DatasetSourceSpec(
            name="NousResearch/hermes-function-calling-v1",
            config=None,
            split="train",
            column="conversations",
            weight=0.07,
            stage="sft",
            license="Apache 2.0",
            is_tool=True,
            holdout_count=500,
            dataset_size_hint=11574,
        ),
        DatasetSourceSpec(
            name="Team-ACE/ToolACE",
            config=None,
            split="train",
            column="conversations",
            weight=0.07,
            stage="sft",
            license="Apache 2.0",
            is_tool=True,
            holdout_count=500,
            dataset_size_hint=11300,
        ),
        DatasetSourceSpec(
            name="glaiveai/glaive-function-calling-v2",
            config=None,
            split="train",
            column="chat",
            weight=0.06,
            stage="sft",
            license="Apache 2.0",
            is_tool=True,
            holdout_count=500,
            dataset_size_hint=112960,
        ),
    ),
    "dpo": (
        DatasetSourceSpec(
            name="HuggingFaceH4/ultrafeedback_binarized",
            config=None,
            split="train_prefs",
            eval_split="test_prefs",
            column="chosen",
            weight=1.0,
            stage="dpo",
            license="MIT",
        ),
    ),
    "grpo": (
        DatasetSourceSpec(
            name="openai/gsm8k",
            config="main",
            split="train",
            eval_split="test",
            column="question",
            weight=0.35,
            stage="grpo",
            license="MIT",
        ),
        DatasetSourceSpec(
            name="AI-MO/NuminaMath-CoT",
            config=None,
            split="train",
            column="problem",
            weight=0.45,
            stage="grpo",
            license="Apache 2.0",
        ),
        DatasetSourceSpec(
            name="NousResearch/hermes-function-calling-v1",
            config=None,
            split="train",
            column="conversations",
            weight=0.10,
            stage="grpo",
            license="Apache 2.0",
            is_tool=True,
            holdout_count=500,
            dataset_size_hint=11574,
        ),
        DatasetSourceSpec(
            name="Team-ACE/ToolACE",
            config=None,
            split="train",
            column="conversations",
            weight=0.10,
            stage="grpo",
            license="Apache 2.0",
            is_tool=True,
            holdout_count=500,
            dataset_size_hint=11300,
        ),
    ),
}


def get_stage_names() -> tuple[str, ...]:
    """Return canonical training stage names in pipeline order."""
    return tuple(STAGE_REGISTRIES.keys())


def get_stage_specs(
    stage: str,
    exclude_sources: Iterable[str] | None = None,
) -> list[DatasetSourceSpec]:
    """Return dataset specs for a stage (or ``'all'``), applying optional source exclusions."""
    if stage == "all":
        specs = [spec for s_name in STAGE_REGISTRIES for spec in STAGE_REGISTRIES[s_name]]
    elif stage in STAGE_REGISTRIES:
        specs = list(STAGE_REGISTRIES[stage])
    else:
        valid = ("all", *STAGE_REGISTRIES.keys())
        raise ValueError(f"Unknown stage {stage!r}; expected one of {valid}")

    if not exclude_sources:
        return specs

    excl_tuple = tuple(dict.fromkeys(exclude_sources))
    updated: list[DatasetSourceSpec] = []
    for spec in specs:
        if spec.name == "allenai/tulu-3-sft-mixture":
            merged = tuple(dict.fromkeys((*spec.exclude_sources, *excl_tuple)))
            updated.append(replace(spec, exclude_sources=merged))
        else:
            updated.append(spec)
    return updated


def _serialize_rng_state(rng: random.Random) -> dict[str, Any]:
    version, internal_state, gauss_next = rng.getstate()
    return {
        "version": version,
        "state": list(internal_state),
        "gauss_next": gauss_next,
    }


def _deserialize_rng_state(rng: random.Random, data: dict[str, Any]) -> None:
    rng.setstate((int(data["version"]), tuple(data["state"]), data.get("gauss_next")))


def _encode_text(tokenizer: TokenizerProtocol, text: str) -> list[int]:
    try:
        return list(tokenizer.encode(text, add_special_tokens=False))
    except TypeError:
        return list(tokenizer.encode(text))


def retry_with_backoff(
    fn: Callable[[], Any],
    *,
    max_retries: int = 3,
    backoff_base: float = 0.5,
    backoff_factor: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[Any, int]:
    """Execute ``fn`` with exponential backoff; returns ``(result, attempts_used)``."""
    if max_retries < 0:
        raise ValueError(f"max_retries must be non-negative, got {max_retries}")

    total_attempts = max_retries + 1
    last_exc: Exception | None = None
    for attempt in range(1, total_attempts + 1):
        try:
            return fn(), attempt
        except Exception as exc:
            last_exc = exc
            if attempt >= total_attempts:
                raise
            delay = backoff_base * (backoff_factor ** (attempt - 1))
            if delay > 0:
                sleep_fn(delay)

    assert last_exc is not None
    raise last_exc


def load_hf_stream(
    spec: DatasetSourceSpec,
    *,
    split: str | None = None,
    max_retries: int = 3,
    backoff_base: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Iterable[dict[str, Any]]:
    """Lazily open a streaming Hugging Face dataset with exponential backoff retries."""
    from datasets import load_dataset

    target_split = split or spec.split

    def _open() -> Iterable[dict[str, Any]]:
        if spec.config:
            return load_dataset(spec.name, spec.config, split=target_split, streaming=True)
        return load_dataset(spec.name, split=target_split, streaming=True)

    dataset, _ = retry_with_backoff(
        _open,
        max_retries=max_retries,
        backoff_base=backoff_base,
        sleep_fn=sleep_fn,
    )
    return dataset


def _is_tool_dataset_name(name: str) -> bool:
    low = name.lower()
    return any(key in low for key in ("hermes", "toolace", "glaive"))


class PackedSequenceStream(IterableDataset):
    """Document-boundary EOS packing stream with filtering and exact cursor resume."""

    def __init__(
        self,
        source: Iterable[dict[str, Any]] | Callable[[], Iterable[dict[str, Any]]] | None = None,
        tokenizer: TokenizerProtocol | None = None,
        seq_len: int = 2048,
        *,
        spec: DatasetSourceSpec | None = None,
        column: str | None = None,
        eos_token_id: int | None = None,
        exclude_sources: Iterable[str] = (),
        split_mode: str = "train",
        holdout_docs: int | None = None,
        is_tool: bool | None = None,
        tool_holdout_count: int | None = None,
        dataset_size_hint: int | None = None,
        mcp_augment_prob: float = 0.0,
        seed: int = 0,
        cycle: bool = False,
        drop_last: bool = True,
    ) -> None:
        if tokenizer is None:
            raise ValueError("tokenizer is required")
        if seq_len <= 0:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        if split_mode not in ("train", "eval"):
            raise ValueError(f"split_mode must be 'train' or 'eval', got {split_mode!r}")
        if not (0.0 <= mcp_augment_prob <= 1.0):
            raise ValueError(f"mcp_augment_prob must be in [0, 1], got {mcp_augment_prob}")

        resolved_eos = eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
        if resolved_eos is None:
            raise ValueError("eos_token_id must be provided or set on tokenizer")

        self.spec = spec
        self.source = source
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.eos_token_id = int(resolved_eos)
        self.split_mode = split_mode
        self.mcp_augment_prob = mcp_augment_prob
        self.seed = seed
        self.cycle = cycle
        self.drop_last = drop_last

        self.column = column if column is not None else (spec.column if spec is not None else "text")
        self.holdout_docs = holdout_docs if holdout_docs is not None else (spec.holdout_docs if spec is not None else 0)
        base_is_tool = is_tool if is_tool is not None else (spec.is_tool if spec is not None else False)
        self.is_tool = bool(base_is_tool or (spec is not None and _is_tool_dataset_name(spec.name)))
        self.tool_holdout_count = (
            tool_holdout_count if tool_holdout_count is not None else (spec.holdout_count if spec is not None else 0)
        )
        self.dataset_size_hint = (
            dataset_size_hint if dataset_size_hint is not None else (spec.dataset_size_hint if spec is not None else None)
        )

        if self.is_tool and self.tool_holdout_count > 0 and self.dataset_size_hint is None:
            raise ValueError(
                "dataset_size_hint must be explicitly set when tool_holdout_count > 0 "
                "to avoid defaulting to a 50% holdout split"
            )

        spec_excl = spec.exclude_sources if spec is not None else ()
        self.exclude_sources: frozenset[str] = frozenset((*spec_excl, *exclude_sources))

        # Resumable state.
        self._doc_index: int = 0
        self._emitted_batches: int = 0
        self._buf_input_ids: list[int] = []
        self._buf_labels: list[int] = []
        self._source_epoch: int = 0
        self._rng = random.Random(seed)
        self._resume_skip: int = 0
        self._resumed: bool = False

    def _open_source(self) -> Iterator[dict[str, Any]]:
        if self.source is not None:
            iterable = self.source() if callable(self.source) else self.source
            return iter(iterable)
        if self.spec is not None:
            split = self.spec.eval_split if (self.split_mode == "eval" and self.spec.eval_split) else self.spec.split
            return iter(load_hf_stream(self.spec, split=split))
        raise ValueError("Either source or spec must be provided to PackedSequenceStream")

    def _encode_row(self, row: dict[str, Any]) -> tuple[list[int], list[int]] | None:
        """Convert one raw row into ``(input_ids, labels)`` with EOS boundary marker."""
        if self.exclude_sources:
            row_source = row.get("source")
            if row_source is not None and row_source in self.exclude_sources:
                return None

        if self.is_tool:
            dataset_name = self.spec.name if self.spec is not None else "hermes-function-calling-v1"
            rec = normalize_tool_record(dataset_name, row)
            if rec is None:
                return None

            if self.tool_holdout_count > 0:
                in_holdout = is_tool_holdout(
                    rec["id"],
                    holdout_count=self.tool_holdout_count,
                    dataset_size_hint=self.dataset_size_hint,
                )
                if self.split_mode == "train" and in_holdout:
                    return None
                if self.split_mode == "eval" and not in_holdout:
                    return None

            if self.mcp_augment_prob > 0.0 and self.split_mode == "train":
                if self._rng.random() < self.mcp_augment_prob:
                    rec = augment_to_mcp_or_skill(rec, self._rng, mode="auto")

            tok_out = tokenize_assistant_only(
                rec["messages"],
                self.tokenizer,
                max_length=self.seq_len,
                tools=rec.get("tools") or None,
            )
            if not tok_out["input_ids"]:
                return None
            return (
                tok_out["input_ids"] + [self.eos_token_id],
                tok_out["labels"] + [IGNORE_INDEX],
            )

        if self.column == "messages":
            messages = row.get("messages")
            if not isinstance(messages, list) or not messages:
                return None
            tools = row.get("tools") if isinstance(row.get("tools"), list) else None
            tok_out = tokenize_assistant_only(
                messages,
                self.tokenizer,
                max_length=self.seq_len,
                tools=tools,
            )
            if not tok_out["input_ids"]:
                return None
            return (
                tok_out["input_ids"] + [self.eos_token_id],
                tok_out["labels"] + [IGNORE_INDEX],
            )

        text = row.get(self.column)
        if not isinstance(text, str) or not text.strip():
            return None
        ids = _encode_text(self.tokenizer, text)
        if not ids:
            return None
        ids_with_eos = ids + [self.eos_token_id]
        return ids_with_eos, list(ids_with_eos)

    def state_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the stream cursor and packing buffer."""
        return {
            "doc_index": self._doc_index,
            "emitted_batches": self._emitted_batches,
            "buffer_input_ids": list(self._buf_input_ids),
            "buffer_labels": list(self._buf_labels),
            "source_epoch": self._source_epoch,
            "rng_state": _serialize_rng_state(self._rng),
            "seq_len": self.seq_len,
            "split_mode": self.split_mode,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore stream cursor, packing buffer, and RNG state for exact resume."""
        self._doc_index = int(state["doc_index"])
        self._emitted_batches = int(state["emitted_batches"])
        self._buf_input_ids = [int(x) for x in state["buffer_input_ids"]]
        self._buf_labels = [int(x) for x in state["buffer_labels"]]
        self._source_epoch = int(state.get("source_epoch", 0))
        if "rng_state" in state:
            _deserialize_rng_state(self._rng, state["rng_state"])
        # On the next __iter__, skip already-consumed raw rows so _doc_index matches identically.
        self._resume_skip = self._doc_index
        self._resumed = True

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        if self._resumed:
            self._resumed = False
        else:
            self._doc_index = 0
            self._buf_input_ids.clear()
            self._buf_labels.clear()
            self._resume_skip = 0

        # First emit any complete sequences already buffered from a resumed state.
        while len(self._buf_input_ids) >= self.seq_len:
            chunk_ids = self._buf_input_ids[: self.seq_len]
            chunk_labels = self._buf_labels[: self.seq_len]
            del self._buf_input_ids[: self.seq_len]
            del self._buf_labels[: self.seq_len]
            if not any(lbl != IGNORE_INDEX for lbl in chunk_labels[1:]):
                continue
            self._emitted_batches += 1
            yield {
                "input_ids": torch.tensor(chunk_ids, dtype=torch.long),
                "labels": torch.tensor(chunk_labels, dtype=torch.long),
            }

        while True:
            raw_it = self._open_source()
            skip = self._resume_skip
            self._resume_skip = 0
            exhausted_during_skip = False
            if skip > 0:
                for _ in range(skip):
                    try:
                        next(raw_it)
                    except StopIteration:
                        exhausted_during_skip = True
                        break
            if exhausted_during_skip:
                break

            done_eval_holdout = False
            emitted_this_epoch = 0
            for row in raw_it:
                raw_idx = self._doc_index
                self._doc_index += 1

                if self.holdout_docs > 0:
                    if self.split_mode == "train" and raw_idx < self.holdout_docs:
                        continue
                    if self.split_mode == "eval" and raw_idx >= self.holdout_docs:
                        done_eval_holdout = True
                        break

                if not isinstance(row, dict):
                    continue

                encoded = self._encode_row(row)
                if encoded is None:
                    continue

                doc_ids, doc_labels = encoded
                self._buf_input_ids.extend(doc_ids)
                self._buf_labels.extend(doc_labels)

                while len(self._buf_input_ids) >= self.seq_len:
                    chunk_ids = self._buf_input_ids[: self.seq_len]
                    chunk_labels = self._buf_labels[: self.seq_len]
                    del self._buf_input_ids[: self.seq_len]
                    del self._buf_labels[: self.seq_len]
                    if not any(lbl != IGNORE_INDEX for lbl in chunk_labels[1:]):
                        continue
                    self._emitted_batches += 1
                    emitted_this_epoch += 1
                    yield {
                        "input_ids": torch.tensor(chunk_ids, dtype=torch.long),
                        "labels": torch.tensor(chunk_labels, dtype=torch.long),
                    }

            if done_eval_holdout or not self.cycle or emitted_this_epoch == 0:
                break
            self._source_epoch += 1
            self._doc_index = 0

        if not self.drop_last and self._buf_input_ids:
            pad_len = self.seq_len - len(self._buf_input_ids)
            chunk_ids = self._buf_input_ids + [self.eos_token_id] * pad_len
            chunk_labels = self._buf_labels + [IGNORE_INDEX] * pad_len
            self._buf_input_ids.clear()
            self._buf_labels.clear()
            if any(lbl != IGNORE_INDEX for lbl in chunk_labels[1:]):
                self._emitted_batches += 1
                yield {
                    "input_ids": torch.tensor(chunk_ids, dtype=torch.long),
                    "labels": torch.tensor(chunk_labels, dtype=torch.long),
                }


class MixedStreamingLoader(IterableDataset):
    """Weighted deterministic interleaving over multiple ``DatasetSourceSpec`` streams."""

    def __init__(
        self,
        specs: Sequence[DatasetSourceSpec],
        tokenizer: TokenizerProtocol,
        seq_len: int = 2048,
        *,
        split_mode: str = "train",
        seed: int = 0,
        source_factories: dict[str, Callable[[], Iterable[dict[str, Any]]]] | None = None,
        loader_fn: Callable[[DatasetSourceSpec], Iterable[dict[str, Any]]] | None = None,
        eos_token_id: int | None = None,
        mcp_augment_prob: float = 0.0,
        exclude_sources: Iterable[str] = (),
        cycle: bool = False,
        drop_last: bool = True,
    ) -> None:
        if not specs:
            raise ValueError("specs must be non-empty")
        if all(s.weight <= 0 for s in specs):
            raise ValueError("at least one spec must have positive weight")

        self.specs = list(specs)
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.split_mode = split_mode
        self.seed = seed
        self.cycle = cycle
        self._rng = random.Random(seed)
        self._emitted_batches: int = 0

        factories = source_factories or {}
        excl_tuple = tuple(exclude_sources)

        self._stream_keys: list[str] = []
        self._streams: list[PackedSequenceStream] = []
        self._exhausted: list[bool] = []

        for idx, spec in enumerate(self.specs):
            stream_key = f"{spec.name}:{spec.config or 'default'}:{idx}"
            self._stream_keys.append(stream_key)

            src: Callable[[], Iterable[dict[str, Any]]] | None = None
            qualified = f"{spec.name}:{spec.config}" if spec.config else spec.name
            if qualified in factories:
                src = factories[qualified]
            elif spec.name in factories:
                src = factories[spec.name]
            elif loader_fn is not None:
                def _make_loader(target: DatasetSourceSpec) -> Callable[[], Iterable[dict[str, Any]]]:
                    return lambda: loader_fn(target)

                src = _make_loader(spec)

            stream = PackedSequenceStream(
                source=src,
                tokenizer=tokenizer,
                seq_len=seq_len,
                spec=spec,
                eos_token_id=eos_token_id,
                exclude_sources=excl_tuple,
                split_mode=split_mode,
                mcp_augment_prob=mcp_augment_prob,
                seed=seed + idx + 1,
                cycle=cycle,
                drop_last=drop_last,
            )
            self._streams.append(stream)
            self._exhausted.append(spec.weight <= 0)

    def state_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of mixer RNG and every child stream cursor."""
        return {
            "emitted_batches": self._emitted_batches,
            "rng_state": _serialize_rng_state(self._rng),
            "exhausted": list(self._exhausted),
            "streams": {
                key: stream.state_dict()
                for key, stream in zip(self._stream_keys, self._streams)
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore mixer RNG, exhausted flags, and all child stream cursors."""
        self._emitted_batches = int(state["emitted_batches"])
        if "rng_state" in state:
            _deserialize_rng_state(self._rng, state["rng_state"])
        if "exhausted" in state:
            self._exhausted = [bool(x) for x in state["exhausted"]]
        stream_states = copy.deepcopy(state.get("streams", {}))
        for key, stream in zip(self._stream_keys, self._streams):
            if key in stream_states:
                stream.load_state_dict(stream_states[key])

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        iterators: dict[int, Iterator[dict[str, torch.Tensor]]] = {
            idx: iter(self._streams[idx])
            for idx, is_done in enumerate(self._exhausted)
            if not is_done
        }

        while iterators:
            active_indices = sorted(iterators.keys())
            active_weights = [self.specs[i].weight for i in active_indices]
            chosen = self._rng.choices(active_indices, weights=active_weights, k=1)[0]
            try:
                batch = next(iterators[chosen])
            except StopIteration:
                self._exhausted[chosen] = True
                del iterators[chosen]
                continue

            self._emitted_batches += 1
            yield batch


__all__ = [
    "STAGE_REGISTRIES",
    "DatasetSourceSpec",
    "MixedStreamingLoader",
    "PackedSequenceStream",
    "get_stage_names",
    "get_stage_specs",
    "load_hf_stream",
    "retry_with_backoff",
]
