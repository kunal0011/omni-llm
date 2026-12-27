"""Looped Transformer + Paired Sparse MoE + Host-Offloaded Engram backbone (OmniForCausalLM)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    GenerationConfig,
    GenerationMixin,
    PreTrainedModel,
)
from transformers.modeling_outputs import CausalLMOutputWithPast

from .attention import HybridGQAAttention, LogicalKVCache, RMSNorm, RotaryEmbedding
from .configuration_omni import OmniConfig
from .engram import EngramMemoryModule, HostOffloadedEmbeddingFn, compute_ngram_hashes
from .moe import PairedSparseMoE


class OmniGenerationConfig(GenerationConfig):
    """GenerationConfig subclass that strips MoE routing ``top_k`` from OmniConfig."""

    @classmethod
    def from_model_config(cls, model_config: Any) -> OmniGenerationConfig:
        config_dict = (
            dict(model_config.to_dict())
            if not isinstance(model_config, dict)
            else dict(model_config)
        )
        config_dict.pop("top_k", None)
        return super().from_model_config(config_dict)


@dataclass
class OmniCausalLMOutput(CausalLMOutputWithPast):
    """Causal LM output exposing separate ``lm_loss`` and ``aux_z_loss`` terms."""

    lm_loss: Tensor | None = None
    aux_z_loss: Tensor | None = None
    loops_executed: int | None = None


class OmniDecoderLayer(nn.Module):
    """Single physical Omni decoder layer.

    Order: RMSNorm -> HybridGQAAttention -> residual -> optional EngramMemoryModule
    -> RMSNorm -> PairedSparseMoE -> residual.
    """

    def __init__(self, config: OmniConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = HybridGQAAttention(config, self.layer_idx)
        self.engram: EngramMemoryModule | None = (
            EngramMemoryModule(config, self.layer_idx)
            if self.layer_idx in config.engram_layers
            else None
        )
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = PairedSparseMoE(config, self.layer_idx)

    def _run_engram_with_cache(
        self,
        hidden_states: Tensor,
        input_ids: Tensor,
        kv_cache: LogicalKVCache,
        cache_idx: int,
        is_fresh_seq: bool,
    ) -> Tensor:
        engram = self.engram
        assert engram is not None

        cache_state: dict[int, tuple[Tensor | None, Tensor | None]] = getattr(
            kv_cache, "_engram_state", None
        )  # type: ignore[assignment]
        if cache_state is None:
            cache_state = {}
            kv_cache._engram_state = cache_state  # type: ignore[attr-defined]

        if is_fresh_seq:
            prev_ids: Tensor | None = None
            prev_u: Tensor | None = None
        else:
            prev_ids, prev_u = cache_state.get(cache_idx, (None, None))

        q_len = input_ids.shape[1]
        max_order = max(engram.orders)
        full_ids = input_ids if prev_ids is None else torch.cat((prev_ids, input_ids), dim=1)

        ids_long = full_ids.detach().to(device=engram.canonical_id.device, dtype=torch.int64)
        canon_cpu = (
            engram.canonical_id.detach()
            .index_select(0, ids_long.reshape(-1))
            .reshape(ids_long.shape)
            .to(device="cpu", dtype=torch.int32)
        )
        full_hashes = compute_ngram_hashes(
            canon_cpu,
            orders=engram.orders,
            table_sizes=engram.table_sizes,
            multipliers=engram.hash_multipliers,
            bos_canonical_id=engram.bos_canonical_id,
        )
        hash_indices = [h[:, -q_len:] for h in full_hashes]

        record_grads = engram.training and torch.is_grad_enabled()
        anchor = torch.zeros(
            (),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
            requires_grad=record_grads,
        )
        chunks = [
            HostOffloadedEmbeddingFn.apply(
                anchor,
                hash_indices[t],
                engram.master_tables[t],
                engram.sparse_grad_queues[t] if record_grads else None,
                hidden_states.dtype,
                None,
            )
            for t in range(engram.tables_per_layer)
        ]
        e_t = torch.cat(chunks, dim=-1)

        k = engram.w_k(e_t)
        v = engram.w_v(e_t)

        h_normed = engram.h_norm(hidden_states)
        k_normed = engram.k_norm(k)
        gate_logits = (h_normed * k_normed).sum(dim=-1, keepdim=True) * (
            1.0 / math.sqrt(engram.hidden_size)
        )
        alpha = torch.sigmoid(gate_logits)
        u = alpha * v

        u_cat = u if prev_u is None else torch.cat((prev_u, u), dim=1)
        prev_u_len = 0 if prev_u is None else prev_u.shape[1]
        pad_needed = max(0, (engram.conv_kernel - 1) - prev_u_len)

        u_in = u_cat.transpose(1, 2)
        if pad_needed > 0:
            u_in = F.pad(u_in, (pad_needed, 0))
        conv_res = F.silu(engram.conv(u_in)).transpose(1, 2)[:, -q_len:, :]
        conv_out = conv_res + u

        next_prev_ids = full_ids[:, -(max_order - 1) :].detach() if max_order > 1 else None
        next_prev_u = u_cat[:, -(engram.conv_kernel - 1) :].detach() if engram.conv_kernel > 1 else None
        cache_state[cache_idx] = (next_prev_ids, next_prev_u)

        return hidden_states + engram.beta.to(conv_out.dtype) * conv_out

    def forward(
        self,
        hidden_states: Tensor,
        input_ids: Tensor | None = None,
        position_offset: int = 0,
        attention_mask: Tensor | None = None,
        kv_cache: LogicalKVCache | None = None,
        logical_layer_idx: int | None = None,
        loop_idx: int = 0,
    ) -> tuple[Tensor, Tensor]:
        cache_idx = self.layer_idx if logical_layer_idx is None else logical_layer_idx
        is_fresh_seq = kv_cache is not None and kv_cache.seq_len(cache_idx) == 0

        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        attn_out = self.self_attn(
            normed,
            position_offset=position_offset,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
            logical_layer_idx=logical_layer_idx,
        )
        hidden_states = residual + attn_out

        if self.engram is not None:
            if input_ids is None:
                raise ValueError(
                    f"input_ids is required for layer {self.layer_idx} with EngramMemoryModule"
                )
            if kv_cache is not None:
                hidden_states = self._run_engram_with_cache(
                    hidden_states, input_ids, kv_cache, cache_idx, is_fresh_seq
                )
            else:
                hidden_states = self.engram(hidden_states, input_ids)

        residual = hidden_states
        normed = self.post_attention_layernorm(hidden_states)
        moe_out, z_loss = self.mlp(normed, loop_idx=loop_idx)
        hidden_states = residual + moe_out
        return hidden_states, z_loss


class OmniForCausalLM(PreTrainedModel, GenerationMixin):
    """Omni-LLM looped Transformer + paired Sparse MoE + host-offloaded Engram causal LM."""

    config_class = OmniConfig
    generation_config_class = OmniGenerationConfig
    supports_gradient_checkpointing = True
    _tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}
    _no_split_modules = ["OmniDecoderLayer"]

    def __init__(self, config: OmniConfig) -> None:
        super().__init__(config)
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [OmniDecoderLayer(config, idx) for idx in range(config.num_physical_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Looped core parameters: zero-initialized so extra loops start as exact identity.
        self.loop_embed = nn.Parameter(torch.zeros(config.max_loops, config.hidden_size))
        self.loop_gate = nn.Parameter(torch.zeros(config.max_loops, config.num_core_layers))
        self.exit_gate = nn.Linear(config.hidden_size, config.max_loops, bias=True)

        self.gradient_checkpointing = False
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        std = getattr(self.config, "initializer_range", 0.02) or 0.02
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)
        elif isinstance(module, RotaryEmbedding):
            if module.inv_freq.device.type != "meta":
                module._build_cache(module.max_position_embeddings, device=module.inv_freq.device)
        elif isinstance(module, PairedSparseMoE):
            nn.init.zeros_(module.gate_scale)
            if module._expert_counts.device.type != "meta":
                module._expert_counts.zero_()
            if module._token_counts.device.type != "meta":
                module._token_counts.zero_()
        elif isinstance(module, EngramMemoryModule):
            nn.init.zeros_(module.beta)
        elif module is self:
            nn.init.zeros_(self.loop_embed)
            nn.init.zeros_(self.loop_gate)

    def _set_gradient_checkpointing(self, enable: bool = True, gradient_checkpointing_func: Any = None) -> None:
        self.gradient_checkpointing = bool(enable)

    def engram_modules(self) -> list[EngramMemoryModule]:
        return [layer.engram for layer in self.layers if layer.engram is not None]

    def export_engram_bf16(self) -> dict[str, Tensor]:
        exported: dict[str, Tensor] = {}
        for mod in self.engram_modules():
            exported.update(mod.export_bf16_tables())
        return exported

    def load_engram_tables(self, tensors: dict[str, Tensor]) -> None:
        for mod in self.engram_modules():
            mod.load_bf16_tables(tensors)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Any,
        *model_args: Any,
        **kwargs: Any,
    ) -> OmniForCausalLM:
        """Load backbone weights via ``PreTrainedModel.from_pretrained`` and restore Engram tables."""
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, **kwargs)
        if pretrained_model_name_or_path is None or not model.engram_modules():
            return model

        engram_file: Path | None = None
        subfolder = kwargs.get("subfolder")
        local_root = Path(str(pretrained_model_name_or_path))
        if local_root.is_dir():
            search_dir = local_root / subfolder if subfolder else local_root
            candidate = search_dir / "engram_tables.safetensors"
            if candidate.is_file():
                engram_file = candidate
        else:
            from huggingface_hub import hf_hub_download
            from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError

            dl_kwargs: dict[str, Any] = {}
            for key in ("revision", "cache_dir", "subfolder", "local_files_only"):
                if key in kwargs and kwargs[key] is not None:
                    dl_kwargs[key] = kwargs[key]
            token = kwargs.get("token", kwargs.get("use_auth_token"))
            if token is not None:
                dl_kwargs["token"] = token
            try:
                resolved = hf_hub_download(
                    repo_id=str(pretrained_model_name_or_path),
                    filename="engram_tables.safetensors",
                    **dl_kwargs,
                )
                engram_file = Path(resolved)
            except (EntryNotFoundError, LocalEntryNotFoundError, FileNotFoundError):
                engram_file = None

        if engram_file is not None and engram_file.is_file():
            from safetensors.torch import load_file

            model.load_engram_tables(load_file(str(engram_file), device="cpu"))

        return model

    def update_all_router_biases(self, gamma: float | None = None) -> None:
        for layer in self.layers:
            layer.mlp.update_expert_bias(gamma=gamma)

    def _run_layer(
        self,
        layer: OmniDecoderLayer,
        hidden_states: Tensor,
        input_ids: Tensor,
        position_offset: int,
        attention_mask: Tensor | None,
        kv_cache: LogicalKVCache | None,
        logical_layer_idx: int,
        loop_idx: int,
    ) -> tuple[Tensor, Tensor]:
        if self.gradient_checkpointing and self.training and kv_cache is None:
            def _ckpt_fn(h: Tensor, ids: Tensor) -> tuple[Tensor, Tensor]:
                return layer(
                    h,
                    input_ids=ids,
                    position_offset=position_offset,
                    attention_mask=attention_mask,
                    kv_cache=None,
                    logical_layer_idx=logical_layer_idx,
                    loop_idx=loop_idx,
                )

            return checkpoint(_ckpt_fn, hidden_states, input_ids, use_reentrant=False)  # type: ignore[return-value]

        return layer(
            hidden_states,
            input_ids=input_ids,
            position_offset=position_offset,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
            logical_layer_idx=logical_layer_idx,
            loop_idx=loop_idx,
        )

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        labels: Tensor | None = None,
        num_loops: int | None = None,
        past_key_values: LogicalKVCache | None = None,
        use_cache: bool = False,
        return_dict: bool = True,
        early_exit_threshold: float | None = None,
    ) -> OmniCausalLMOutput | tuple[Any, ...]:
        loops = self.config.default_num_loops if num_loops is None else int(num_loops)
        if not (1 <= loops <= self.config.max_loops):
            raise ValueError(f"num_loops ({loops}) must be in [1, max_loops={self.config.max_loops}]")

        threshold = (
            early_exit_threshold
            if early_exit_threshold is not None
            else (self.config.early_exit_threshold if self.config.enable_early_exit else None)
        )
        if threshold is not None and (use_cache or past_key_values is not None):
            raise ValueError(
                "Dynamic early exit (early_exit_threshold is set) cannot be combined with "
                "LogicalKVCache (use_cache=True or past_key_values provided)."
            )

        expected_logical = self.config.logical_layer_count(loops)
        if use_cache and past_key_values is None:
            past_key_values = LogicalKVCache(expected_logical)
        elif past_key_values is not None and past_key_values.num_logical_layers != expected_logical:
            raise ValueError(
                f"Expected LogicalKVCache with {expected_logical} logical layers for "
                f"num_loops={loops}, got {past_key_values.num_logical_layers}"
            )

        position_offset = 0 if past_key_values is None else past_key_values.seq_len(0)

        hidden_states = self.embed_tokens(input_ids)
        total_z_loss = hidden_states.new_zeros((), dtype=torch.float32)
        logical_idx = 0

        n_prelude = self.config.num_prelude_layers
        n_core = self.config.num_core_layers
        n_coda = self.config.num_coda_layers

        # Prelude executes once.
        for i in range(n_prelude):
            hidden_states, z_loss = self._run_layer(
                self.layers[i],
                hidden_states,
                input_ids,
                position_offset,
                attention_mask,
                past_key_values,
                logical_idx,
                loop_idx=0,
            )
            total_z_loss = total_z_loss + z_loss
            logical_idx += 1

        # Looped core executes up to `loops` times with residual gating.
        loops_executed = 0
        for k in range(loops):
            hidden_states = hidden_states + self.loop_embed[k].to(hidden_states.dtype)
            for i in range(n_core):
                layer_out, z_loss = self._run_layer(
                    self.layers[n_prelude + i],
                    hidden_states,
                    input_ids,
                    position_offset,
                    attention_mask,
                    past_key_values,
                    logical_idx,
                    loop_idx=k,
                )
                if k == 0:
                    # Exact 1.0 bypass on the first pass for exact dense-teacher upcycling parity.
                    hidden_states = layer_out
                else:
                    gate = torch.tanh(self.loop_gate[k, i].float()).to(hidden_states.dtype)
                    hidden_states = hidden_states + gate * (layer_out - hidden_states)
                total_z_loss = total_z_loss + z_loss
                logical_idx += 1

            loops_executed = k + 1
            if not self.training and threshold is not None and k < (loops - 1):
                exit_prob = torch.sigmoid(self.exit_gate(hidden_states[:, -1, :])[:, k])
                if bool((exit_prob >= threshold).all().item()):
                    break

        # Coda executes once.
        coda_start = n_prelude + n_core
        coda_logical_start = n_prelude + (loops * n_core)
        for i in range(n_coda):
            hidden_states, z_loss = self._run_layer(
                self.layers[coda_start + i],
                hidden_states,
                input_ids,
                position_offset,
                attention_mask,
                past_key_values,
                coda_logical_start + i,
                loop_idx=0,
            )
            total_z_loss = total_z_loss + z_loss

        hidden_states = self.norm(hidden_states)

        lm_loss: Tensor | None = None
        loss: Tensor | None = None
        logits: Tensor | None = None

        # Chunked lm_head + cross-entropy avoids materializing [B, T, V] fp32 logits (~25 GB at 8x2048x152k).
        num_tokens = hidden_states.shape[0] * hidden_states.shape[1]
        use_chunked_ce = (
            labels is not None
            and return_dict
            and self.training
            and num_tokens > 1024
        )

        if use_chunked_ce:
            assert labels is not None
            shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.size(-1))
            shift_labels = labels[:, 1:].reshape(-1)
            valid_mask = shift_labels != -100
            valid_count = valid_mask.sum()
            if bool((valid_count > 0).item()):
                chunk_size = 1024
                n_shift = shift_hidden.shape[0]
                lm_head_weight = self.lm_head.weight

                def _ce_chunk(h_c: Tensor, l_c: Tensor, w: Tensor) -> Tensor:
                    lg = F.linear(h_c, w).float()
                    return F.cross_entropy(lg, l_c, ignore_index=-100, reduction="sum")

                total_ce = shift_hidden.new_zeros((), dtype=torch.float32)
                for start in range(0, n_shift, chunk_size):
                    end = min(start + chunk_size, n_shift)
                    h_c = shift_hidden[start:end]
                    l_c = shift_labels[start:end]
                    if self.gradient_checkpointing:
                        total_ce = total_ce + checkpoint(_ce_chunk, h_c, l_c, lm_head_weight, use_reentrant=False)  # type: ignore[operator]
                    else:
                        total_ce = total_ce + _ce_chunk(h_c, l_c, lm_head_weight)
                lm_loss = total_ce / valid_count.to(dtype=torch.float32)
            else:
                lm_loss = (shift_hidden.sum() + self.lm_head.weight.sum()) * 0.0
            loss = lm_loss + total_z_loss.to(lm_loss.dtype)
        else:
            logits = self.lm_head(hidden_states)
            if labels is not None:
                shift_logits = logits[:, :-1, :].contiguous().float()
                shift_labels = labels[:, 1:].contiguous()
                if (shift_labels != -100).any():
                    lm_loss = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                    )
                else:
                    lm_loss = shift_logits.sum() * 0.0
                loss = lm_loss + total_z_loss.to(lm_loss.dtype)

        if not return_dict:
            if loss is None:
                return (logits, past_key_values)
            return (loss, logits, past_key_values)

        return OmniCausalLMOutput(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values if use_cache or past_key_values is not None else None,
            lm_loss=lm_loss,
            aux_z_loss=total_z_loss,
            loops_executed=loops_executed,
        )

    @torch.no_grad()
    def generate_tokens(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        num_loops: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        early_exit_threshold: float | None = None,
    ) -> Tensor:
        """Autoregressively generate up to ``max_new_tokens`` tokens using LogicalKVCache."""
        max_new_tokens = int(max_new_tokens)
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
        if max_new_tokens == 0:
            return input_ids.clone()

        loops = self.config.default_num_loops if num_loops is None else int(num_loops)
        threshold = (
            early_exit_threshold
            if early_exit_threshold is not None
            else (self.config.early_exit_threshold if self.config.enable_early_exit else None)
        )

        was_training = self.training
        self.eval()
        try:
            generated = input_ids.clone()
            bsz = generated.shape[0]
            device = generated.device
            finished = torch.zeros(bsz, dtype=torch.bool, device=device)

            # Disable KV caching when early exit can skip core passes dynamically per token.
            use_kv_cache = threshold is None
            kv_cache: LogicalKVCache | None = (
                LogicalKVCache(self.config.logical_layer_count(loops)) if use_kv_cache else None
            )

            for step in range(max_new_tokens):
                model_input = generated if (not use_kv_cache or step == 0) else generated[:, -1:]
                out = self.forward(
                    input_ids=model_input,
                    num_loops=loops,
                    past_key_values=kv_cache,
                    use_cache=use_kv_cache,
                    early_exit_threshold=threshold,
                )
                assert isinstance(out, OmniCausalLMOutput) and out.logits is not None
                next_logits = out.logits[:, -1, :]

                if temperature <= 0.0:
                    next_token = next_logits.argmax(dim=-1, keepdim=True)
                else:
                    scaled = next_logits.float() / float(temperature)
                    probs = F.softmax(scaled, dim=-1)
                    if top_p < 1.0:
                        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
                        cumulative = torch.cumsum(sorted_probs, dim=-1)
                        remove_mask = cumulative > float(top_p)
                        remove_mask[:, 1:] = remove_mask[:, :-1].clone()
                        remove_mask[:, 0] = False
                        sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
                        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                        sampled_pos = torch.multinomial(sorted_probs, num_samples=1)
                        next_token = sorted_indices.gather(-1, sampled_pos)
                    else:
                        next_token = torch.multinomial(probs, num_samples=1)

                if eos_token_id is not None:
                    eos_fill = torch.full_like(next_token, int(eos_token_id))
                    next_token = torch.where(finished.unsqueeze(-1), eos_fill, next_token)
                    finished = finished | (next_token.squeeze(-1) == int(eos_token_id))

                generated = torch.cat((generated, next_token), dim=1)
                if eos_token_id is not None and bool(finished.all().item()):
                    break

            return generated
        finally:
            if was_training:
                self.train()


def _register_auto_classes() -> None:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    if OmniConfig.model_type not in CONFIG_MAPPING:
        AutoConfig.register(OmniConfig.model_type, OmniConfig)
    try:
        AutoModelForCausalLM.register(OmniConfig, OmniForCausalLM)
    except ValueError:
        pass


_register_auto_classes()
