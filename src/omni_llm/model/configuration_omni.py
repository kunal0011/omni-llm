"""Hugging Face configuration for Omni-LLM (standalone for trust_remote_code)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from transformers import GenerationConfig, PretrainedConfig

DEFAULT_ENGRAM_PRIME_START = 2_500_009

# 16 deterministic distinct positive odd 63-bit primes for multiplicative XOR hashing.
DEFAULT_ENGRAM_HASH_MULTIPLIERS: tuple[int, ...] = (
    3888144303861332309,
    9016591009773780679,
    3342872050095601351,
    2447723695350234533,
    9203313012554166463,
    6475037429020753561,
    7319222594074353031,
    476161530396600703,
    7369679023945423711,
    1892985213822399967,
    4420527053963667121,
    9200286684513627529,
    7843868942157404159,
    881195450409128069,
    5946928076008690201,
    3180999479775249773,
)

DEFAULT_AUTO_MAP: dict[str, str] = {
    "AutoConfig": "configuration_omni.OmniConfig",
    "AutoModelForCausalLM": "modeling_omni.OmniForCausalLM",
}

_MODEL_FIELDS = (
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
)


def _is_prime_int(n: int) -> bool:
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small_primes:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in small_primes:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def generate_engram_primes(count: int, start: int = DEFAULT_ENGRAM_PRIME_START) -> list[int]:
    """Return ``count`` consecutive prime integers greater than or equal to ``start``."""
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    primes: list[int] = []
    candidate = max(2, int(start))
    while len(primes) < count:
        if _is_prime_int(candidate):
            primes.append(candidate)
        if candidate == 2:
            candidate = 3
        elif candidate % 2 == 0:
            candidate += 1
        else:
            candidate += 2
    return primes


def _generate_hash_multipliers(count: int) -> list[int]:
    """Return ``count`` distinct positive odd 63-bit prime multipliers."""
    if count <= len(DEFAULT_ENGRAM_HASH_MULTIPLIERS):
        return list(DEFAULT_ENGRAM_HASH_MULTIPLIERS[:count])
    multipliers = list(DEFAULT_ENGRAM_HASH_MULTIPLIERS)
    state = 0x517CC1B727220A95 + count
    seen = set(multipliers)
    while len(multipliers) < count:
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        cand = (z & 0x7FFFFFFFFFFFFFFF) | 1
        while not _is_prime_int(cand) or cand in seen:
            cand = ((cand + 2) & 0x7FFFFFFFFFFFFFFF) | 1
        seen.add(cand)
        multipliers.append(cand)
    return multipliers


class OmniConfig(PretrainedConfig):
    """Configuration class for Omni-LLM looped MoE + host-offloaded Engram models.

    Note on ``top_k``:
        ``top_k`` denotes the MoE routing top-k experts per token (not sampling
        top-k). It is kept in ``to_dict()`` so ``save_pretrained``/``from_pretrained``
        round-trip faithfully, excluded from ``_get_generation_parameters()`` for
        ``transformers>=5`` save validation, and excluded by
        :meth:`default_generation_config`. Because ``GenerationConfig.from_model_config``
        reads ``to_dict()`` directly, ``OmniForCausalLM`` should initialize its
        ``generation_config`` via :meth:`default_generation_config`.
    """

    model_type = "omni_llm"

    def __init__(
        self,
        vocab_size: int = 151_936,
        hidden_size: int = 1024,
        num_prelude_layers: int = 6,
        num_core_layers: int = 12,
        num_coda_layers: int = 6,
        max_loops: int = 3,
        default_num_loops: int = 3,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1_000_000.0,
        max_position_embeddings: int = 32_768,
        sliding_window_size: int = 1024,
        global_attn_stride: int = 4,
        num_experts: int = 16,
        expert_intermediate_size: int = 1536,
        top_k: int = 2,
        routing_mode: str = "paired",
        router_bias_gamma: float = 1e-3,
        router_z_loss_coef: float = 1e-4,
        engram_layers: list[int] | None = None,
        engram_ngram_orders: list[int] | None = None,
        engram_heads_per_order: int = 4,
        engram_dim: int = 128,
        engram_table_sizes: list[int] | None = None,
        engram_hash_multipliers: list[int] | None = None,
        engram_conv_kernel: int = 4,
        engram_master_dtype: str = "float32",
        enable_early_exit: bool = False,
        early_exit_threshold: float | None = None,
        tie_word_embeddings: bool = True,
        canonical_vocab_map_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_prelude_layers = int(num_prelude_layers)
        self.num_core_layers = int(num_core_layers)
        self.num_coda_layers = int(num_coda_layers)
        self.max_loops = int(max_loops)
        self.default_num_loops = int(default_num_loops)

        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.max_position_embeddings = int(max_position_embeddings)
        self.sliding_window_size = int(sliding_window_size)
        self.global_attn_stride = int(global_attn_stride)

        self.num_experts = int(num_experts)
        self.expert_intermediate_size = int(expert_intermediate_size)
        self.top_k = int(top_k)
        self.routing_mode = str(routing_mode)
        self.router_bias_gamma = float(router_bias_gamma)
        self.router_z_loss_coef = float(router_z_loss_coef)

        self.engram_layers = [1, 5] if engram_layers is None else [int(i) for i in engram_layers]
        self.engram_ngram_orders = (
            [2, 3] if engram_ngram_orders is None else [int(n) for n in engram_ngram_orders]
        )
        self.engram_heads_per_order = int(engram_heads_per_order)
        self.engram_dim = int(engram_dim)
        self.engram_conv_kernel = int(engram_conv_kernel)
        self.engram_master_dtype = str(engram_master_dtype)

        expected_tables = self.engram_table_count
        if engram_table_sizes is None:
            self.engram_table_sizes = generate_engram_primes(
                expected_tables, start=DEFAULT_ENGRAM_PRIME_START
            )
        else:
            self.engram_table_sizes = [int(s) for s in engram_table_sizes]

        if engram_hash_multipliers is None:
            self.engram_hash_multipliers = _generate_hash_multipliers(expected_tables)
        else:
            self.engram_hash_multipliers = [int(m) for m in engram_hash_multipliers]

        self.enable_early_exit = bool(enable_early_exit)
        self.early_exit_threshold = (
            None if early_exit_threshold is None else float(early_exit_threshold)
        )
        self.canonical_vocab_map_path = canonical_vocab_map_path

        auto_map = kwargs.pop("auto_map", None)
        if auto_map is None:
            auto_map = dict(DEFAULT_AUTO_MAP)
        else:
            auto_map = {**DEFAULT_AUTO_MAP, **dict(auto_map)}

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            auto_map=auto_map,
            **kwargs,
        )
        self._validate()

    def _get_generation_parameters(self) -> dict[str, Any]:
        """Exclude MoE routing ``top_k`` from HF generation-parameter checks."""
        get_gen = getattr(super(), "_get_generation_parameters", None)
        if get_gen is None:
            return {}
        params = dict(get_gen())
        params.pop("top_k", None)
        return params

    def default_generation_config(self) -> GenerationConfig:
        """Build a clean ``GenerationConfig`` without leaking MoE routing ``top_k``."""
        config_dict = {
            k: v for k, v in self.to_dict().items() if v is not None and k not in ("top_k", "_from_model_config")
        }
        return GenerationConfig.from_dict(config_dict, return_unused_kwargs=False, _from_model_config=True)

    def _validate(self) -> None:
        if self.num_prelude_layers < 0 or self.num_coda_layers < 0 or self.num_core_layers < 1:
            raise ValueError(
                "Layer counts must satisfy prelude >= 0, core >= 1, coda >= 0; "
                f"got ({self.num_prelude_layers}, {self.num_core_layers}, {self.num_coda_layers})"
            )
        if self.max_loops < 1 or not (1 <= self.default_num_loops <= self.max_loops):
            raise ValueError(
                f"default_num_loops ({self.default_num_loops}) must be in [1, max_loops={self.max_loops}]"
            )
        if self.num_attention_heads < 1 or self.num_key_value_heads < 1:
            raise ValueError("num_attention_heads and num_key_value_heads must be >= 1")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.global_attn_stride < 1:
            raise ValueError(f"global_attn_stride must be >= 1, got {self.global_attn_stride}")
        if self.routing_mode not in ("paired", "global"):
            raise ValueError(f"routing_mode must be 'paired' or 'global', got {self.routing_mode!r}")
        if self.routing_mode == "paired":
            if self.num_experts % 2 != 0:
                raise ValueError(
                    f"paired routing_mode requires an even num_experts, got {self.num_experts}"
                )
            if self.top_k != 2:
                raise ValueError(f"paired routing_mode requires top_k == 2, got {self.top_k}")
        if not (1 <= self.top_k <= self.num_experts):
            raise ValueError(f"top_k ({self.top_k}) must be in [1, num_experts={self.num_experts}]")

        for idx in self.engram_layers:
            if not (0 <= idx < self.num_physical_layers):
                raise ValueError(
                    f"engram layer index {idx} out of bounds for {self.num_physical_layers} physical layers"
                )
        expected_tables = self.engram_table_count
        if len(self.engram_table_sizes) != expected_tables:
            raise ValueError(
                f"Expected {expected_tables} engram_table_sizes, got {len(self.engram_table_sizes)}"
            )
        if len(self.engram_hash_multipliers) != expected_tables:
            raise ValueError(
                f"Expected {expected_tables} engram_hash_multipliers, "
                f"got {len(self.engram_hash_multipliers)}"
            )
        if any(s <= 0 for s in self.engram_table_sizes):
            raise ValueError("All engram_table_sizes must be positive integers")

    @property
    def num_physical_layers(self) -> int:
        return self.num_prelude_layers + self.num_core_layers + self.num_coda_layers

    @property
    def engram_table_count(self) -> int:
        return len(self.engram_layers) * len(self.engram_ngram_orders) * self.engram_heads_per_order

    def logical_layer_count(self, num_loops: int | None = None) -> int:
        loops = self.default_num_loops if num_loops is None else int(num_loops)
        if not (1 <= loops <= self.max_loops):
            raise ValueError(f"num_loops ({loops}) must be in [1, max_loops={self.max_loops}]")
        return self.num_prelude_layers + (loops * self.num_core_layers) + self.num_coda_layers

    def is_global_attention(self, layer_idx: int) -> bool:
        if not (0 <= layer_idx < self.num_physical_layers):
            raise ValueError(
                f"layer_idx {layer_idx} out of bounds for {self.num_physical_layers} physical layers"
            )
        return (layer_idx % self.global_attn_stride) == (self.global_attn_stride - 1)

    def is_core_layer(self, layer_idx: int) -> bool:
        if not (0 <= layer_idx < self.num_physical_layers):
            raise ValueError(
                f"layer_idx {layer_idx} out of bounds for {self.num_physical_layers} physical layers"
            )
        return self.num_prelude_layers <= layer_idx < (self.num_prelude_layers + self.num_core_layers)

    def estimate_parameter_counts(self) -> dict[str, int]:
        """Estimate GPU, active, host Engram, and grand total parameter counts."""
        d = self.hidden_size
        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim
        n_layers = self.num_physical_layers

        embeddings = self.vocab_size * d * (1 if self.tie_word_embeddings else 2)

        attn_per_layer = (
            d * q_dim  # q_proj
            + d * kv_dim  # k_proj
            + d * kv_dim  # v_proj
            + q_dim * d  # o_proj
            + self.head_dim  # q_norm
            + self.head_dim  # k_norm
            + 2 * d  # input_layernorm + post_attention_layernorm
        )
        attention = n_layers * attn_per_layer + d  # + final RMSNorm

        expert_params = 3 * d * self.expert_intermediate_size  # gate, up, down
        router_params = d * self.num_experts + 1  # router linear + gate_scale
        moe_per_layer = self.num_experts * expert_params + router_params
        moe_active_per_layer = self.top_k * expert_params + router_params
        moe_total = n_layers * moe_per_layer

        engram_in_dim = len(self.engram_ngram_orders) * self.engram_heads_per_order * self.engram_dim
        engram_fusion_per_layer = (
            engram_in_dim * d  # W_K
            + engram_in_dim * d  # W_V
            + d * self.engram_conv_kernel  # depthwise causal Conv1d
            + 2 * d  # RMSNorm(h_t), RMSNorm(k)
            + 1  # learnable scalar beta
        )
        engram_gpu_fusion = len(self.engram_layers) * engram_fusion_per_layer

        loop_embed_params = self.max_loops * d
        loop_gate_params = self.max_loops * self.num_core_layers
        exit_gate_params = self.max_loops * (d + 1)
        loop_and_exit = loop_embed_params + loop_gate_params + exit_gate_params

        gpu_total = embeddings + attention + moe_total + engram_gpu_fusion + loop_and_exit
        gpu_active_1x = (
            embeddings + attention + (n_layers * moe_active_per_layer) + engram_gpu_fusion + loop_and_exit
        )
        extra_core_passes = max(0, self.default_num_loops - 1) * self.num_core_layers
        gpu_effective_3x = gpu_active_1x + extra_core_passes * (attn_per_layer + moe_active_per_layer)

        engram_tables = sum(self.engram_table_sizes) * self.engram_dim
        grand_total = gpu_total + engram_tables

        return {
            "embeddings": embeddings,
            "attention": attention,
            "moe_total": moe_total,
            "moe_active_per_layer": moe_active_per_layer,
            "engram_gpu_fusion": engram_gpu_fusion,
            "loop_and_exit": loop_and_exit,
            "gpu_total": gpu_total,
            "gpu_active_1x": gpu_active_1x,
            "gpu_effective_3x": gpu_effective_3x,
            "engram_tables": engram_tables,
            "grand_total": grand_total,
        }

    @classmethod
    def from_yaml(cls, path: str | Path) -> OmniConfig:
        """Load an ``OmniConfig`` from a YAML file (either flat or with a ``model:`` block)."""
        import yaml

        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected mapping in YAML config {path}, got {type(raw).__name__}")
        if "model" in raw:
            model_dict = raw["model"]
            if not isinstance(model_dict, dict):
                raise ValueError(f"Expected mapping under 'model' in {path}")
            unknown = sorted(set(model_dict.keys()) - set(_MODEL_FIELDS))
            if unknown:
                raise ValueError(f"Unknown keys under 'model' in {path}: {', '.join(unknown)}")
            filtered = model_dict
        else:
            filtered = {k: v for k, v in raw.items() if k in _MODEL_FIELDS}
        return cls(**filtered)
