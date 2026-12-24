"""Omni-7B: Looped Transformer + Sparse MoE + Host-Offloaded Engram N-Gram LLM."""

from omni_llm.model.configuration_omni import OmniConfig, generate_engram_primes

__version__ = "0.1.0"

__all__ = ["OmniConfig", "generate_engram_primes", "__version__"]
