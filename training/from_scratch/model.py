"""Legacy entry point retained for compatibility.

The old custom character-level Transformer has been retired. Yusuf AI now uses
Hugging Face LlamaForCausalLM so the model can be exported to GGUF by llama.cpp.
"""
from transformers import LlamaConfig, LlamaForCausalLM


def create_model(config: LlamaConfig) -> LlamaForCausalLM:
    return LlamaForCausalLM(config)
