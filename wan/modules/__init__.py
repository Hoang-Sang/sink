"""Wan2.1 model modules with lazy attribute loading."""

from __future__ import annotations

import importlib

__all__ = [
    "WanVAE",
    "WanModel",
    "CausalWanModel",
    "T5Model",
    "T5Encoder",
    "T5Decoder",
    "T5EncoderModel",
    "HuggingfaceTokenizer",
    "flash_attention",
    "attention",
]

_EXPORT_MAP = {
    "flash_attention": (".attention", "flash_attention"),
    "attention": (".attention", "attention"),
    "WanModel": (".model", "WanModel"),
    "CausalWanModel": (".causal_model", "CausalWanModel"),
    "T5Model": (".t5", "T5Model"),
    "T5Encoder": (".t5", "T5Encoder"),
    "T5Decoder": (".t5", "T5Decoder"),
    "T5EncoderModel": (".t5", "T5EncoderModel"),
    "HuggingfaceTokenizer": (".tokenizers", "HuggingfaceTokenizer"),
    "WanVAE": (".vae", "WanVAE"),
}


def __getattr__(name: str):
    if name in _EXPORT_MAP:
        mod_rel, attr = _EXPORT_MAP[name]
        return getattr(importlib.import_module(mod_rel, __name__), attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
