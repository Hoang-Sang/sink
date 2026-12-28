"""Wan2.1 backbone package (lazy top-level imports so submodules load cleanly without optional deps)."""

from __future__ import annotations

import importlib

__all__ = ["configs", "distributed", "modules", "WanI2V", "WanT2V"]


def __getattr__(name: str):
    if name in ("configs", "distributed", "modules"):
        return importlib.import_module(f".{name}", __name__)
    if name == "WanI2V":
        return importlib.import_module(".image2video", __name__).WanI2V
    if name == "WanT2V":
        return importlib.import_module(".text2video", __name__).WanT2V
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
