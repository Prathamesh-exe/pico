"""LLM provider transport and provider request adapters."""

from __future__ import annotations

__all__ = ["ModelRuntime", "RequestOptions"]


def __getattr__(name: str):
    if name in __all__:
        from .runtime import ModelRuntime, RequestOptions

        return {"ModelRuntime": ModelRuntime, "RequestOptions": RequestOptions}[name]
    raise AttributeError(name)
