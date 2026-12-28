"""Pico - a small, effective terminal coding agent."""

__version__ = "0.1.0"


__all__ = ["__version__", "ModelRuntime", "RequestOptions"]


def __getattr__(name: str):
    if name in {"ModelRuntime", "RequestOptions"}:
        from .providers.runtime import ModelRuntime, RequestOptions

        return {"ModelRuntime": ModelRuntime, "RequestOptions": RequestOptions}[name]
    raise AttributeError(name)
