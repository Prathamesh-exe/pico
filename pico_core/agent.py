"""Backward-compatible Agent facade over the session/runtime layer."""

from __future__ import annotations

from .core.loop import TurnResult
from .core.runtime import AgentSession


class Agent(AgentSession):
    """Compatibility name for :class:`pico_core.core.runtime.AgentSession`."""


__all__ = ["Agent", "TurnResult"]
