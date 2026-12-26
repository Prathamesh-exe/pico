"""Backward-compatible Agent facade over the session/runtime layer."""

from __future__ import annotations

from .agent_loop import TurnResult
from .session import AgentSession


class Agent(AgentSession):
    """Compatibility name for :class:`pico_core.session.AgentSession`."""


__all__ = ["Agent", "TurnResult"]
