"""Central, observable state for one Pico agent session."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .events import (
    AgentEndEvent,
    AgentEvent,
    AgentStartEvent,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    RetryEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    TurnEndEvent,
    TurnStartEvent,
)


@dataclass(frozen=True)
class TurnInfo:
    """Snapshot of the currently executing turn."""

    turn: int
    step: int
    started_at: float


@dataclass
class AgentState:
    """Single source of runtime and transcript state for an agent session.

    ``messages`` is the transcript history owned by the session's context
    manager (the list is shared by reference so events and context stay in
    sync without copying the transcript on every step).
    """

    messages: list[dict[str, Any]] = field(default_factory=list)
    status: str = "idle"
    is_running: bool = False
    is_streaming: bool = False
    streaming_message: dict[str, Any] | None = None
    pending_tool_calls: set[str] = field(default_factory=set)
    current_turn: TurnInfo | None = None
    turn_count: int = 0
    stop_reason: str | None = None
    error_message: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_seconds: float = 0.0
    started_at: float | None = None
    retry_count: int = 0
    last_retry: dict[str, Any] | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def snapshot(self) -> dict[str, Any]:
        """Return a shallow, serializable view for observability/telemetry."""
        return {
            "status": self.status,
            "is_running": self.is_running,
            "is_streaming": self.is_streaming,
            "streaming_message": dict(self.streaming_message)
            if self.streaming_message is not None
            else None,
            "pending_tool_calls": sorted(self.pending_tool_calls),
            "current_turn": (
                {
                    "turn": self.current_turn.turn,
                    "step": self.current_turn.step,
                    "started_at": self.current_turn.started_at,
                }
                if self.current_turn is not None
                else None
            ),
            "turn_count": self.turn_count,
            "stop_reason": self.stop_reason,
            "error_message": self.error_message,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "elapsed_seconds": self.elapsed_seconds,
            "retry_count": self.retry_count,
            "last_retry": dict(self.last_retry) if self.last_retry else None,
        }

    def reset(self) -> None:
        self.messages.clear()
        self.status = "idle"
        self.is_running = False
        self.is_streaming = False
        self.streaming_message = None
        self.pending_tool_calls = set()
        self.current_turn = None
        self.turn_count = 0
        self.stop_reason = None
        self.error_message = None
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.elapsed_seconds = 0.0
        self.started_at = None
        self.retry_count = 0
        self.last_retry = None

    def mark_blocked(self, reason: str) -> None:
        self.status = "blocked"
        self.stop_reason = "blocked"
        self.error_message = reason
        self.is_running = False
        self.is_streaming = False
        self.streaming_message = None
        self.pending_tool_calls = set()
        self.current_turn = None

    def apply_event(self, event: AgentEvent) -> None:
        """Reduce one lifecycle event into state before observers are called."""
        if isinstance(event, AgentStartEvent):
            self.status = "running"
            self.is_running = True
            self.is_streaming = False
            self.streaming_message = None
            self.pending_tool_calls = set()
            self.current_turn = None
            self.turn_count = 0
            self.stop_reason = None
            self.error_message = None
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.elapsed_seconds = 0.0
            self.started_at = time.monotonic()
            self.retry_count = 0
            self.last_retry = None
            return

        if isinstance(event, TurnStartEvent):
            self.status = "running"
            self.current_turn = TurnInfo(
                turn=event.turn, step=event.step, started_at=time.monotonic()
            )
            self.turn_count = max(self.turn_count, event.turn)
            return

        if isinstance(event, MessageStartEvent):
            if event.role == "assistant":
                self.is_streaming = True
                self.streaming_message = dict(event.message)
                self.status = "streaming"
            return

        if isinstance(event, MessageUpdateEvent):
            if self.streaming_message is None:
                self.streaming_message = {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "",
                }
            if event.delta_type == "text":
                self.streaming_message["content"] = (
                    str(self.streaming_message.get("content") or "") + event.delta
                )
            elif event.delta_type == "reasoning":
                self.streaming_message["reasoning_content"] = (
                    str(self.streaming_message.get("reasoning_content") or "")
                    + event.delta
                )
            return

        if isinstance(event, MessageEndEvent):
            if event.role == "assistant":
                self.is_streaming = False
                self.streaming_message = None
                if self.status == "streaming":
                    self.status = "running"
            return

        if isinstance(event, ToolExecutionStartEvent):
            self.pending_tool_calls.add(event.tool_call_id)
            self.status = "tool"
            return

        if isinstance(event, ToolExecutionEndEvent):
            self.pending_tool_calls.discard(event.tool_call_id)
            if self.status == "tool" and not self.pending_tool_calls:
                self.status = "running"
            return

        if isinstance(event, TurnEndEvent):
            self.current_turn = None
            if self.status == "tool":
                self.status = "running"
            return

        if isinstance(event, RetryEvent):
            self.retry_count += 1
            self.last_retry = {
                "attempt": event.attempt,
                "retries_total": event.retries_total,
                "delay": event.delay,
                "reason": event.reason,
            }
            return

        if isinstance(event, AgentEndEvent):
            self.is_running = False
            self.is_streaming = False
            self.streaming_message = None
            self.pending_tool_calls = set()
            self.current_turn = None
            self.stop_reason = event.stop_reason
            self.status = event.stop_reason
            self.error_message = event.error
            self.prompt_tokens = event.prompt_tokens
            self.completion_tokens = event.completion_tokens
            self.elapsed_seconds = event.elapsed
            return
