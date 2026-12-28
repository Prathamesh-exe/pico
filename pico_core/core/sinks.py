"""Independent event consumers (UI and file logging) for agent events."""

from __future__ import annotations

import json
import time
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from .events import (
    EVENT_NAMES,
    AgentEndEvent,
    AgentEvent,
    EventEmitter,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    RetryEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
)


class EventSink(Protocol):
    """A consumer that can attach itself to an event emitter."""

    def attach(self, emitter: EventEmitter) -> Callable[[], None]: ...


def event_to_dict(event: AgentEvent) -> dict[str, Any]:
    """Convert an event dataclass into a plain dictionary for logging."""
    if not is_dataclass(event):
        return {"type": getattr(event, "type", type(event).__name__)}
    data: dict[str, Any] = {}
    for field_info in fields(event):
        data[field_info.name] = getattr(event, field_info.name)
    return data


class UISink:
    """Bridge agent events to the existing terminal UI callback protocol."""

    def __init__(self, ui: Any) -> None:
        self.ui = ui
        self._stream_open = False
        self._unsubscribers: list[Callable[[], None]] = []

    def attach(self, emitter: EventEmitter) -> Callable[[], None]:
        self._unsubscribers = [
            emitter.subscribe(name, self.handle) for name in EVENT_NAMES
        ]

        def detach() -> None:
            for unsubscribe in self._unsubscribers:
                unsubscribe()
            self._unsubscribers.clear()

        return detach

    def handle(self, event: AgentEvent) -> None:
        if isinstance(event, MessageStartEvent):
            if event.role == "assistant":
                self._stream_open = True
                self.ui.on_stream_start(event.step)
            return

        if isinstance(event, MessageUpdateEvent):
            if event.delta_type == "text":
                self.ui.on_text_delta(event.delta)
            elif event.delta_type == "reasoning":
                self.ui.on_reasoning_delta(event.delta)
            return

        if isinstance(event, RetryEvent):
            self.ui.on_retry(
                event.attempt, event.retries_total, event.delay, event.reason
            )
            return

        if isinstance(event, MessageEndEvent):
            if event.role == "assistant":
                if self._stream_open:
                    self.ui.on_stream_end()
                    self._stream_open = False
                if event.finish_reason == "length" and not event.message.get("tool_calls"):
                    self.ui.warn(
                        "The response hit the output limit (max_tokens) and may be truncated."
                    )
            return

        if isinstance(event, ToolExecutionStartEvent):
            self.ui.on_tool_start(event.tool_name, dict(event.arguments))
            return

        if isinstance(event, ToolExecutionUpdateEvent):
            update = event.update
            if update.get("type") == "todos_updated":
                plan = update.get("plan")
                if plan is not None:
                    self.ui.on_todos_updated(plan)
            return

        if isinstance(event, ToolExecutionEndEvent):
            self.ui.on_tool_end(
                event.tool_name, event.ok, event.summary, event.duration
            )
            # Optional richer callback for TUI/logging consumers; keeps the
            # legacy on_tool_end signature intact for existing UIs.
            on_result = getattr(self.ui, "on_tool_result", None)
            if callable(on_result):
                on_result(event)
            return

        if isinstance(event, AgentEndEvent):
            if self._stream_open:
                self.ui.on_stream_end()
                self._stream_open = False
            if event.emit_summary:
                if event.stop_reason == "max_steps":
                    self.ui.warn(
                        f"Stopped after {event.steps} step(s) (max_steps). "
                        "Send another message to continue."
                    )
                self.ui.turn_summary(
                    steps=event.steps,
                    elapsed=event.elapsed,
                    prompt_tokens=event.prompt_tokens,
                    completion_tokens=event.completion_tokens,
                    stop_reason=event.stop_reason,
                )


class EventLoggerSink:
    """Write every agent event as one JSON line for debugging/telemetry."""

    def __init__(self, path: Path | str, *, append: bool = True) -> None:
        self.path = Path(path)
        self.append = append
        self._handle: Any = None
        self._unsubscribers: list[Callable[[], None]] = []

    def attach(self, emitter: EventEmitter) -> Callable[[], None]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if self.append else "w"
        self._handle = self.path.open(mode, encoding="utf-8", newline="\n")
        self._unsubscribers = [
            emitter.subscribe(name, self.handle) for name in EVENT_NAMES
        ]

        def detach() -> None:
            for unsubscribe in self._unsubscribers:
                unsubscribe()
            self._unsubscribers.clear()
            if self._handle is not None:
                self._handle.close()
                self._handle = None

        return detach

    def handle(self, event: AgentEvent) -> None:
        if self._handle is None:
            return
        record = {"timestamp": round(time.time(), 6), **event_to_dict(event)}
        self._handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self._handle.flush()
