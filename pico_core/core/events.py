"""Typed agent lifecycle events and a small synchronous event emitter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Union

EventName = Literal[
    "agent_start",
    "agent_end",
    "turn_start",
    "turn_end",
    "message_start",
    "message_update",
    "message_end",
    "tool_execution_start",
    "tool_execution_update",
    "tool_execution_end",
    "retry",
    "tree_navigation_start",
    "tree_navigation_end",
]

AGENT_START: EventName = "agent_start"
AGENT_END: EventName = "agent_end"
TURN_START: EventName = "turn_start"
TURN_END: EventName = "turn_end"
MESSAGE_START: EventName = "message_start"
MESSAGE_UPDATE: EventName = "message_update"
MESSAGE_END: EventName = "message_end"
TOOL_EXECUTION_START: EventName = "tool_execution_start"
TOOL_EXECUTION_UPDATE: EventName = "tool_execution_update"
TOOL_EXECUTION_END: EventName = "tool_execution_end"
RETRY: EventName = "retry"
TREE_NAVIGATION_START: EventName = "tree_navigation_start"
TREE_NAVIGATION_END: EventName = "tree_navigation_end"

EVENT_NAMES: tuple[EventName, ...] = (
    AGENT_START,
    AGENT_END,
    TURN_START,
    TURN_END,
    MESSAGE_START,
    MESSAGE_UPDATE,
    MESSAGE_END,
    TOOL_EXECUTION_START,
    TOOL_EXECUTION_UPDATE,
    TOOL_EXECUTION_END,
    RETRY,
    TREE_NAVIGATION_START,
    TREE_NAVIGATION_END,
)


@dataclass(frozen=True)
class AgentStartEvent:
    prompt: str = ""
    type: Literal["agent_start"] = field(default="agent_start", init=False)


@dataclass(frozen=True)
class AgentEndEvent:
    stop_reason: str = "complete"
    messages: tuple[dict[str, Any], ...] = ()
    steps: int = 0
    elapsed: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None
    emit_summary: bool = True
    type: Literal["agent_end"] = field(default="agent_end", init=False)


@dataclass(frozen=True)
class TurnStartEvent:
    turn: int = 0
    step: int = 0
    type: Literal["turn_start"] = field(default="turn_start", init=False)


@dataclass(frozen=True)
class TurnEndEvent:
    turn: int = 0
    step: int = 0
    assistant_message: dict[str, Any] | None = None
    tool_results: tuple[dict[str, Any], ...] = ()
    stop_reason: str | None = None
    type: Literal["turn_end"] = field(default="turn_end", init=False)


@dataclass(frozen=True)
class MessageStartEvent:
    message: dict[str, Any]
    step: int = 0
    type: Literal["message_start"] = field(default="message_start", init=False)

    @property
    def role(self) -> str | None:
        role = self.message.get("role")
        return role if isinstance(role, str) else None


@dataclass(frozen=True)
class MessageUpdateEvent:
    delta_type: Literal["text", "reasoning", "tool_call"] = "text"
    delta: str = ""
    step: int = 0
    type: Literal["message_update"] = field(default="message_update", init=False)


@dataclass(frozen=True)
class MessageEndEvent:
    message: dict[str, Any]
    step: int = 0
    finish_reason: str | None = None
    error: str | None = None
    type: Literal["message_end"] = field(default="message_end", init=False)

    @property
    def role(self) -> str | None:
        role = self.message.get("role")
        return role if isinstance(role, str) else None


@dataclass(frozen=True)
class ToolExecutionStartEvent:
    tool_call_id: str
    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    step: int = 0
    parent_call_id: str | None = None
    depth: int = 0
    execution_mode: str = "sequential"
    type: Literal["tool_execution_start"] = field(default="tool_execution_start", init=False)


@dataclass(frozen=True)
class ToolExecutionUpdateEvent:
    tool_call_id: str
    tool_name: str
    update: dict[str, Any] = field(default_factory=dict)
    step: int = 0
    parent_call_id: str | None = None
    depth: int = 0
    type: Literal["tool_execution_update"] = field(default="tool_execution_update", init=False)


@dataclass(frozen=True)
class ToolExecutionEndEvent:
    tool_call_id: str
    tool_name: str
    content: str = ""
    ok: bool = True
    summary: str = ""
    duration: float = 0.0
    step: int = 0
    is_error: bool = False
    details: dict[str, Any] = field(default_factory=dict)
    structured: Any = None
    usage: dict[str, Any] = field(default_factory=dict)
    progress: tuple[dict[str, Any], ...] = ()
    parent_call_id: str | None = None
    depth: int = 0
    type: Literal["tool_execution_end"] = field(default="tool_execution_end", init=False)


@dataclass(frozen=True)
class RetryEvent:
    attempt: int = 0
    retries_total: int = 0
    delay: float = 0.0
    reason: str = ""
    type: Literal["retry"] = field(default="retry", init=False)


@dataclass(frozen=True)
class TreeNavigationStartEvent:
    selected_entry_id: str = ""
    destination_entry_id: str = ""
    current_leaf_id: str | None = None
    common_ancestor_id: str | None = None
    abandoned_entry_ids: tuple[str, ...] = ()
    is_user_message: bool = False
    summarize: bool = False
    type: Literal["tree_navigation_start"] = field(default="tree_navigation_start", init=False)


@dataclass(frozen=True)
class TreeNavigationEndEvent:
    selected_entry_id: str = ""
    destination_entry_id: str | None = None
    status: str = "navigated"  # navigated | cancelled | failed
    leaf_id: str | None = None
    summary_entry_id: str | None = None
    summary_generated: bool = False
    editor_text: str | None = None
    error: str | None = None
    type: Literal["tree_navigation_end"] = field(default="tree_navigation_end", init=False)


AgentEvent = Union[
    AgentStartEvent,
    AgentEndEvent,
    TurnStartEvent,
    TurnEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    MessageEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    ToolExecutionEndEvent,
    RetryEvent,
    TreeNavigationStartEvent,
    TreeNavigationEndEvent,
]

EventListener = Callable[[AgentEvent], None]


class EventEmitter:
    """Ordered, synchronous event emitter with unsubscribe support.

    Listener return values are ignored: ordinary listeners are observational.
    Hooks are a separate registry and are the supported way to modify or block
    execution.
    """

    def __init__(self) -> None:
        self._listeners: dict[str, list[EventListener]] = {
            name: [] for name in EVENT_NAMES
        }

    def subscribe(
        self, event_type: EventName, listener: EventListener
    ) -> Callable[[], None]:
        if event_type not in self._listeners:
            raise ValueError(f"Unknown event type: {event_type!r}")
        listeners = self._listeners[event_type]
        if listener not in listeners:
            listeners.append(listener)

        def unsubscribe() -> None:
            try:
                listeners.remove(listener)
            except ValueError:
                pass

        return unsubscribe

    def unsubscribe(self, event_type: EventName, listener: EventListener) -> None:
        if event_type not in self._listeners:
            raise ValueError(f"Unknown event type: {event_type!r}")
        try:
            self._listeners[event_type].remove(listener)
        except ValueError:
            pass

    def emit(self, event: AgentEvent) -> None:
        # Snapshot so listeners may subscribe/unsubscribe while handling an event.
        for listener in list(self._listeners.get(event.type, ())):
            listener(event)

    def listener_count(self, event_type: EventName | None = None) -> int:
        if event_type is None:
            return sum(len(listeners) for listeners in self._listeners.values())
        if event_type not in self._listeners:
            raise ValueError(f"Unknown event type: {event_type!r}")
        return len(self._listeners[event_type])

    def clear(self) -> None:
        for listeners in self._listeners.values():
            listeners.clear()
