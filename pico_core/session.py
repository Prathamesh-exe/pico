"""Session/runtime layer coordinating state, events, hooks, and queues."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .agent_loop import AgentLoop, AgentLoopCallbacks, TurnResult
from .codebase import CodebaseInfo, scan_workspace
from .config import Config
from .context import ContextManager
from .events import (
    MESSAGE_END,
    AgentEvent,
    EventEmitter,
    MessageEndEvent,
    RetryEvent,
)
from .hooks import (
    AfterToolCallContext,
    AfterTurnContext,
    BeforeAgentStartContext,
    BeforeToolCallContext,
    BeforeTurnContext,
    HookHandler,
    HookName,
    HookRegistry,
)
from .llm import LLMProvider
from .permissions import PermissionManager
from .planner import Plan
from .sinks import EventSink, UISink
from .state import AgentState
from .tools import ToolContext, ToolRegistry


class PendingMessageQueue:
    """Small FIFO for steering or follow-up messages."""

    MODES = ("one-at-a-time", "all")

    def __init__(self, mode: str = "one-at-a-time") -> None:
        if mode not in self.MODES:
            raise ValueError(f"Unknown queue mode: {mode!r}")
        self._mode = mode
        self._items: list[str] = []

    @property
    def mode(self) -> str:
        return self._mode

    @mode.setter
    def mode(self, value: str) -> None:
        if value not in self.MODES:
            raise ValueError(f"Unknown queue mode: {value!r}")
        self._mode = value

    def enqueue(self, message: str) -> None:
        if not isinstance(message, str):
            raise TypeError("Queued messages must be strings.")
        self._items.append(message)

    def peek(self) -> list[str]:
        if not self._items:
            return []
        if self._mode == "all":
            return list(self._items)
        return [self._items[0]]

    def drain(self) -> list[str]:
        messages = self.peek()
        if messages:
            del self._items[: len(messages)]
        return messages

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)


class JsonlSessionStore:
    """Minimal append-only JSONL transcript store for one session."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def append(self, message: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(message, ensure_ascii=False) + "\n")

    def load_messages(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        messages: list[dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict):
                messages.append(value)
        return messages


class AgentSession:
    """Coordinates the minimal loop with hooks, events, queues, and sinks."""

    def __init__(
        self,
        *,
        config: Config,
        workspace: Path,
        provider: LLMProvider,
        tools: ToolRegistry,
        permissions: PermissionManager,
        plan: Plan | None = None,
        ui: Any = None,
        codebase: CodebaseInfo | None = None,
        plan_mode: bool = False,
        session_store: JsonlSessionStore | None = None,
    ) -> None:
        if ui is None:
            from .ui import NullUI

            ui = NullUI()

        self.config = config
        self.workspace = Path(workspace).resolve()
        self._provider = provider
        self.tools = tools
        self.permissions = permissions
        self.plan = plan if plan is not None else Plan()
        self.ui = ui
        self.plan_mode = bool(plan_mode)
        self.codebase = codebase or scan_workspace(
            self.workspace, ignore_dirs=config.extra_ignore_dirs
        )
        self.context = ContextManager(
            workspace=self.workspace,
            config=config,
            codebase=self.codebase,
            plan=self.plan,
            plan_mode=self.plan_mode,
        )
        self.tool_ctx = ToolContext(
            workspace=self.workspace,
            config=config,
            permissions=permissions,
            plan=self.plan,
            ui=self.ui,
        )
        self.state = AgentState(messages=self.context.history)
        self.events = EventEmitter()
        self.hooks = HookRegistry()
        self._steering = PendingMessageQueue()
        self._follow_up = PendingMessageQueue()
        self._sink_detachers: list[Callable[[], None]] = []
        self.session_store = session_store
        if self.session_store is not None:
            self.subscribe(MESSAGE_END, self._persist_message)
        self._attach_retry_callback(self._provider)
        self._ui_sink = UISink(self.ui)
        self.add_sink(self._ui_sink)

    @property
    def provider(self) -> LLMProvider:
        return self._provider

    @provider.setter
    def provider(self, value: LLMProvider) -> None:
        self._provider = value
        if hasattr(self, "events"):
            self._attach_retry_callback(value)

    def _attach_retry_callback(self, provider: LLMProvider) -> None:
        """Route provider retry notifications through session events."""
        if getattr(provider, "_pico_retry_owner", None) is self:
            return
        if not hasattr(provider, "on_retry"):
            return
        original = getattr(provider, "on_retry")
        if not callable(original) and original is not None:
            return

        def retry_callback(
            attempt: int, retries_total: int, delay: float, reason: str
        ) -> None:
            self._publish(
                RetryEvent(
                    attempt=attempt,
                    retries_total=retries_total,
                    delay=delay,
                    reason=reason,
                )
            )
            if original is not None:
                original(attempt, retries_total, delay, reason)

        setattr(provider, "on_retry", retry_callback)
        try:
            setattr(provider, "_pico_retry_owner", self)
        except Exception:
            pass

    def _persist_message(self, event: AgentEvent) -> None:
        if self.session_store is None or not isinstance(event, MessageEndEvent):
            return
        if event.error is not None:
            return
        role = event.role
        if role not in {"user", "assistant", "tool"}:
            return
        self.session_store.append(dict(event.message))

    def restore_session(self) -> list[dict[str, Any]]:
        """Replace in-memory history with messages loaded from the store."""
        if self.session_store is None:
            return []
        messages = self.session_store.load_messages()
        self.context.history[:] = messages
        return list(messages)

    # ------------------------------------------------------------- observability
    def subscribe(
        self, event_type: Any, listener: Callable[[AgentEvent], None]
    ) -> Callable[[], None]:
        return self.events.subscribe(event_type, listener)

    def add_sink(self, sink: EventSink) -> Callable[[], None]:
        detach = sink.attach(self.events)
        self._sink_detachers.append(detach)
        return detach

    def register_hook(self, hook: HookName, handler: HookHandler) -> Callable[[], None]:
        return self.hooks.register(hook, handler)

    # ------------------------------------------------------------------- queues
    @property
    def steering_queue(self) -> PendingMessageQueue:
        return self._steering

    @property
    def follow_up_queue(self) -> PendingMessageQueue:
        return self._follow_up

    @property
    def steering_mode(self) -> str:
        return self._steering.mode

    @steering_mode.setter
    def steering_mode(self, value: str) -> None:
        self._steering.mode = value

    @property
    def follow_up_mode(self) -> str:
        return self._follow_up.mode

    @follow_up_mode.setter
    def follow_up_mode(self, value: str) -> None:
        self._follow_up.mode = value

    def steer(self, message: str) -> None:
        self._steering.enqueue(message)

    def follow_up(self, message: str) -> None:
        self._follow_up.enqueue(message)

    def clear_steering_queue(self) -> None:
        self._steering.clear()

    def clear_follow_up_queue(self) -> None:
        self._follow_up.clear()

    def clear_all_queues(self) -> None:
        self._steering.clear()
        self._follow_up.clear()

    def has_queued_messages(self) -> bool:
        return bool(self._steering) or bool(self._follow_up)

    # --------------------------------------------------------------- lifecycle
    def set_plan_mode(self, enabled: bool) -> None:
        self.plan_mode = bool(enabled)
        self.context.plan_mode = self.plan_mode

    def reset(self) -> None:
        """Start a fresh conversation while keeping the session configuration."""
        self.context.clear()
        self.plan.clear()
        self.permissions.session_allowed.clear()
        self.provider.new_session()
        self.clear_all_queues()
        self.state.reset()

    def _publish(self, event: AgentEvent) -> None:
        self.state.apply_event(event)
        self.events.emit(event)

    def _loop_callbacks(self) -> AgentLoopCallbacks:
        def before_turn(turn: int, step: int):
            return self.hooks.run_before_turn(
                BeforeTurnContext(turn=turn, step=step, state=self.state)
            )

        def after_turn(
            turn: int,
            step: int,
            assistant_message: dict[str, Any] | None,
            tool_results: tuple[dict[str, Any], ...],
        ):
            return self.hooks.run_after_turn(
                AfterTurnContext(
                    turn=turn,
                    step=step,
                    assistant_message=assistant_message,
                    tool_results=tool_results,
                    state=self.state,
                )
            )

        def before_tool_call(tool_call: Any, arguments: dict[str, Any]):
            return self.hooks.run_before_tool_call(
                BeforeToolCallContext(
                    tool_call=tool_call,
                    arguments=arguments,
                    state=self.state,
                )
            )

        def after_tool_call(tool_call: Any, result: Any, duration: float):
            return self.hooks.run_after_tool_call(
                AfterToolCallContext(
                    tool_call=tool_call,
                    result=result,
                    duration=duration,
                    state=self.state,
                )
            )

        return AgentLoopCallbacks(
            publish=self._publish,
            before_turn=before_turn,
            after_turn=after_turn,
            before_tool_call=before_tool_call,
            after_tool_call=after_tool_call,
            get_steering_messages=self._steering.drain,
            get_follow_up_messages=self._follow_up.drain,
        )

    def run_turn(self, user_input: str) -> TurnResult:
        """Run one prompt through the minimal loop and return its outcome."""
        if self.state.is_running:
            raise RuntimeError("Agent session is already running a turn.")

        start = self.hooks.run_before_agent_start(
            BeforeAgentStartContext(prompt=user_input, state=self.state)
        )
        if start.block_reason is not None:
            self.state.mark_blocked(start.block_reason)
            return TurnResult(stop_reason="blocked", content=start.block_reason)

        prompt = start.prompt if start.prompt is not None else user_input
        if start.inject_context:
            prompt = (
                f"{prompt}\n\n{start.inject_context}" if prompt else start.inject_context
            )

        loop = AgentLoop(
            config=self.config,
            context=self.context,
            tools=self.tools,
            tool_ctx=self.tool_ctx,
            plan_mode=self.plan_mode,
            callbacks=self._loop_callbacks(),
        )
        return loop.run(prompt, self.provider)
