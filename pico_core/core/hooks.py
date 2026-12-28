"""Lifecycle hooks that can influence execution around the agent loop."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Literal

from ..providers.llm import ToolCall
from .state import AgentState
from ..tools.base import ToolResult

HookName = Literal[
    "before_agent_start",
    "before_turn",
    "before_tool_call",
    "after_tool_call",
    "after_turn",
    "before_tree_navigation",
]

BEFORE_AGENT_START: HookName = "before_agent_start"
BEFORE_TURN: HookName = "before_turn"
BEFORE_TOOL_CALL: HookName = "before_tool_call"
AFTER_TOOL_CALL: HookName = "after_tool_call"
AFTER_TURN: HookName = "after_turn"
BEFORE_TREE_NAVIGATION: HookName = "before_tree_navigation"

HOOK_NAMES: tuple[HookName, ...] = (
    BEFORE_AGENT_START,
    BEFORE_TURN,
    BEFORE_TOOL_CALL,
    AFTER_TOOL_CALL,
    AFTER_TURN,
    BEFORE_TREE_NAVIGATION,
)


def _safe_copy(value: Any) -> Any:
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


@dataclass(frozen=True)
class BeforeAgentStartContext:
    prompt: str
    state: AgentState


@dataclass(frozen=True)
class BeforeAgentStartResult:
    """Optional hook result for ``before_agent_start``.

    ``prompt`` replaces the current prompt, ``inject_context`` is appended to
    it as extra context, and ``block_reason`` prevents the run from starting.
    """

    prompt: str | None = None
    inject_context: str | None = None
    block_reason: str | None = None


@dataclass(frozen=True)
class BeforeTurnContext:
    turn: int
    step: int
    state: AgentState


@dataclass(frozen=True)
class BeforeTurnResult:
    """Optional hook result for ``before_turn``; block_reason skips the turn."""

    block_reason: str | None = None


@dataclass(frozen=True)
class BeforeToolCallContext:
    tool_call: ToolCall
    arguments: dict[str, Any]
    state: AgentState


@dataclass(frozen=True)
class BeforeToolCallResult:
    """Optional hook result for ``before_tool_call``.

    ``arguments`` replaces the arguments passed to the handler; ``block_reason``
    prevents execution and returns an error tool result to the model.
    """

    arguments: dict[str, Any] | None = None
    block_reason: str | None = None


@dataclass(frozen=True)
class AfterToolCallContext:
    tool_call: ToolCall
    result: ToolResult
    duration: float
    state: AgentState


@dataclass(frozen=True)
class AfterToolCallResult:
    """Optional hook result for ``after_tool_call``; fields override the result.

    ``content``/``summary`` change model-facing text; ``ok``/``is_error`` change
    the explicit error status; ``details``/``structured``/``usage``/``progress``
    transform internal and programmatic result data.
    """

    content: str | None = None
    ok: bool | None = None
    summary: str | None = None
    is_error: bool | None = None
    details: dict[str, Any] | None = None
    structured: Any = None
    usage: dict[str, Any] | None = None
    progress: list[dict[str, Any]] | None = None


@dataclass(frozen=True)
class AfterTurnContext:
    turn: int
    step: int
    assistant_message: dict[str, Any] | None
    tool_results: tuple[dict[str, Any], ...]
    state: AgentState


@dataclass(frozen=True)
class AfterTurnResult:
    """Optional hook result for ``after_turn`` to influence continuation."""

    end_run: bool = False
    continue_run: bool = False


@dataclass(frozen=True)
class BeforeTreeNavigationContext:
    """Read-only snapshot of a pending session-tree navigation."""

    manager: Any
    selected_entry_id: str
    destination_entry_id: str
    selected_entry: Any
    destination_entry: Any
    current_leaf_id: str | None
    common_ancestor_id: str | None
    abandoned_entries: tuple[Any, ...]
    is_user_message: bool
    editor_text: str | None
    summarize: bool
    summary_instructions: str | None
    state: AgentState


@dataclass(frozen=True)
class BeforeTreeNavigationResult:
    """Inspect/cancel navigation or customize branch summarization.

    ``cancel`` aborts navigation without changing the active branch. ``summary``
    supplies an extension-authored branch summary (skipping the LLM call);
    ``summary_instructions`` appends guidance to the branch-summary prompt.
    """

    cancel: bool = False
    cancel_reason: str | None = None
    summary: str | None = None
    summary_instructions: str | None = None


HookHandler = Callable[[Any], Any]


class HookRegistry:
    """Ordered hook handlers with chaining and unsubscription.

    Each hook uses an explicit context/result contract. Handlers run in
    registration order; returning ``None`` means no change. The first blocking
    result stops the remaining handlers for that hook.
    """

    def __init__(self) -> None:
        self._handlers: dict[str, list[HookHandler]] = {
            name: [] for name in HOOK_NAMES
        }

    def register(self, hook: HookName, handler: HookHandler) -> Callable[[], None]:
        if hook not in self._handlers:
            raise ValueError(f"Unknown hook: {hook!r}")
        handlers = self._handlers[hook]
        if handler not in handlers:
            handlers.append(handler)

        def unregister() -> None:
            try:
                handlers.remove(handler)
            except ValueError:
                pass

        return unregister

    def unregister(self, hook: HookName, handler: HookHandler) -> None:
        if hook not in self._handlers:
            raise ValueError(f"Unknown hook: {hook!r}")
        try:
            self._handlers[hook].remove(handler)
        except ValueError:
            pass

    def handlers(self, hook: HookName) -> tuple[HookHandler, ...]:
        if hook not in self._handlers:
            raise ValueError(f"Unknown hook: {hook!r}")
        return tuple(self._handlers[hook])

    def clear(self, hook: HookName | None = None) -> None:
        if hook is None:
            for handlers in self._handlers.values():
                handlers.clear()
            return
        if hook not in self._handlers:
            raise ValueError(f"Unknown hook: {hook!r}")
        self._handlers[hook].clear()

    @staticmethod
    def _checked(result: Any, expected: type, hook: str) -> Any:
        if result is not None and not isinstance(result, expected):
            raise TypeError(
                f"{hook} hook must return {expected.__name__} or None, "
                f"got {type(result).__name__}"
            )
        return result

    def run_before_agent_start(
        self, context: BeforeAgentStartContext
    ) -> BeforeAgentStartResult:
        prompt = context.prompt
        injected: list[str] = []
        for handler in tuple(self._handlers[BEFORE_AGENT_START]):
            result = self._checked(
                handler(BeforeAgentStartContext(prompt=prompt, state=context.state)),
                BeforeAgentStartResult,
                BEFORE_AGENT_START,
            )
            if result is None:
                continue
            if result.prompt is not None:
                prompt = result.prompt
            if result.inject_context:
                injected.append(result.inject_context)
            if result.block_reason is not None:
                return BeforeAgentStartResult(
                    prompt=prompt,
                    inject_context="\n\n".join(injected) or None,
                    block_reason=result.block_reason,
                )
        return BeforeAgentStartResult(
            prompt=prompt,
            inject_context="\n\n".join(injected) or None,
        )

    def run_before_turn(self, context: BeforeTurnContext) -> BeforeTurnResult:
        for handler in tuple(self._handlers[BEFORE_TURN]):
            result = self._checked(
                handler(context), BeforeTurnResult, BEFORE_TURN
            )
            if result is not None and result.block_reason is not None:
                return result
        return BeforeTurnResult()

    def run_before_tool_call(
        self, context: BeforeToolCallContext
    ) -> BeforeToolCallResult:
        arguments = dict(context.arguments)
        for handler in tuple(self._handlers[BEFORE_TOOL_CALL]):
            result = self._checked(
                handler(
                    BeforeToolCallContext(
                        tool_call=context.tool_call,
                        arguments=dict(arguments),
                        state=context.state,
                    )
                ),
                BeforeToolCallResult,
                BEFORE_TOOL_CALL,
            )
            if result is None:
                continue
            if result.arguments is not None:
                arguments = dict(result.arguments)
            if result.block_reason is not None:
                return BeforeToolCallResult(
                    arguments=arguments, block_reason=result.block_reason
                )
        return BeforeToolCallResult(arguments=arguments)

    @staticmethod
    def _clone_tool_result(result: ToolResult) -> ToolResult:
        return ToolResult(
            content=result.content,
            ok=result.ok,
            summary=result.summary,
            is_error=result.is_error,
            details=_safe_copy(result.details),
            structured=_safe_copy(result.structured),
            usage=_safe_copy(result.usage),
            duration=result.duration,
            progress=_safe_copy(result.progress),
            parent_call_id=result.parent_call_id,
            depth=result.depth,
        )

    def run_after_tool_call(self, context: AfterToolCallContext) -> ToolResult:
        current = self._clone_tool_result(context.result)
        for handler in tuple(self._handlers[AFTER_TOOL_CALL]):
            result = self._checked(
                handler(
                    AfterToolCallContext(
                        tool_call=context.tool_call,
                        result=current,
                        duration=context.duration,
                        state=context.state,
                    )
                ),
                AfterToolCallResult,
                AFTER_TOOL_CALL,
            )
            if result is None:
                continue
            new_ok = result.ok if result.ok is not None else current.ok
            new_is_error = (
                result.is_error if result.is_error is not None else current.is_error
            )
            if result.ok is not None and result.is_error is None:
                new_is_error = not new_ok
            elif result.is_error is not None and result.ok is None:
                new_ok = not new_is_error
            current = ToolResult(
                content=result.content if result.content is not None else current.content,
                ok=new_ok,
                summary=result.summary if result.summary is not None else current.summary,
                is_error=new_is_error,
                details=(
                    _safe_copy(result.details)
                    if result.details is not None
                    else current.details
                ),
                structured=(
                    _safe_copy(result.structured)
                    if result.structured is not None
                    else current.structured
                ),
                usage=(
                    _safe_copy(result.usage)
                    if result.usage is not None
                    else current.usage
                ),
                duration=current.duration,
                progress=(
                    _safe_copy(result.progress)
                    if result.progress is not None
                    else current.progress
                ),
                parent_call_id=current.parent_call_id,
                depth=current.depth,
            )
        return current

    def run_before_tree_navigation(
        self, context: BeforeTreeNavigationContext
    ) -> BeforeTreeNavigationResult:
        instructions = context.summary_instructions
        summary: str | None = None
        for handler in tuple(self._handlers[BEFORE_TREE_NAVIGATION]):
            result = self._checked(
                handler(
                    BeforeTreeNavigationContext(
                        manager=context.manager,
                        selected_entry_id=context.selected_entry_id,
                        destination_entry_id=context.destination_entry_id,
                        selected_entry=context.selected_entry,
                        destination_entry=context.destination_entry,
                        current_leaf_id=context.current_leaf_id,
                        common_ancestor_id=context.common_ancestor_id,
                        abandoned_entries=context.abandoned_entries,
                        is_user_message=context.is_user_message,
                        editor_text=context.editor_text,
                        summarize=context.summarize,
                        summary_instructions=instructions,
                        state=context.state,
                    )
                ),
                BeforeTreeNavigationResult,
                BEFORE_TREE_NAVIGATION,
            )
            if result is None:
                continue
            if result.summary_instructions is not None:
                instructions = result.summary_instructions
            if result.summary is not None:
                summary = result.summary
            if result.cancel:
                return BeforeTreeNavigationResult(
                    cancel=True,
                    cancel_reason=result.cancel_reason,
                    summary=summary,
                    summary_instructions=instructions,
                )
        return BeforeTreeNavigationResult(
            summary=summary,
            summary_instructions=instructions,
        )

    def run_after_turn(self, context: AfterTurnContext) -> AfterTurnResult:
        end_run = False
        continue_run = False
        for handler in tuple(self._handlers[AFTER_TURN]):
            result = self._checked(handler(context), AfterTurnResult, AFTER_TURN)
            if result is None:
                continue
            end_run = end_run or result.end_run
            continue_run = continue_run or result.continue_run
        return AfterTurnResult(end_run=end_run, continue_run=continue_run)
