"""Minimal agent loop: model requests, response processing, tools, repeat."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, cast

from ..config import Config
from ..sessions.context import ContextManager
from ..telemetry import get_telemetry
from .events import (
    AgentEndEvent,
    AgentEvent,
    AgentStartEvent,
    MessageEndEvent,
    MessageStartEvent,
    MessageUpdateEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    TurnEndEvent,
    TurnStartEvent,
)
from .hooks import (
    AfterTurnResult,
    BeforeToolCallResult,
    BeforeTurnResult,
)
from ..providers.llm import LLMProvider, ToolCall
from ..tools import (
    ToolPipeline,
    ToolPipelineCallbacks,
    ToolRegistry,
    ToolResult,
)
from ..tools.base import ToolContext


@dataclass
class TurnResult:
    """Outcome of one user-facing run (one ``run_turn`` call)."""

    stop_reason: str = "complete"  # complete | max_steps | cancelled | blocked
    steps: int = 0
    content: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed: float = 0.0


def _usage_int(usage: Any, *keys: str) -> int:
    if not isinstance(usage, dict):
        return 0
    for key in keys:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0


def _no_events(_event: AgentEvent) -> None:
    return None


def _no_before_turn(_turn: int, _step: int) -> BeforeTurnResult:
    return BeforeTurnResult()


def _no_after_turn(
    _turn: int,
    _step: int,
    _assistant_message: dict[str, Any] | None,
    _tool_results: tuple[dict[str, Any], ...],
) -> AfterTurnResult:
    return AfterTurnResult()


def _no_before_tool_call(
    _tool_call: ToolCall, arguments: dict[str, Any]
) -> BeforeToolCallResult:
    return BeforeToolCallResult(arguments=arguments)


def _pass_through_tool_result(
    _tool_call: ToolCall, result: ToolResult, _duration: float
) -> ToolResult:
    return result


def _no_messages() -> list[str]:
    return []


@dataclass
class AgentLoopCallbacks:
    """Runtime-provided boundaries around the minimal loop."""

    publish: Callable[[AgentEvent], None] = _no_events
    before_turn: Callable[[int, int], BeforeTurnResult] = _no_before_turn
    after_turn: Callable[
        [int, int, dict[str, Any] | None, tuple[dict[str, Any], ...]],
        AfterTurnResult,
    ] = _no_after_turn
    before_tool_call: Callable[[ToolCall, dict[str, Any]], BeforeToolCallResult] = (
        _no_before_tool_call
    )
    after_tool_call: Callable[[ToolCall, ToolResult, float], ToolResult] = (
        _pass_through_tool_result
    )
    get_steering_messages: Callable[[], list[str]] = _no_messages
    get_follow_up_messages: Callable[[], list[str]] = _no_messages
    build_request: (
        Callable[[int, int], tuple[list[dict[str, Any]], list[dict[str, Any]]]] | None
    ) = None


class AgentLoop:
    """The complete loop: request, process response, run tools, continue."""

    def __init__(
        self,
        *,
        config: Config,
        context: ContextManager,
        tools: ToolRegistry,
        tool_ctx: ToolContext,
        plan_mode: bool = False,
        callbacks: AgentLoopCallbacks | None = None,
        active_tools: set[str] | None = None,
    ) -> None:
        self.config = config
        self.context = context
        self.tools = tools
        self.tool_ctx = tool_ctx
        self.plan_mode = bool(plan_mode)
        self.callbacks = callbacks or AgentLoopCallbacks()
        self.active_tools = active_tools
        self.tool_pipeline = ToolPipeline(
            self.tools,
            self.tool_ctx,
            callbacks=ToolPipelineCallbacks(
                publish=self.callbacks.publish,
                before_tool_call=self.callbacks.before_tool_call,
                after_tool_call=self.callbacks.after_tool_call,
            ),
            active_tools=active_tools,
        )

    def run(self, prompt: str, provider: LLMProvider) -> TurnResult:
        """Run one prompt to completion, including any tool-calling turns."""
        telemetry = get_telemetry()
        if not getattr(telemetry, "active", False):
            return self._run_inner(prompt, provider)
        with telemetry.observation(
            "agent.loop",
            as_type="agent",
            input={"prompt": prompt},
            metadata={
                "plan_mode": self.plan_mode,
                "max_steps": self.config.max_steps,
                "provider": getattr(self.config, "provider", None),
                "model": getattr(self.config, "model", None),
            },
        ) as observation:
            result = self._run_inner(prompt, provider)
            warning = result.stop_reason in {"cancelled", "blocked", "max_steps"}
            observation.update(
                output={
                    "content": result.content,
                    "stop_reason": result.stop_reason,
                },
                metadata={
                    "steps": result.steps,
                    "iterations": result.steps,
                    "llm_requests": result.steps,
                    "stop_reason": result.stop_reason,
                    "elapsed_ms": round(result.elapsed * 1000, 2),
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "cancelled": result.stop_reason == "cancelled",
                },
                level="WARNING" if warning else None,
                status_message=result.stop_reason if warning else None,
            )
            return result

    def _run_inner(self, prompt: str, provider: LLMProvider) -> TurnResult:
        started = time.monotonic()
        prompt_tokens = 0
        completion_tokens = 0
        steps = 0
        final_text = ""
        stop_reason = "complete"
        new_messages: list[dict[str, Any]] = []
        pending: list[str] = [prompt]
        initial_steering = self.callbacks.get_steering_messages()
        if initial_steering:
            pending.extend(initial_steering)

        turn_active = False
        stream_active = False
        partial: dict[str, Any] | None = None

        self.callbacks.publish(AgentStartEvent(prompt=prompt))

        try:
            while True:
                if steps >= self.config.max_steps:
                    stop_reason = "max_steps"
                    break

                steps += 1
                turn = steps
                self.callbacks.publish(TurnStartEvent(turn=turn, step=steps))
                turn_active = True

                for text in pending:
                    message = {"role": "user", "content": text}
                    self.context.add_user(text)
                    new_messages.append(dict(message))
                    self.callbacks.publish(
                        MessageStartEvent(message=dict(message), step=steps)
                    )
                    self.callbacks.publish(
                        MessageEndEvent(message=dict(message), step=steps)
                    )
                pending = []

                before_turn = self.callbacks.before_turn(turn, steps)
                if before_turn.block_reason is not None:
                    stop_reason = "blocked"
                    final_text = before_turn.block_reason
                    self.callbacks.publish(
                        TurnEndEvent(
                            turn=turn,
                            step=steps,
                            assistant_message=None,
                            tool_results=(),
                            stop_reason="blocked",
                        )
                    )
                    turn_active = False
                    break

                if self.callbacks.build_request is not None:
                    messages, tool_specs = self.callbacks.build_request(turn, steps)
                else:
                    messages = self.context.build_messages()
                    try:
                        tool_specs = self.tools.specs(
                            plan_mode=self.plan_mode, active_tools=self.active_tools
                        )
                    except TypeError:
                        tool_specs = self.tools.specs(plan_mode=self.plan_mode)
                partial = {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "",
                }
                self.callbacks.publish(
                    MessageStartEvent(message=dict(partial), step=steps)
                )
                stream_active = True

                def on_text(delta: str) -> None:
                    nonlocal partial
                    if partial is None:
                        partial = {"role": "assistant", "content": "", "reasoning_content": ""}
                    partial["content"] = str(partial.get("content") or "") + delta
                    self.callbacks.publish(
                        MessageUpdateEvent(
                            delta_type="text", delta=delta, step=steps
                        )
                    )

                def on_reasoning(delta: str) -> None:
                    nonlocal partial
                    if partial is None:
                        partial = {"role": "assistant", "content": "", "reasoning_content": ""}
                    partial["reasoning_content"] = (
                        str(partial.get("reasoning_content") or "") + delta
                    )
                    self.callbacks.publish(
                        MessageUpdateEvent(
                            delta_type="reasoning", delta=delta, step=steps
                        )
                    )

                response = provider.stream_chat(
                    messages,
                    tool_specs,
                    on_text=on_text,
                    on_reasoning=on_reasoning,
                )

                prompt_tokens += _usage_int(
                    response.usage, "prompt_tokens", "input_tokens"
                )
                completion_tokens += _usage_int(
                    response.usage, "completion_tokens", "output_tokens"
                )
                assistant_message = self.context.add_assistant(
                    response.content, response.reasoning, response.tool_calls
                )
                assistant_copy = dict(assistant_message)
                new_messages.append(dict(assistant_message))
                self.callbacks.publish(
                    MessageEndEvent(
                        message=assistant_copy,
                        step=steps,
                        finish_reason=response.finish_reason,
                    )
                )
                stream_active = False

                tool_result_messages: list[dict[str, Any]] = []
                tool_cancelled = False
                if response.tool_calls:
                    results = self.tool_pipeline.execute_many(
                        response.tool_calls, step=steps, plan_mode=self.plan_mode
                    )
                    for call, result in zip(response.tool_calls, results):
                        self.context.add_tool_result(call.id, result.content)
                        tool_message = dict(self.context.history[-1])
                        tool_result_messages.append(tool_message)
                        new_messages.append(dict(tool_message))
                        self.callbacks.publish(
                            MessageStartEvent(
                                message=dict(tool_message), step=steps
                            )
                        )
                        self.callbacks.publish(
                            MessageEndEvent(
                                message=dict(tool_message), step=steps
                            )
                        )
                        if result.cancelled:
                            tool_cancelled = True
                    if tool_cancelled:
                        # Every call already has exactly one persisted result;
                        # re-enter the loop's cancellation cleanup path.
                        raise KeyboardInterrupt
                else:
                    final_text = response.content

                decision = self.callbacks.after_turn(
                    turn,
                    steps,
                    assistant_copy,
                    tuple(dict(message) for message in tool_result_messages),
                )
                self.callbacks.publish(
                    TurnEndEvent(
                        turn=turn,
                        step=steps,
                        assistant_message=assistant_copy,
                        tool_results=tuple(
                            dict(message) for message in tool_result_messages
                        ),
                    )
                )
                turn_active = False

                if decision.end_run:
                    stop_reason = "complete"
                    break

                if response.tool_calls:
                    steering = self.callbacks.get_steering_messages()
                    if steering:
                        pending = steering
                        continue
                    if decision.continue_run:
                        continue
                    continue

                steering = self.callbacks.get_steering_messages()
                if steering:
                    pending = steering
                    continue
                if decision.continue_run:
                    continue
                follow_ups = self.callbacks.get_follow_up_messages()
                if follow_ups:
                    pending = follow_ups
                    continue

                stop_reason = "complete"
                break

            elapsed = time.monotonic() - started
            self.callbacks.publish(
                AgentEndEvent(
                    stop_reason=stop_reason,
                    messages=tuple(dict(message) for message in new_messages),
                    steps=steps,
                    elapsed=elapsed,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    error=final_text if stop_reason == "blocked" else None,
                    emit_summary=stop_reason != "blocked",
                )
            )
            return TurnResult(
                stop_reason=stop_reason,
                steps=steps,
                content=final_text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed=elapsed,
            )
        except KeyboardInterrupt:
            if stream_active and partial is not None:
                self.callbacks.publish(
                    MessageEndEvent(
                        message=dict(partial),
                        step=steps,
                        finish_reason="aborted",
                        error="cancelled",
                    )
                )
                stream_active = False
            repaired = self._ensure_tool_results(
                "Cancelled by user before this tool finished.", step=steps
            )
            new_messages.extend(dict(message) for message in repaired)
            if turn_active:
                self.callbacks.publish(
                    TurnEndEvent(
                        turn=steps,
                        step=steps,
                        assistant_message=None,
                        tool_results=(),
                        stop_reason="cancelled",
                    )
                )
                turn_active = False
            elapsed = time.monotonic() - started
            self.callbacks.publish(
                AgentEndEvent(
                    stop_reason="cancelled",
                    messages=tuple(dict(message) for message in new_messages),
                    steps=steps,
                    elapsed=elapsed,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    error="cancelled",
                    emit_summary=True,
                )
            )
            return TurnResult(
                stop_reason="cancelled",
                steps=steps,
                content=final_text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed=elapsed,
            )
        except BaseException as exc:
            if stream_active and partial is not None:
                self.callbacks.publish(
                    MessageEndEvent(
                        message=dict(partial),
                        step=steps,
                        finish_reason="error",
                        error=str(exc),
                    )
                )
                stream_active = False
            if turn_active:
                self.callbacks.publish(
                    TurnEndEvent(
                        turn=steps,
                        step=steps,
                        assistant_message=None,
                        tool_results=(),
                        stop_reason="error",
                    )
                )
                turn_active = False
            elapsed = time.monotonic() - started
            self.callbacks.publish(
                AgentEndEvent(
                    stop_reason="error",
                    messages=tuple(dict(message) for message in new_messages),
                    steps=steps,
                    elapsed=elapsed,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    error=str(exc),
                    emit_summary=False,
                )
            )
            raise

    def _ensure_tool_results(self, content: str, *, step: int = 0) -> list[dict[str, Any]]:
        added: list[dict[str, Any]] = []
        history = self.context.history
        for index in range(len(history) - 1, -1, -1):
            message = history[index]
            if message.get("role") == "user":
                return added
            if message.get("role") != "assistant":
                continue
            raw_calls = message.get("tool_calls")
            if not isinstance(raw_calls, list) or not raw_calls:
                continue
            expected: list[str] = []
            for call in cast(list[object], raw_calls):
                if not isinstance(call, dict):
                    continue
                call_id = cast(dict[str, object], call).get("id")
                if isinstance(call_id, str) and call_id:
                    expected.append(call_id)
            answered: set[str] = set()
            for later in history[index + 1 :]:
                if later.get("role") != "tool":
                    continue
                tool_call_id = later.get("tool_call_id")
                if isinstance(tool_call_id, str):
                    answered.add(tool_call_id)
            for call_id in expected:
                if call_id not in answered:
                    self.context.add_tool_result(call_id, content)
                    synthetic = dict(self.context.history[-1])
                    added.append(synthetic)
                    answered.add(call_id)
                    self.callbacks.publish(
                        MessageStartEvent(message=dict(synthetic), step=step)
                    )
                    self.callbacks.publish(
                        MessageEndEvent(message=dict(synthetic), step=step)
                    )
            return added
        return added
