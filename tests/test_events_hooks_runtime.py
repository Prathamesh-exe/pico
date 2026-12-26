from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pico_core.core.events import (
    EVENT_NAMES,
    AgentEndEvent,
    AgentStartEvent,
    EventEmitter,
    MessageEndEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    TurnEndEvent,
)
from pico_core.core.hooks import (
    AfterToolCallResult,
    AfterTurnResult,
    BeforeAgentStartResult,
    BeforeToolCallResult,
    BeforeTurnResult,
)
from pico_core.permissions import AutoApprover, PermissionManager
from pico_core.core.runtime import AgentSession, JsonlSessionStore, PendingMessageQueue
from pico_core.core.sinks import EventLoggerSink
from pico_core.tools import Tool, ToolRegistry, ToolResult, build_default_registry
from tests.helpers import (
    FakeProvider,
    FakeUI,
    make_call,
    make_config,
    make_response,
)


def make_session(
    tmp_path: Path,
    responses: list[Any],
    *,
    tools: ToolRegistry | None = None,
    session_store: JsonlSessionStore | None = None,
):
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    provider = FakeProvider(responses)
    ui = FakeUI()
    session = AgentSession(
        config=make_config(),
        workspace=workspace,
        provider=provider,
        tools=tools or build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=ui,
        session_store=session_store,
    )
    return session, provider, ui


def echo_registry(handler_calls: list[dict[str, Any]]) -> ToolRegistry:
    def handler(args: dict[str, Any], _ctx: Any) -> ToolResult:
        handler_calls.append(dict(args))
        return ToolResult(
            content=f"echo:{args['value']}",
            ok=True,
            summary="echoed",
        )

    return ToolRegistry(
        [
            Tool(
                name="echo",
                description="Echo a value.",
                parameters={
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "required": ["value"],
                },
                handler=handler,
            )
        ]
    )


def test_event_emitter_orders_multiple_listeners_and_unsubscribes() -> None:
    emitter = EventEmitter()
    seen: list[tuple[str, str]] = []
    unsub_first = emitter.subscribe(
        "agent_start", lambda event: seen.append(("first", event.prompt))
    )
    unsub_second = emitter.subscribe(
        "agent_start", lambda event: seen.append(("second", event.prompt))
    )
    assert emitter.listener_count("agent_start") == 2

    emitter.emit(AgentStartEvent(prompt="hello"))
    assert seen == [("first", "hello"), ("second", "hello")]

    unsub_first()
    unsub_first()  # idempotent
    emitter.emit(AgentStartEvent(prompt="again"))
    assert seen[-1] == ("second", "again")
    assert emitter.listener_count("agent_start") == 1

    unsub_second()
    emitter.emit(AgentStartEvent(prompt="ignored"))
    assert seen == [("first", "hello"), ("second", "hello"), ("second", "again")]
    with pytest.raises(ValueError):
        emitter.subscribe("not_an_event", lambda _event: None)  # type: ignore[arg-type]


def test_loop_event_order_and_state_transitions(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "a.txt").write_text("A\n", encoding="utf-8")
    session, provider, _ui = make_session(
        tmp_path,
        [
            make_response(
                "",
                reasoning="thinking",
                tool_calls=[make_call("read_file", {"path": "a.txt"}, call_id="call_read")],
                usage={"prompt_tokens": 5, "completion_tokens": 2},
            ),
            make_response(
                "Done",
                usage={"prompt_tokens": 7, "completion_tokens": 3},
            ),
        ],
    )

    events: list[Any] = []
    state_seen: list[dict[str, Any]] = []

    def listener(event: Any) -> None:
        events.append(event)
        state_seen.append(session.state.snapshot())

    for name in EVENT_NAMES:
        session.subscribe(name, listener)

    result = session.run_turn("Read a.txt")

    assert [event.type for event in events] == [
        "agent_start",
        "turn_start",
        "message_start",
        "message_end",
        "message_start",
        "message_update",
        "message_end",
        "tool_execution_start",
        "tool_execution_end",
        "message_start",
        "message_end",
        "turn_end",
        "turn_start",
        "message_start",
        "message_update",
        "message_end",
        "turn_end",
        "agent_end",
    ]
    assert result.stop_reason == "complete"
    assert result.steps == 2
    assert result.content == "Done"
    assert result.prompt_tokens == 12
    assert result.completion_tokens == 5

    by_type = {event.type: snapshot for event, snapshot in zip(events, state_seen)}
    assert by_type["agent_start"]["is_running"] is True
    assert by_type["agent_start"]["status"] == "running"
    assert by_type["tool_execution_start"]["pending_tool_calls"] == ["call_read"]
    assert by_type["tool_execution_start"]["status"] == "tool"
    assert by_type["tool_execution_end"]["pending_tool_calls"] == []
    assert by_type["tool_execution_end"]["status"] == "running"
    assert by_type["agent_end"]["is_running"] is False
    assert by_type["agent_end"]["is_streaming"] is False
    assert by_type["agent_end"]["status"] == "complete"
    assert by_type["agent_end"]["current_turn"] is None
    assert by_type["agent_end"]["turn_count"] == 2

    assistant_start = next(
        snapshot
        for event, snapshot in zip(events, state_seen)
        if event.type == "message_start" and event.role == "assistant"
    )
    assert assistant_start["is_streaming"] is True
    assert assistant_start["status"] == "streaming"
    assert assistant_start["streaming_message"]["role"] == "assistant"

    reasoning_update = next(
        snapshot
        for event, snapshot in zip(events, state_seen)
        if event.type == "message_update"
    )
    assert reasoning_update["streaming_message"]["reasoning_content"] == "thinking"

    assert session.state.prompt_tokens == 12
    assert session.state.completion_tokens == 5
    assert [message["role"] for message in session.state.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert session.state.messages is session.context.history
    assert len(provider.calls) == 2


def test_event_logger_sink_is_an_independent_observer(tmp_path: Path) -> None:
    session, _provider, _ui = make_session(tmp_path, [make_response("Hello")])
    log_path = tmp_path / "events.jsonl"
    detach = session.add_sink(EventLoggerSink(log_path))

    result = session.run_turn("Hi")
    detach()

    assert result.stop_reason == "complete"
    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [record["type"] for record in records] == [
        "agent_start",
        "turn_start",
        "message_start",
        "message_end",
        "message_start",
        "message_update",
        "message_end",
        "turn_end",
        "agent_end",
    ]
    assert records[0]["prompt"] == "Hi"
    assert records[-1]["stop_reason"] == "complete"


def test_before_agent_start_hooks_chain_modify_prompt_and_inject_context(
    tmp_path: Path,
) -> None:
    session, provider, _ui = make_session(tmp_path, [make_response("Done")])
    calls: list[tuple[str, str]] = []

    def first(ctx: Any) -> BeforeAgentStartResult:
        calls.append(("first", ctx.prompt))
        return BeforeAgentStartResult(
            prompt=ctx.prompt + " [edited]",
            inject_context="Extra context A",
        )

    def second(ctx: Any) -> BeforeAgentStartResult:
        calls.append(("second", ctx.prompt))
        return BeforeAgentStartResult(inject_context="Extra context B")

    unsub_first = session.register_hook("before_agent_start", first)
    session.register_hook("before_agent_start", second)
    result = session.run_turn("Fix bug")

    assert result.stop_reason == "complete"
    assert calls == [("first", "Fix bug"), ("second", "Fix bug [edited]")]
    user_prompt = provider.calls[0]["messages"][1]["content"]
    assert user_prompt == "Fix bug [edited]\n\nExtra context A\n\nExtra context B"

    unsub_first()
    session2, provider2, _ = make_session(tmp_path / "second", [make_response("Done")])
    seen: list[str] = []
    session2.register_hook(
        "before_agent_start",
        lambda ctx: (seen.append(ctx.prompt), BeforeAgentStartResult(inject_context="Only B"))[1],
    )
    result2 = session2.run_turn("Plain")
    assert result2.stop_reason == "complete"
    assert seen == ["Plain"]
    assert provider2.calls[0]["messages"][1]["content"] == "Plain\n\nOnly B"


def test_before_agent_start_hook_can_block_run_and_skip_events(tmp_path: Path) -> None:
    session, provider, _ui = make_session(tmp_path, [make_response("never")])
    events: list[str] = []
    for name in EVENT_NAMES:
        session.subscribe(name, lambda event: events.append(event.type))
    second_called: list[str] = []
    session.register_hook(
        "before_agent_start",
        lambda _ctx: BeforeAgentStartResult(block_reason="blocked by policy"),
    )
    session.register_hook(
        "before_agent_start",
        lambda ctx: (second_called.append(ctx.prompt), None)[1],
    )

    result = session.run_turn("Do work")

    assert result.stop_reason == "blocked"
    assert result.content == "blocked by policy"
    assert provider.calls == []
    assert events == []
    assert second_called == []
    assert session.state.status == "blocked"
    assert session.state.stop_reason == "blocked"
    assert session.state.error_message == "blocked by policy"
    assert session.state.messages == []


def test_before_turn_hook_can_block_turn(tmp_path: Path) -> None:
    session, provider, _ui = make_session(tmp_path, [make_response("never")])
    events: list[str] = []
    for name in EVENT_NAMES:
        session.subscribe(name, lambda event: events.append(event.type))
    session.register_hook(
        "before_turn",
        lambda _ctx: BeforeTurnResult(block_reason="stop before request"),
    )

    result = session.run_turn("Hi")

    assert result.stop_reason == "blocked"
    assert result.content == "stop before request"
    assert provider.calls == []
    assert events == [
        "agent_start",
        "turn_start",
        "message_start",
        "message_end",
        "turn_end",
        "agent_end",
    ]
    assert session.state.status == "blocked"
    assert session.state.error_message == "stop before request"


def test_before_tool_call_hooks_chain_modify_arguments(tmp_path: Path) -> None:
    handler_calls: list[dict[str, Any]] = []
    registry = echo_registry(handler_calls)
    session, provider, ui = make_session(
        tmp_path,
        [
            make_response(
                "",
                tool_calls=[make_call("echo", {"value": "start"}, call_id="call_echo")],
            ),
            make_response("Done"),
        ],
        tools=registry,
    )

    seen_contexts: list[tuple[str, dict[str, Any]]] = []

    def first(ctx: Any) -> BeforeToolCallResult:
        seen_contexts.append(("first", dict(ctx.arguments)))
        return BeforeToolCallResult(arguments={**ctx.arguments, "value": ctx.arguments["value"] + "-1"})

    def second(ctx: Any) -> BeforeToolCallResult:
        seen_contexts.append(("second", dict(ctx.arguments)))
        return BeforeToolCallResult(arguments={**ctx.arguments, "value": ctx.arguments["value"] + "-2"})

    session.register_hook("before_tool_call", first)
    session.register_hook("before_tool_call", second)
    result = session.run_turn("Run echo")

    assert result.stop_reason == "complete"
    assert seen_contexts == [
        ("first", {"value": "start"}),
        ("second", {"value": "start-1"}),
    ]
    assert handler_calls == [{"value": "start-1-2"}]
    second_request_messages = provider.calls[1]["messages"]
    assert second_request_messages[-1]["role"] == "tool"
    assert second_request_messages[-1]["content"] == "echo:start-1-2"
    assert ui.tool_ends[0][1] is True
    assert ui.tool_ends[0][2] == "echoed"


def test_before_tool_call_hook_can_block_without_executing_tool(tmp_path: Path) -> None:
    handler_calls: list[dict[str, Any]] = []
    registry = echo_registry(handler_calls)
    session, provider, ui = make_session(
        tmp_path,
        [
            make_response(
                "",
                tool_calls=[make_call("echo", {"value": "x"}, call_id="call_echo")],
            ),
            make_response("Done"),
        ],
        tools=registry,
    )
    tool_events: list[Any] = []
    session.subscribe("tool_execution_start", tool_events.append)
    session.subscribe("tool_execution_end", tool_events.append)
    later_hook_calls: list[str] = []
    after_hook_calls: list[str] = []
    session.register_hook(
        "before_tool_call",
        lambda _ctx: BeforeToolCallResult(block_reason="policy says no"),
    )
    session.register_hook(
        "before_tool_call",
        lambda _ctx: (later_hook_calls.append("ran"), None)[1],
    )
    session.register_hook(
        "after_tool_call",
        lambda _ctx: (after_hook_calls.append("ran"), None)[1],
    )

    result = session.run_turn("Run echo")

    assert result.stop_reason == "complete"
    assert handler_calls == []
    assert later_hook_calls == []
    assert after_hook_calls == []
    assert [type(event) for event in tool_events] == [
        ToolExecutionStartEvent,
        ToolExecutionEndEvent,
    ]
    assert tool_events[1].ok is False
    assert tool_events[1].summary == "blocked by hook"
    assert "blocked by a hook: policy says no" in provider.calls[1]["messages"][-1]["content"]
    assert ui.tool_ends[0][1:] == (False, "blocked by hook", ui.tool_ends[0][3])


def test_after_tool_call_hooks_chain_result_modifications(tmp_path: Path) -> None:
    handler_calls: list[dict[str, Any]] = []
    registry = echo_registry(handler_calls)
    session, provider, ui = make_session(
        tmp_path,
        [
            make_response(
                "",
                tool_calls=[make_call("echo", {"value": "x"}, call_id="call_echo")],
            ),
            make_response("Done"),
        ],
        tools=registry,
    )
    seen: list[tuple[str, bool, str]] = []

    def first(ctx: Any) -> AfterToolCallResult:
        seen.append(("first", ctx.result.ok, ctx.result.content))
        return AfterToolCallResult(content=ctx.result.content + " [h1]", summary="h1")

    def second(ctx: Any) -> AfterToolCallResult:
        seen.append(("second", ctx.result.ok, ctx.result.content))
        return AfterToolCallResult(
            content=ctx.result.content + " [h2]",
            ok=False,
            summary=ctx.result.summary + "|h2",
        )

    session.register_hook("after_tool_call", first)
    session.register_hook("after_tool_call", second)
    result = session.run_turn("Run echo")

    assert result.stop_reason == "complete"
    assert seen == [
        ("first", True, "echo:x"),
        ("second", True, "echo:x [h1]"),
    ]
    tool_message = provider.calls[1]["messages"][-1]
    assert tool_message["content"] == "echo:x [h1] [h2]"
    assert ui.tool_ends[0][1:] == (False, "h1|h2", ui.tool_ends[0][3])


def test_after_turn_hook_can_continue_and_end_runs(tmp_path: Path) -> None:
    session, provider, _ui = make_session(
        tmp_path,
        [make_response("First"), make_response("Second")],
    )
    turns: list[int] = []

    def continue_once(ctx: Any) -> AfterTurnResult | None:
        turns.append(ctx.turn)
        if ctx.turn == 1:
            return AfterTurnResult(continue_run=True)
        return None

    session.register_hook("after_turn", continue_once)
    result = session.run_turn("Go")

    assert result.stop_reason == "complete"
    assert result.steps == 2
    assert result.content == "Second"
    assert turns == [1, 2]
    assert len(provider.calls) == 2
    roles = [message["role"] for message in provider.calls[1]["messages"]]
    assert roles == ["system", "user", "assistant"]

    end_handler_calls: list[dict[str, Any]] = []
    end_session, end_provider, _ = make_session(
        tmp_path / "end",
        [
            make_response(
                "",
                tool_calls=[make_call("echo", {"value": "x"}, call_id="call_echo")],
            ),
            make_response("never"),
        ],
        tools=echo_registry(end_handler_calls),
    )
    end_session.register_hook(
        "after_turn",
        lambda _ctx: AfterTurnResult(end_run=True),
    )
    end_result = end_session.run_turn("Run once")

    assert end_result.stop_reason == "complete"
    assert end_result.steps == 1
    assert end_handler_calls == [{"value": "x"}]
    assert len(end_provider.calls) == 1
    assert [message["role"] for message in end_session.context.history] == [
        "user",
        "assistant",
        "tool",
    ]


def test_steering_and_follow_up_queues(tmp_path: Path) -> None:
    queue = PendingMessageQueue()
    assert queue.mode == "one-at-a-time"
    queue.enqueue("first")
    queue.enqueue("second")
    assert queue.peek() == ["first"]
    assert queue.drain() == ["first"]
    assert len(queue) == 1
    queue.mode = "all"
    assert queue.drain() == ["second"]
    assert queue.drain() == []
    with pytest.raises(ValueError):
        queue.mode = "invalid"

    steering_handler_calls: list[dict[str, Any]] = []
    steering_session, steering_provider, _ = make_session(
        tmp_path / "steering",
        [
            make_response(
                "",
                tool_calls=[make_call("echo", {"value": "x"}, call_id="call_echo")],
            ),
            make_response("Done after steering"),
        ],
        tools=echo_registry(steering_handler_calls),
    )

    def steer_on_tool_end(event: Any) -> None:
        if isinstance(event, ToolExecutionEndEvent):
            steering_session.steer("Also check the README")

    steering_session.subscribe("tool_execution_end", steer_on_tool_end)
    steering_result = steering_session.run_turn("Read a.txt")

    assert steering_result.stop_reason == "complete"
    assert steering_result.steps == 2
    assert steering_result.content == "Done after steering"
    assert steering_handler_calls == [{"value": "x"}]
    assert len(steering_provider.calls) == 2
    assert steering_provider.calls[1]["messages"][-1]["content"] == "Also check the README"
    assert [message["role"] for message in steering_session.context.history] == [
        "user",
        "assistant",
        "tool",
        "user",
        "assistant",
    ]

    follow_session, follow_provider, _ = make_session(
        tmp_path / "follow",
        [make_response("First"), make_response("Second after follow-up")],
    )
    follow_requests: list[int] = []

    def follow_on_turn_end(event: Any) -> None:
        if isinstance(event, TurnEndEvent):
            follow_requests.append(event.turn)
            if event.turn == 1:
                follow_session.follow_up("Now do the follow-up")

    follow_session.subscribe("turn_end", follow_on_turn_end)
    follow_result = follow_session.run_turn("Start")

    assert follow_result.stop_reason == "complete"
    assert follow_result.steps == 2
    assert follow_result.content == "Second after follow-up"
    assert follow_requests == [1, 2]
    assert follow_provider.calls[1]["messages"][-1]["content"] == "Now do the follow-up"
    assert [message["role"] for message in follow_session.context.history] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


def test_plan_tool_emits_tool_execution_update_event(tmp_path: Path) -> None:
    session, _provider, ui = make_session(
        tmp_path,
        [
            make_response(
                "",
                tool_calls=[
                    make_call(
                        "update_plan",
                        {
                            "todos": [
                                {"content": "Inspect files", "status": "in_progress"},
                                {"content": "Fix tests", "status": "pending"},
                            ]
                        },
                        call_id="call_plan",
                    )
                ],
            ),
            make_response("Done"),
        ],
    )
    updates: list[ToolExecutionUpdateEvent] = []
    session.subscribe(
        "tool_execution_update",
        lambda event: updates.append(event)
        if isinstance(event, ToolExecutionUpdateEvent)
        else None,
    )

    result = session.run_turn("Plan it")

    assert result.stop_reason == "complete"
    assert len(updates) == 1
    assert updates[0].tool_name == "update_plan"
    assert updates[0].update["type"] == "todos_updated"
    assert ui.todos == [
        [("Inspect files", "in_progress"), ("Fix tests", "pending")]
    ]


def test_jsonl_session_store_persists_and_restores_messages(tmp_path: Path) -> None:
    store_path = tmp_path / "session.jsonl"
    store = JsonlSessionStore(store_path)
    session, _provider, _ui = make_session(
        tmp_path / "first",
        [make_response("Hello")],
        session_store=store,
    )
    result = session.run_turn("Hi")
    assert result.stop_reason == "complete"
    assert store.load_messages() == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello", "reasoning_content": ""},
    ]

    restored_session, restored_provider, _ = make_session(
        tmp_path / "restored",
        [make_response("Continued")],
        session_store=store,
    )
    restored = restored_session.restore_session()
    assert restored == store.load_messages()
    assert restored_session.state.messages == restored
    continued = restored_session.run_turn("Next")
    assert continued.stop_reason == "complete"
    assert [message["role"] for message in restored_provider.calls[0]["messages"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]


def test_runtime_routes_retries_through_events_and_preserves_callback(
    tmp_path: Path,
) -> None:
    from pico_core.core.events import RetryEvent

    class RetryingProvider(FakeProvider):
        def __init__(self, responses: list[Any]) -> None:
            super().__init__(responses)
            self.on_retry: Any = None
            self.retried = False

        def stream_chat(self, messages, tools, *, on_text=None, on_reasoning=None):
            if not self.retried and self.on_retry is not None:
                self.retried = True
                self.on_retry(1, 2, 0.0, "temporary busy")
            return super().stream_chat(
                messages, tools, on_text=on_text, on_reasoning=on_reasoning
            )

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = RetryingProvider([make_response("Recovered")])
    forwarded: list[tuple[int, int, float, str]] = []
    provider.on_retry = lambda *args: forwarded.append(args)
    ui = FakeUI()
    session = AgentSession(
        config=make_config(),
        workspace=workspace,
        provider=provider,
        tools=build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=ui,
    )
    retry_events: list[RetryEvent] = []
    session.subscribe(
        "retry",
        lambda event: retry_events.append(event)
        if isinstance(event, RetryEvent)
        else None,
    )

    result = session.run_turn("Hi")

    assert result.stop_reason == "complete"
    assert forwarded == [(1, 2, 0.0, "temporary busy")]
    assert len(retry_events) == 1
    assert retry_events[0].attempt == 1
    assert retry_events[0].retries_total == 2
    assert retry_events[0].reason == "temporary busy"
    assert session.state.retry_count == 1
    assert session.state.last_retry == {
        "attempt": 1,
        "retries_total": 2,
        "delay": 0.0,
        "reason": "temporary busy",
    }


def test_llm_error_updates_state_and_ends_run_without_summary(tmp_path: Path) -> None:
    from pico_core.errors import LLMError

    error = LLMError("Model request failed (HTTP 401)", status_code=401, hint="Check key")
    session, provider, ui = make_session(tmp_path, [error])
    end_events: list[AgentEndEvent] = []
    session.subscribe(
        "agent_end",
        lambda event: end_events.append(event)
        if isinstance(event, AgentEndEvent)
        else None,
    )

    with pytest.raises(LLMError):
        session.run_turn("Hi")

    assert len(provider.calls) == 1
    assert ui.summaries == []
    assert session.state.status == "error"
    assert session.state.stop_reason == "error"
    assert session.state.error_message == str(error)
    assert session.state.is_running is False
    assert session.state.is_streaming is False
    assert session.state.pending_tool_calls == set()
    assert session.state.current_turn is None
    assert session.context.history == [{"role": "user", "content": "Hi"}]
    assert len(end_events) == 1
    assert end_events[0].stop_reason == "error"
    assert end_events[0].emit_summary is False
    assert end_events[0].error == str(error)
    assert end_events[0].messages[0] == {"role": "user", "content": "Hi"}
    # User and (failed) assistant message events closed the UI stream.
    assert isinstance(end_events[0], AgentEndEvent)
    assert not any(isinstance(event, AgentEndEvent) and event.emit_summary for event in end_events)
    assert ("stream_end",) in ui.events
