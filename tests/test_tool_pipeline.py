from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Callable

import pytest

from pico_core.core.events import (
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
)
from pico_core.core.hooks import (
    AfterToolCallResult,
    BeforeToolCallResult,
    HookRegistry,
)
from pico_core.core.hooks import AfterToolCallContext
from pico_core.core.runtime import AgentSession, JsonlSessionStore
from pico_core.core.state import AgentState
from pico_core.errors import ToolError
from pico_core.permissions import AutoApprover, PermissionManager
from pico_core.planner import Plan
from pico_core.providers.llm import ToolCall
from pico_core.sessions.manager import SessionManager
from pico_core.tools import (
    Tool,
    ToolContext,
    ToolPipeline,
    ToolPipelineCallbacks,
    ToolRegistry,
    ToolResult,
    ToolValidationError,
    validate_tool_arguments,
)
from pico_core.tools.pipeline import MAX_NESTED_DEPTH
from tests.helpers import (
    FakeProvider,
    FakeUI,
    ScriptedApprover,
    make_call,
    make_config,
    make_response,
)


def _tool(
    name: str,
    handler: Callable[[dict[str, Any], ToolContext], ToolResult],
    *,
    parameters: dict[str, Any] | None = None,
    exposure: str = "direct",
    mutating: bool = False,
    plan_allowed: bool = True,
    execution_mode: str = "auto",
) -> Tool:
    return Tool(
        name=name,
        description=f"{name} tool",
        parameters=parameters
        if parameters is not None
        else {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "additionalProperties": False,
        },
        handler=handler,
        exposure=exposure,
        mutating=mutating,
        plan_allowed=plan_allowed,
        execution_mode=execution_mode,
    )


def _pipeline(
    tmp_path: Path,
    tools: list[Tool],
    *,
    before: Callable[..., Any] | None = None,
    after: Callable[..., Any] | None = None,
) -> tuple[ToolPipeline, list[Any]]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    ctx = ToolContext(
        workspace=workspace,
        config=make_config(),
        permissions=PermissionManager("auto", AutoApprover()),
        plan=Plan(),
        ui=FakeUI(),
    )
    events: list[Any] = []
    callbacks_kwargs: dict[str, Any] = {"publish": events.append}
    if before is not None:
        callbacks_kwargs["before_tool_call"] = before
    if after is not None:
        callbacks_kwargs["after_tool_call"] = after
    pipeline = ToolPipeline(
        ToolRegistry(tools),
        ctx,
        callbacks=ToolPipelineCallbacks(**callbacks_kwargs),
    )
    return pipeline, events


def _session(
    workspace: Path,
    responses: list[Any],
    tools: ToolRegistry,
    *,
    session_store: JsonlSessionStore | None = None,
    session_manager: SessionManager | None = None,
    ui: Any = None,
) -> tuple[AgentSession, FakeProvider, Any]:
    provider = FakeProvider(responses)
    fake_ui = ui or FakeUI()
    session = AgentSession(
        config=make_config(),
        workspace=workspace,
        provider=provider,
        tools=tools,
        permissions=PermissionManager("auto", AutoApprover()),
        ui=fake_ui,
        session_store=session_store,
        session_manager=session_manager,
    )
    return session, provider, fake_ui


def test_validate_tool_arguments_coerces_safe_scalars_and_rejects_invalid_values() -> None:
    tool = _tool(
        "schema",
        lambda _args, _ctx: ToolResult(content="ok"),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1},
                "mode": {"type": "string", "enum": ["fast", "slow"]},
                "count": {"type": "integer", "minimum": 1, "maximum": 5},
                "ratio": {"type": "number", "minimum": 0, "maximum": 1},
                "dry_run": {"type": "boolean"},
                "tag": {"type": ["string", "null"]},
                "items": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 1,
                    "maxItems": 3,
                },
                "options": {
                    "type": "object",
                    "properties": {"nested": {"type": "integer"}},
                    "required": ["nested"],
                    "additionalProperties": False,
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    )

    original = {
        "path": "a.txt",
        "mode": "fast",
        "count": "3",
        "ratio": "0.5",
        "dry_run": "yes",
        "tag": None,
        "items": ["1", "2"],
        "options": {"nested": "4"},
    }
    normalized = validate_tool_arguments(tool, original)
    assert normalized == {
        "path": "a.txt",
        "mode": "fast",
        "count": 3,
        "ratio": 0.5,
        "dry_run": True,
        "tag": None,
        "items": [1, 2],
        "options": {"nested": 4},
    }
    assert normalized["count"] == 3 and isinstance(normalized["count"], int)
    assert isinstance(normalized["ratio"], float)
    assert normalized["options"]["nested"] == 4
    assert original["count"] == "3" and original["items"] == ["1", "2"]
    assert validate_tool_arguments(tool, {"path": "a", "dry_run": "off"})["dry_run"] is False
    assert validate_tool_arguments(tool, {"path": "a", "count": 2.0})["count"] == 2
    assert "tag" not in validate_tool_arguments(tool, {"path": "a"})

    with pytest.raises(ToolValidationError, match=r"Missing required argument\(s\): path"):
        validate_tool_arguments(tool, {})
    with pytest.raises(ToolValidationError, match=r"Unknown argument\(s\): extra"):
        validate_tool_arguments(tool, {"path": "a", "extra": 1})
    with pytest.raises(ToolValidationError, match=r"Invalid argument `path`: must be a string, got integer"):
        validate_tool_arguments(tool, {"path": 1})
    with pytest.raises(ToolValidationError, match=r"Invalid argument `count`: must be an integer, got boolean"):
        validate_tool_arguments(tool, {"path": "a", "count": True})
    with pytest.raises(ToolValidationError, match=r"Invalid argument `count`: must be an integer, got number"):
        validate_tool_arguments(tool, {"path": "a", "count": 1.5})
    with pytest.raises(ToolValidationError, match=r"Invalid argument `count`: must be >= 1"):
        validate_tool_arguments(tool, {"path": "a", "count": "0"})
    with pytest.raises(ToolValidationError, match=r"Invalid argument `count`: must be <= 5"):
        validate_tool_arguments(tool, {"path": "a", "count": "6"})
    with pytest.raises(ToolValidationError, match=r"Invalid argument `mode`: must be one of: fast, slow"):
        validate_tool_arguments(tool, {"path": "a", "mode": "turbo"})
    with pytest.raises(ToolValidationError, match=r"Invalid argument `ratio`: must be <= 1"):
        validate_tool_arguments(tool, {"path": "a", "ratio": "1.5"})
    with pytest.raises(ToolValidationError, match=r"Invalid argument `tag`: must be a string or null, got integer"):
        validate_tool_arguments(tool, {"path": "a", "tag": 5})
    with pytest.raises(ToolValidationError, match=r"Invalid argument `items`: must contain at least 1 item"):
        validate_tool_arguments(tool, {"path": "a", "items": []})
    with pytest.raises(ToolValidationError, match=r"Invalid argument `items\[1\]`: must be an integer, got string"):
        validate_tool_arguments(tool, {"path": "a", "items": ["1", "x"]})
    with pytest.raises(ToolValidationError, match=r"Invalid argument `options.nested`: must be an integer, got string"):
        validate_tool_arguments(tool, {"path": "a", "options": {"nested": "x"}})
    with pytest.raises(ToolValidationError, match=r"Unknown argument\(s\) at options: extra"):
        validate_tool_arguments(tool, {"path": "a", "options": {"nested": 1, "extra": 2}})
    with pytest.raises(ToolValidationError, match=r"Arguments must be a JSON object"):
        validate_tool_arguments(tool, ["a"])
    with pytest.raises(ToolValidationError, match=r"must be an integer, got string"):
        validate_tool_arguments(tool, {"path": "a", "count": "3"}, coerce=False)


def test_registry_exposure_levels_and_dynamic_loadout_without_rebuilding() -> None:
    calls: list[str] = []
    registry = ToolRegistry(
        [
            _tool("direct_tool", lambda _a, _c: ToolResult(content="d")),
            _tool("deferred_tool", lambda _a, _c: ToolResult(content="f"), exposure="deferred"),
            _tool("internal_tool", lambda _a, _c: ToolResult(content="i"), exposure="internal"),
            _tool("hidden_tool", lambda _a, _c: ToolResult(content="h"), exposure="hidden"),
        ]
    )
    assert registry.names() == ["direct_tool"]
    assert [item.name for item in registry.declarations()] == ["direct_tool"]
    assert registry.is_exposed("internal_tool") is False
    assert registry.is_exposed("hidden_tool") is False
    assert registry.invocable("direct_tool") is True
    assert registry.invocable("direct_tool", internal=True) is True
    assert registry.invocable("internal_tool") is False
    assert registry.invocable("internal_tool", internal=True) is True
    assert registry.invocable("hidden_tool") is False
    assert registry.invocable("hidden_tool", internal=True) is False
    assert registry.invocable("deferred_tool") is False
    assert registry.invocable("deferred_tool", internal=True) is False
    assert registry.activate_deferred("deferred_tool") is True
    assert registry.invocable("deferred_tool") is True
    assert registry.invocable("deferred_tool", internal=True) is True
    assert registry.names() == ["direct_tool", "deferred_tool"]

    registry.set_exposure("hidden_tool", "internal")
    assert registry.invocable("hidden_tool") is False
    assert registry.invocable("hidden_tool", internal=True) is True
    assert "hidden_tool" not in registry.names()

    registry.set_exposure("internal_tool", "direct")
    assert "internal_tool" in registry.names()
    registry.set_exposure("direct_tool", "deferred")
    assert "direct_tool" not in registry.names()
    assert registry.activate_deferred("direct_tool") is True
    assert "direct_tool" in registry.names()
    registry.deactivate_deferred("direct_tool")
    assert "direct_tool" not in registry.names()

    registry.set_exposure("hidden_tool", "hidden")
    assert registry.invocable("hidden_tool", internal=True) is False
    assert registry.activate_deferred("hidden_tool") is False
    with pytest.raises(ValueError, match="Unknown tool exposure"):
        registry.set_exposure("direct_tool", "invalid")
    with pytest.raises(KeyError, match="Unknown tool"):
        registry.set_exposure("missing", "direct")
    assert calls == []


def test_tool_execution_mode_defaults_and_validation() -> None:
    read_tool = _tool("reader", lambda _a, _c: ToolResult(content="r"))
    write_tool = _tool(
        "writer", lambda _a, _c: ToolResult(content="w"), mutating=True
    )
    explicit_parallel = _tool(
        "parallel_mutator",
        lambda _a, _c: ToolResult(content="p"),
        mutating=True,
        execution_mode="parallel",
    )
    explicit_sequential = _tool(
        "sequential_reader",
        lambda _a, _c: ToolResult(content="s"),
        execution_mode="sequential",
    )
    assert read_tool.effective_execution_mode == "parallel"
    assert write_tool.effective_execution_mode == "sequential"
    assert explicit_parallel.effective_execution_mode == "parallel"
    assert explicit_sequential.effective_execution_mode == "sequential"
    with pytest.raises(ValueError, match="Unknown tool execution_mode"):
        _tool("bad", lambda _a, _c: ToolResult(content="x"), execution_mode="sometimes")


def test_pipeline_lifecycle_events_metadata_progress_and_duration(tmp_path: Path) -> None:
    seen_context: list[tuple[int, str | None, bool]] = []

    def handler(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        seen_context.append((ctx.depth, ctx.parent_call_id, ctx.call_tool is not None))
        ctx.report_progress({"type": "phase", "step": 1})
        assert ctx.emit_update is not None
        ctx.emit_update({"type": "phase", "step": 2})
        return ToolResult(
            content=f"value:{args['value']}",
            summary="finished",
            details={"internal": True},
            structured={"value": args["value"]},
            usage={"tokens": 7},
            progress=[{"preset": True}],
        )

    pipeline, events = _pipeline(tmp_path, [_tool("echo", handler)])
    call = make_call("echo", {"value": "x"}, call_id="call_echo")
    result = pipeline.execute(call, step=3)

    assert result.content == "value:x"
    assert result.ok is True and result.is_error is False
    assert result.summary == "finished"
    assert result.details == {"internal": True}
    assert result.structured == {"value": "x"}
    assert result.structured_output == {"value": "x"}
    assert result.usage == {"tokens": 7}
    assert result.duration >= 0
    assert result.progress == [
        {"preset": True},
        {"type": "phase", "step": 1},
        {"type": "phase", "step": 2},
    ]
    assert seen_context == [(0, None, True)]

    starts = [event for event in events if isinstance(event, ToolExecutionStartEvent)]
    updates = [event for event in events if isinstance(event, ToolExecutionUpdateEvent)]
    ends = [event for event in events if isinstance(event, ToolExecutionEndEvent)]
    assert len(starts) == 1 and len(updates) == 2 and len(ends) == 1
    assert starts[0].tool_call_id == "call_echo"
    assert starts[0].tool_name == "echo"
    assert starts[0].arguments == {"value": "x"}
    assert starts[0].step == 3 and starts[0].depth == 0
    assert starts[0].execution_mode == "parallel"
    assert [update.update for update in updates] == [
        {"type": "phase", "step": 1},
        {"type": "phase", "step": 2},
    ]
    end = ends[0]
    assert end.tool_call_id == "call_echo"
    assert end.content == "value:x"
    assert end.ok is True and end.is_error is False
    assert end.summary == "finished"
    assert end.details == {"internal": True}
    assert end.structured == {"value": "x"}
    assert end.usage == {"tokens": 7}
    assert end.progress == tuple(result.progress)
    assert end.duration == result.duration
    assert end.step == 3 and end.depth == 0


def test_pipeline_error_normalization_covers_validation_and_runtime_failures(
    tmp_path: Path,
) -> None:
    handler_calls: list[dict[str, Any]] = []

    def record(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        handler_calls.append(dict(args))
        return ToolResult(content="ok", summary="ok")

    strict_schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": False,
    }
    tools = [
        _tool("strict", record, parameters=strict_schema, plan_allowed=False),
        _tool("denied", lambda _a, _c: ToolResult(content="no", ok=False, summary="denied")),
        _tool("tool_error", lambda _a, _c: (_ for _ in ()).throw(ToolError("bad input"))),
        _tool("crash", lambda _a, _c: (_ for _ in ()).throw(RuntimeError("kaboom"))),
        _tool("bad_return", lambda _a, _c: 42),  # type: ignore[arg-type,return-value]
    ]
    pipeline, events = _pipeline(tmp_path, tools)

    def execute(call: ToolCall, **kwargs: Any) -> ToolResult:
        return pipeline.execute(call, step=1, **kwargs)

    unknown = execute(make_call("missing", {}, call_id="c_unknown"))
    assert unknown.ok is False and unknown.is_error is True
    assert unknown.summary == "unknown tool"
    assert "unknown tool 'missing'" in unknown.content
    assert unknown.details["error_type"] == "unknown_tool"

    blocked = execute(make_call("strict", {"path": "a"}, call_id="c_plan"), plan_mode=True)
    assert blocked.ok is False and blocked.is_error is True
    assert blocked.summary == "blocked in plan mode"
    assert "disabled in Plan mode" in blocked.content
    assert blocked.details["error_type"] == "plan_mode_blocked"

    missing = execute(make_call("strict", {}, call_id="c_missing"))
    assert missing.is_error is True and missing.ok is False
    assert missing.summary.startswith("Missing required argument(s): path.")
    assert missing.content.startswith("Error: Missing required argument(s): path.")
    assert missing.details["error_type"] == "invalid_arguments"

    wrong_type = execute(make_call("strict", {"path": 1}, call_id="c_type"))
    assert wrong_type.is_error is True
    assert wrong_type.summary == "Invalid argument `path`: must be a string, got integer."
    assert wrong_type.details["validation_error"] == wrong_type.summary

    extra = execute(make_call("strict", {"path": "a", "bogus": 1}, call_id="c_extra"))
    assert extra.is_error is True and extra.summary.startswith("Unknown argument(s): bogus")

    malformed = execute(
        make_call(
            "strict",
            {},
            call_id="c_json",
            raw="{bad",
            parse_error="Expecting value",
        )
    )
    assert malformed.is_error is True and malformed.summary == "invalid arguments"
    assert "could not parse arguments for strict" in malformed.content
    assert malformed.details["parse_error"] == "Expecting value"

    non_object = ToolCall(id="c_array", name="strict", arguments=["path"])  # type: ignore[arg-type]
    non_object_result = execute(non_object)
    assert non_object_result.is_error is True
    assert non_object_result.summary == "Arguments must be a JSON object."
    assert non_object_result.content == "Error: Arguments must be a JSON object."

    denied = execute(make_call("denied", {}, call_id="c_denied"))
    assert denied.ok is False and denied.is_error is True
    assert denied.content == "no" and denied.summary == "denied"

    tool_error = execute(make_call("tool_error", {}, call_id="c_tool_error"))
    assert tool_error.is_error is True and tool_error.summary == "bad input"
    assert tool_error.content == "Error: bad input"
    assert tool_error.details["error_type"] == "tool_error"

    crash = execute(make_call("crash", {}, call_id="c_crash"))
    assert crash.is_error is True and crash.summary == "tool failed"
    assert crash.content == "Error: RuntimeError: kaboom"
    assert crash.details["error_type"] == "tool_failed"
    assert crash.details["exception_type"] == "RuntimeError"

    bad_return = execute(make_call("bad_return", {}, call_id="c_bad_return"))
    assert bad_return.is_error is True and bad_return.summary == "tool failed"
    assert "invalid result" in bad_return.content
    assert bad_return.details["error_type"] == "invalid_result"

    assert handler_calls == []

    starts = [event for event in events if isinstance(event, ToolExecutionStartEvent)]
    ends = [event for event in events if isinstance(event, ToolExecutionEndEvent)]
    assert len(starts) == len(ends) == 11
    for start in starts:
        matching = [end for end in ends if end.tool_call_id == start.tool_call_id]
        assert len(matching) == 1
    ends_by_id = {end.tool_call_id: end for end in ends}
    assert ends_by_id["c_type"].is_error is True
    assert ends_by_id["c_plan"].is_error is True
    assert ends_by_id["c_denied"].is_error is True
    assert ends_by_id["c_crash"].is_error is True


def test_pipeline_before_and_after_callback_boundaries(tmp_path: Path) -> None:
    seen_args: list[dict[str, Any]] = []
    handler_calls: list[dict[str, Any]] = []
    after_calls: list[str] = []

    def handler(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        handler_calls.append(dict(args))
        return ToolResult(content=f"echo:{args['value']}", summary="echoed")

    schema = {
        "type": "object",
        "properties": {
            "value": {"type": "string"},
            "count": {"type": "integer", "minimum": 1},
        },
        "required": ["value"],
        "additionalProperties": False,
    }

    def before(tool_call: ToolCall, arguments: dict[str, Any]) -> BeforeToolCallResult:
        seen_args.append(dict(arguments))
        if tool_call.id == "c_block":
            return BeforeToolCallResult(block_reason="policy says no")
        if tool_call.id == "c_bad_hook_args":
            return BeforeToolCallResult(arguments={"value": 123})
        if tool_call.id == "c_bad_before":
            raise RuntimeError("hook boom")
        return BeforeToolCallResult(arguments={**arguments, "value": arguments["value"] + "!"})

    def after(tool_call: ToolCall, result: ToolResult, _duration: float) -> ToolResult:
        after_calls.append(tool_call.id)
        if tool_call.id == "c_bad_after":
            raise ValueError("after boom")
        return ToolResult(
            content=result.content + "[after]",
            ok=result.ok,
            summary=result.summary + " [after]",
            details={**result.details, "after": True},
        )

    pipeline, events = _pipeline(
        tmp_path, [_tool("echo", handler, parameters=schema)], before=before, after=after
    )

    modified = pipeline.execute(
        make_call("echo", {"value": "a", "count": "2"}, call_id="c_mod")
    )
    assert seen_args[0] == {"value": "a", "count": 2}
    assert handler_calls == [{"value": "a!", "count": 2}]
    assert modified.ok is True
    assert modified.content == "echo:a![after]"
    assert modified.summary == "echoed [after]"
    assert modified.details == {"after": True}

    blocked = pipeline.execute(make_call("echo", {"value": "a"}, call_id="c_block"))
    assert blocked.ok is False and blocked.is_error is True
    assert blocked.summary == "blocked by hook"
    assert "blocked by a hook: policy says no" in blocked.content
    assert "c_block" not in after_calls

    bad_hook_args = pipeline.execute(
        make_call("echo", {"value": "a"}, call_id="c_bad_hook_args")
    )
    assert bad_hook_args.is_error is True
    assert bad_hook_args.summary == "Invalid argument `value`: must be a string, got integer."
    assert len(handler_calls) == 1
    assert "c_bad_hook_args" not in after_calls

    bad_before = pipeline.execute(
        make_call("echo", {"value": "a"}, call_id="c_bad_before")
    )
    assert bad_before.is_error is True and bad_before.summary == "hook failed"
    assert "before_tool_call hook failed" in bad_before.content
    assert bad_before.details["error_type"] == "hook_error"
    assert bad_before.details["stage"] == "before_tool_call"

    bad_after = pipeline.execute(
        make_call("echo", {"value": "a"}, call_id="c_bad_after")
    )
    assert bad_after.is_error is True and bad_after.summary == "hook failed"
    assert "after_tool_call hook failed" in bad_after.content
    assert bad_after.details["stage"] == "after_tool_call"
    assert "c_bad_after" in after_calls

    assert len([event for event in events if isinstance(event, ToolExecutionStartEvent)]) == 5
    assert len([event for event in events if isinstance(event, ToolExecutionEndEvent)]) == 5


def test_after_tool_call_hooks_transform_metadata_and_error_flags() -> None:
    hooks = HookRegistry()
    hooks.register(
        "after_tool_call",
        lambda ctx: AfterToolCallResult(
            content="redacted",
            ok=False,
            summary="redacted summary",
            details={"stage": "after", "removed": True},
            structured={"safe": True},
            usage={"tokens": 9},
            progress=[{"phase": "post"}],
        ),
    )
    state = AgentState()
    call = make_call("echo", {"value": "x"}, call_id="c1")
    original = ToolResult(
        content="raw",
        summary="raw summary",
        details={"source": "tool"},
        structured={"raw": True},
        usage={"tokens": 2},
        duration=0.25,
        progress=[{"phase": "handler"}],
        parent_call_id="parent",
        depth=2,
    )
    transformed = hooks.run_after_tool_call(
        AfterToolCallContext(tool_call=call, result=original, duration=0.5, state=state)
    )
    assert transformed.content == "redacted"
    assert transformed.ok is False and transformed.is_error is True
    assert transformed.summary == "redacted summary"
    assert transformed.details == {"stage": "after", "removed": True}
    assert transformed.structured == {"safe": True}
    assert transformed.usage == {"tokens": 9}
    assert transformed.progress == [{"phase": "post"}]
    assert transformed.duration == 0.25
    assert transformed.parent_call_id == "parent" and transformed.depth == 2
    assert original.content == "raw" and original.details == {"source": "tool"}

    restore_hooks = HookRegistry()
    restore_hooks.register(
        "after_tool_call",
        lambda ctx: AfterToolCallResult(content="recovered", is_error=False),
    )
    error_original = ToolResult(
        content="Error: failed", ok=False, is_error=True, summary="tool failed"
    )
    restored = restore_hooks.run_after_tool_call(
        AfterToolCallContext(
            tool_call=call, result=error_original, duration=0.1, state=state
        )
    )
    assert restored.ok is True and restored.is_error is False
    assert restored.content == "recovered"
    assert restored.summary == "tool failed"


def test_after_tool_call_session_hook_transforms_persisted_content_and_events(
    tmp_path: Path,
) -> None:
    def handler(_args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        ctx.report_progress({"type": "working"})
        return ToolResult(
            content="raw content",
            summary="raw",
            details={"source": "tool"},
            structured={"raw": True},
            usage={"tokens": 2},
        )

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    ui = FakeUI()
    session, provider, _ = _session(
        workspace,
        [
            make_response(
                "", tool_calls=[make_call("emit", {}, call_id="call_emit")]
            ),
            make_response("Done"),
        ],
        ToolRegistry([_tool("emit", handler, parameters={"type": "object"})]),
        session_store=store,
        ui=ui,
    )
    session.register_hook(
        "after_tool_call",
        lambda ctx: AfterToolCallResult(
            content="redacted",
            summary="redacted summary",
            ok=False,
            details={"source": "hook", "stage": "after"},
            structured={"safe": True},
            usage={"tokens": 9},
            progress=[{"phase": "post"}],
        ),
    )

    result = session.run_turn("Run it")
    assert result.stop_reason == "complete"
    assert result.content == "Done"
    assert provider.calls[1]["messages"][-1]["role"] == "tool"
    assert provider.calls[1]["messages"][-1]["content"] == "redacted"
    messages = store.load_messages()
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert messages[2]["content"] == "redacted"
    assert "details" not in messages[2] and "structured" not in messages[2]
    assert ui.tool_ends[0][0] == "emit"
    assert ui.tool_ends[0][1] is False
    assert ui.tool_ends[0][2] == "redacted summary"

    class ResultUI(FakeUI):
        def __init__(self) -> None:
            super().__init__()
            self.results: list[ToolExecutionEndEvent] = []

        def on_tool_result(self, event: ToolExecutionEndEvent) -> None:
            self.results.append(event)

    end_events: list[ToolExecutionEndEvent] = []
    # Re-run a second turn with the same hook to inspect richer event fields.
    second_workspace = tmp_path / "second"
    second_workspace.mkdir()
    result_ui = ResultUI()
    session2, _provider2, _ = _session(
        second_workspace,
        [
            make_response(
                "", tool_calls=[make_call("emit", {}, call_id="call_emit_2")]
            ),
            make_response("Done"),
        ],
        ToolRegistry([_tool("emit", handler, parameters={"type": "object"})]),
        ui=result_ui,
    )
    session2.register_hook(
        "after_tool_call",
        lambda ctx: AfterToolCallResult(
            content="redacted",
            summary="redacted summary",
            ok=False,
            details={"source": "hook"},
            structured={"safe": True},
            usage={"tokens": 9},
            progress=[{"phase": "post"}],
        ),
    )
    session2.subscribe("tool_execution_end", end_events.append)
    session2.run_turn("Run it")
    assert len(end_events) == 1
    event = end_events[0]
    assert event.content == "redacted"
    assert event.ok is False and event.is_error is True
    assert event.summary == "redacted summary"
    assert event.details == {"source": "hook"}
    assert event.structured == {"safe": True}
    assert event.usage == {"tokens": 9}
    assert event.progress == ({"phase": "post"}, {"type": "working"})
    assert result_ui.results == [event]
    assert result_ui.tool_ends[0][2] == "redacted summary"


def test_pipeline_parallel_batches_respect_sequential_boundaries_and_order(
    tmp_path: Path,
) -> None:
    lock = threading.Lock()
    log: list[tuple[str, str]] = []
    barrier = threading.Barrier(2, timeout=3)
    p2_finished = threading.Event()

    def parallel_handler(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        name = args["name"]
        with lock:
            log.append(("start", name))
        if name in {"p1", "p2"}:
            barrier.wait()
        if name == "p1":
            if not p2_finished.wait(3):
                raise RuntimeError("p2 did not finish first")
            with lock:
                log.append(("end", name))
            return ToolResult(content=f"done:{name}", summary=name)
        with lock:
            log.append(("end", name))
        if name == "p2":
            p2_finished.set()
        return ToolResult(content=f"done:{name}", summary=name)

    def sequential_handler(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        name = args["name"]
        with lock:
            log.append(("start", name))
            log.append(("end", name))
        return ToolResult(content=f"done:{name}", summary=name)

    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    }
    tools = [
        _tool("par", parallel_handler, parameters=schema),
        _tool(
            "seq",
            sequential_handler,
            parameters=schema,
            execution_mode="sequential",
        ),
    ]
    pipeline, events = _pipeline(tmp_path, tools)
    calls = [
        make_call("par", {"name": "p1"}, call_id="c_p1"),
        make_call("par", {"name": "p2"}, call_id="c_p2"),
        make_call("seq", {"name": "s1"}, call_id="c_s1"),
        make_call("par", {"name": "p3"}, call_id="c_p3"),
    ]
    results = pipeline.execute_many(calls, step=4)
    assert [result.content for result in results] == [
        "done:p1",
        "done:p2",
        "done:s1",
        "done:p3",
    ]
    assert all(result.ok for result in results)
    assert {tuple(entry) for entry in log[:2]} == {("start", "p1"), ("start", "p2")}
    assert log[2] == ("end", "p2")
    assert log[3] == ("end", "p1")
    assert log[4:] == [
        ("start", "s1"),
        ("end", "s1"),
        ("start", "p3"),
        ("end", "p3"),
    ]

    starts = [event for event in events if isinstance(event, ToolExecutionStartEvent)]
    ends = [event for event in events if isinstance(event, ToolExecutionEndEvent)]
    assert [(event.tool_name, event.execution_mode) for event in starts] == [
        ("par", "parallel"),
        ("par", "parallel"),
        ("seq", "sequential"),
        ("par", "parallel"),
    ]
    assert [event.tool_call_id for event in ends] == [
        "c_p2",
        "c_p1",
        "c_s1",
        "c_p3",
    ]
    assert all(event.step == 4 for event in starts + ends)
    for call in calls:
        assert len([start for start in starts if start.tool_call_id == call.id]) == 1
        assert len([end for end in ends if end.tool_call_id == call.id]) == 1


def test_pipeline_parallel_failure_does_not_cancel_independent_calls(
    tmp_path: Path,
) -> None:
    ran: list[str] = []

    def fail(_args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        raise RuntimeError("boom")

    def succeed(_args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        ran.append("succeed")
        return ToolResult(content="ok", summary="ok")

    pipeline, events = _pipeline(
        tmp_path,
        [
            _tool("fail", fail, parameters={"type": "object"}),
            _tool("succeed", succeed, parameters={"type": "object"}),
        ],
    )
    results = pipeline.execute_many(
        [
            make_call("fail", {}, call_id="c_fail"),
            make_call("succeed", {}, call_id="c_ok"),
        ]
    )
    assert [result.ok for result in results] == [False, True]
    assert results[0].is_error is True
    assert results[0].content == "Error: RuntimeError: boom"
    assert results[0].summary == "tool failed"
    assert results[1].content == "ok"
    assert ran == ["succeed"]
    ends = [event for event in events if isinstance(event, ToolExecutionEndEvent)]
    assert {event.tool_call_id: event.ok for event in ends} == {
        "c_fail": False,
        "c_ok": True,
    }


def test_pipeline_parallel_cancellation_produces_one_result_per_call(
    tmp_path: Path,
) -> None:
    slow_started = threading.Event()
    release_slow = threading.Event()

    def cancel_handler(_args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        if not slow_started.wait(3):
            raise RuntimeError("slow tool did not start")
        release_slow.set()
        raise KeyboardInterrupt

    def slow_handler(_args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        slow_started.set()
        if not release_slow.wait(3):
            raise RuntimeError("slow tool was not released")
        return ToolResult(content="slow done", summary="slow done")

    pipeline, events = _pipeline(
        tmp_path,
        [
            _tool("cancel", cancel_handler, parameters={"type": "object"}),
            _tool("slow", slow_handler, parameters={"type": "object"}),
        ],
    )
    results = pipeline.execute_many(
        [
            make_call("cancel", {}, call_id="c_cancel"),
            make_call("slow", {}, call_id="c_slow"),
        ]
    )
    assert results[0].cancelled is True
    assert results[0].is_error is True and results[0].ok is False
    assert results[0].summary == "cancelled"
    assert "Cancelled by user" in results[0].content
    assert results[1].ok is True and results[1].content == "slow done"

    starts = [event for event in events if isinstance(event, ToolExecutionStartEvent)]
    ends = [event for event in events if isinstance(event, ToolExecutionEndEvent)]
    assert [event.tool_call_id for event in starts] == ["c_cancel", "c_slow"]
    assert sorted(event.tool_call_id for event in ends) == ["c_cancel", "c_slow"]
    ends_by_id = {event.tool_call_id: event for event in ends}
    assert ends_by_id["c_cancel"].summary == "cancelled"
    assert ends_by_id["c_cancel"].is_error is True
    assert ends_by_id["c_slow"].ok is True


def test_pipeline_sequential_cancellation_skips_remaining_calls_and_emits_events(
    tmp_path: Path,
) -> None:
    ran: list[str] = []

    def cancel_handler(_args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        raise KeyboardInterrupt

    def later_handler(_args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        ran.append("later")
        return ToolResult(content="later", summary="later")

    pipeline, events = _pipeline(
        tmp_path,
        [
            _tool(
                "cancel",
                cancel_handler,
                parameters={"type": "object"},
                mutating=True,
            ),
            _tool(
                "later",
                later_handler,
                parameters={"type": "object"},
                mutating=True,
            ),
        ],
    )
    results = pipeline.execute_many(
        [
            make_call("cancel", {}, call_id="c_first"),
            make_call("later", {}, call_id="c_second"),
        ]
    )
    assert ran == []
    assert len(results) == 2
    assert all(result.cancelled and result.is_error for result in results)
    assert results[0].details == {"error_type": "cancelled", "cancelled": True}
    assert results[1].details == {
        "error_type": "cancelled",
        "cancelled": True,
        "skipped": True,
    }
    assert all("Cancelled by user" in result.content for result in results)
    starts = [event for event in events if isinstance(event, ToolExecutionStartEvent)]
    ends = [event for event in events if isinstance(event, ToolExecutionEndEvent)]
    assert [event.tool_call_id for event in starts] == ["c_first", "c_second"]
    assert [event.tool_call_id for event in ends] == ["c_first", "c_second"]
    assert all(event.summary == "cancelled" and event.is_error for event in ends)


def test_nested_calls_share_validation_hooks_events_and_records(tmp_path: Path) -> None:
    before_names: list[tuple[str, dict[str, Any]]] = []
    after_names: list[str] = []
    inner_args_seen: list[dict[str, Any]] = []

    def inner_handler(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        inner_args_seen.append(dict(args))
        return ToolResult(
            content=f"inner:{args['value']}:{args['count']}",
            summary="inner done",
            details={"owner": "inner"},
        )

    def direct_echo(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        return ToolResult(content=f"direct:{args['value']}", summary="direct done")

    def deferred_handler(_args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        return ToolResult(content="deferred", summary="deferred")

    def hidden_handler(_args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        return ToolResult(content="hidden", summary="hidden")

    def outer_handler(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        assert ctx.call_tool is not None
        first = ctx.call_tool(
            "inner", {"value": args["value"], "count": "2"}, call_id="nested_first"
        )
        second = ctx.call_tool("inner", {"value": "b", "count": 1, "extra": 1})
        third = ctx.call_tool("inner", "{bad json")
        fourth = ctx.call_tool("deferred_inner", {"value": "d"})
        fifth = ctx.call_tool("hidden_inner", {"value": "h"})
        sixth = ctx.call_tool("direct_echo", {"value": "e"})
        assert all(
            isinstance(result, ToolResult)
            for result in (first, second, third, fourth, fifth, sixth)
        )
        return ToolResult(
            content="|".join(
                result.content for result in (first, second, third, fourth, fifth, sixth)
            ),
            summary="outer done",
            details={
                "not_exposed": fourth.summary,
                "hidden": fifth.summary,
                "second_error": second.details.get("error_type"),
                "third_error": third.details.get("error_type"),
            },
        )

    inner_schema = {
        "type": "object",
        "properties": {
            "value": {"type": "string"},
            "count": {"type": "integer", "minimum": 1},
        },
        "required": ["value", "count"],
        "additionalProperties": False,
    }
    tools = [
        _tool("outer", outer_handler, parameters=strict_schema("value")),
        _tool("inner", inner_handler, parameters=inner_schema, exposure="internal"),
        _tool(
            "deferred_inner",
            deferred_handler,
            parameters={"type": "object"},
            exposure="deferred",
        ),
        _tool(
            "hidden_inner",
            hidden_handler,
            parameters={"type": "object"},
            exposure="hidden",
        ),
        _tool("direct_echo", direct_echo, parameters=strict_schema("value")),
    ]

    def before(tool_call: ToolCall, arguments: dict[str, Any]) -> BeforeToolCallResult:
        before_names.append((tool_call.name, dict(arguments)))
        if tool_call.name == "inner":
            return BeforeToolCallResult(
                arguments={**arguments, "value": arguments["value"] + "!"}
            )
        return BeforeToolCallResult(arguments=arguments)

    def after(tool_call: ToolCall, result: ToolResult, _duration: float) -> ToolResult:
        after_names.append(tool_call.name)
        if tool_call.name == "inner" and result.ok:
            return ToolResult(
                content=result.content + " [hooked]",
                ok=True,
                summary=result.summary,
                details=result.details,
            )
        return result

    pipeline, events = _pipeline(tmp_path, tools, before=before, after=after)
    result = pipeline.execute(
        make_call("outer", {"value": "a"}, call_id="call_outer"), step=2
    )
    assert result.ok is True and result.is_error is False
    assert result.content.startswith("inner:a!:2 [hooked]|")
    assert "Unknown argument(s): extra" in result.content
    assert "could not parse arguments for inner" in result.content
    assert "deferred and not activated" in result.content
    assert "hidden and unavailable for invocation" in result.content
    assert result.content.endswith("|direct:e")
    assert result.details["not_exposed"] == "tool not exposed"
    assert result.details["hidden"] == "tool not exposed"
    assert result.details["second_error"] == "invalid_arguments"
    assert result.details["third_error"] == "invalid_arguments"

    assert inner_args_seen == [{"value": "a!", "count": 2}]
    assert [name for name, _args in before_names] == ["outer", "inner", "direct_echo"]
    assert before_names[1][1] == {"value": "a", "count": 2}
    assert after_names == ["inner", "direct_echo", "outer"]
    # After hooks run for nested results before the outer handler returns.

    records = result.details["nested_calls"]
    assert len(records) == 6
    assert [record["tool_name"] for record in records] == [
        "inner",
        "inner",
        "inner",
        "deferred_inner",
        "hidden_inner",
        "direct_echo",
    ]
    assert all(record["parent_call_id"] == "call_outer" for record in records)
    assert all(record["depth"] == 1 for record in records)
    assert records[0]["tool_call_id"] == "nested_first"
    assert records[0]["ok"] is True
    assert records[1]["is_error"] is True and records[1]["summary"].startswith("Unknown argument")
    assert records[2]["summary"] == "invalid arguments"
    assert records[3]["summary"] == "tool not exposed"
    assert records[4]["summary"] == "tool not exposed"
    assert records[5]["ok"] is True
    assert all(record["duration"] >= 0 for record in records)
    assert all(record["tool_call_id"].startswith("nested_") for record in records[1:])

    starts = [event for event in events if isinstance(event, ToolExecutionStartEvent)]
    ends = [event for event in events if isinstance(event, ToolExecutionEndEvent)]
    assert len(starts) == 7 and len(ends) == 7
    assert starts[0].tool_name == "outer" and starts[0].depth == 0
    assert starts[0].parent_call_id is None
    nested_starts = [event for event in starts if event.depth == 1]
    assert len(nested_starts) == 6
    assert all(event.parent_call_id == "call_outer" for event in nested_starts)
    assert all(event.step == 2 for event in starts + ends)
    end_ids = {event.tool_call_id: event for event in ends}
    assert set(end_ids) == {event.tool_call_id for event in starts}
    assert len(end_ids) == 7
    for event in nested_starts:
        assert end_ids[event.tool_call_id].tool_name == event.tool_name
        assert end_ids[event.tool_call_id].depth == 1
        assert end_ids[event.tool_call_id].parent_call_id == "call_outer"


def test_nested_calls_depth_limit_returns_error_and_emits_matching_events(
    tmp_path: Path,
) -> None:
    seen_levels: list[int] = []

    def recurse(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        seen_levels.append(args["level"])
        assert ctx.call_tool is not None
        nested = ctx.call_tool("recurse", {"level": args["level"] + 1})
        if nested.details.get("error_type") == "nested_depth_limit":
            return ToolResult(
                content=f"limit@{args['level']}",
                summary="hit limit",
                structured={"limit_level": args["level"]},
            )
        return ToolResult(
            content=f"{args['level']}:{nested.content}", summary="recursed"
        )

    schema = {
        "type": "object",
        "properties": {"level": {"type": "integer", "minimum": 0}},
        "required": ["level"],
        "additionalProperties": False,
    }
    pipeline, events = _pipeline(
        tmp_path,
        [_tool("recurse", recurse, parameters=schema, exposure="internal")],
    )
    result = pipeline.execute(
        make_call("recurse", {"level": 0}, call_id="call_root"), internal=True
    )
    assert result.ok is True
    assert result.content == "0:1:2:3:4:5:6:7:limit@8"
    assert result.structured is None
    assert seen_levels == list(range(MAX_NESTED_DEPTH + 1))
    starts = [event for event in events if isinstance(event, ToolExecutionStartEvent)]
    ends = [event for event in events if isinstance(event, ToolExecutionEndEvent)]
    assert len(starts) == len(ends) == MAX_NESTED_DEPTH + 2
    assert sorted(event.depth for event in starts) == list(
        range(MAX_NESTED_DEPTH + 2)
    )
    limit_level_end = next(event for event in ends if event.depth == MAX_NESTED_DEPTH)
    assert limit_level_end.structured == {"limit_level": MAX_NESTED_DEPTH}
    assert limit_level_end.ok is True and limit_level_end.is_error is False
    deepest_end = next(
        event for event in ends if event.depth == MAX_NESTED_DEPTH + 1
    )
    assert deepest_end.summary == "nested depth limit"
    assert deepest_end.is_error is True
    assert deepest_end.details["error_type"] == "nested_depth_limit"
    assert deepest_end.content.startswith("Error: nested tool depth limit reached")
    end_ids = {event.tool_call_id for event in ends}
    assert end_ids == {event.tool_call_id for event in starts}


def test_agent_nested_calls_do_not_persist_nested_results_in_main_context(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    helper_calls: list[dict[str, Any]] = []

    def helper_handler(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        helper_calls.append(dict(args))
        return ToolResult(content=f"helper:{args['value']}", summary="helper done")

    def orchestrator_handler(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        assert ctx.call_tool is not None
        nested = ctx.call_tool("helper", {"value": args["value"]})
        return ToolResult(
            content=f"outer[{nested.content}]",
            summary="orchestrated",
            details={"nested_ok": nested.ok},
        )

    schema = strict_schema("value")
    registry = ToolRegistry(
        [
            _tool("orchestrator", orchestrator_handler, parameters=schema),
            _tool(
                "helper",
                helper_handler,
                parameters={
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "required": ["value"],
                    "additionalProperties": False,
                },
                exposure="internal",
            ),
        ]
    )
    session, provider, _ui = _session(
        workspace,
        [
            make_response(
                "",
                tool_calls=[
                    make_call("orchestrator", {"value": "x"}, call_id="call_outer")
                ],
            ),
            make_response("Done"),
        ],
        registry,
        session_store=store,
    )
    seen_before: list[str] = []
    seen_after: list[tuple[str, str]] = []

    def before(ctx: Any) -> BeforeToolCallResult | None:
        seen_before.append(ctx.tool_call.name)
        if ctx.tool_call.name == "helper":
            return BeforeToolCallResult(
                arguments={**ctx.arguments, "value": ctx.arguments["value"] + "!"}
            )
        return None

    def after(ctx: Any) -> AfterToolCallResult | None:
        seen_after.append((ctx.tool_call.name, ctx.result.content))
        if ctx.tool_call.name == "helper":
            return AfterToolCallResult(content=ctx.result.content.upper())
        return None

    session.register_hook("before_tool_call", before)
    session.register_hook("after_tool_call", after)

    result = session.run_turn("Run orchestration")
    assert result.stop_reason == "complete"
    assert result.content == "Done"
    assert [tool["function"]["name"] for tool in provider.calls[0]["tools"]] == [
        "orchestrator"
    ]
    assert helper_calls == [{"value": "x!"}]
    assert seen_before == ["orchestrator", "helper"]
    assert seen_after == [
        ("helper", "helper:x!"),
        ("orchestrator", "outer[HELPER:X!]"),
    ]
    second_request = provider.calls[1]["messages"]
    assert [message["role"] for message in second_request] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assert second_request[-1]["content"] == "outer[HELPER:X!]"
    stored = store.load_messages()
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert stored[2]["tool_call_id"] == "call_outer"
    assert all("helper:" not in message.get("content", "") for message in stored)
    assert session.state.pending_tool_calls == set()


def test_agent_parallel_results_persist_in_call_order_with_matching_pairs(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store = JsonlSessionStore(tmp_path / "session.jsonl")

    def echo(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        return ToolResult(content=f"echo:{args['value']}", summary="echoed")

    registry = ToolRegistry(
        [
            _tool(
                "echo",
                echo,
                parameters={
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "required": ["value"],
                    "additionalProperties": False,
                },
            )
        ]
    )
    calls = [
        make_call("echo", {"value": "a"}, call_id="call_a"),
        make_call("echo", {"value": "b"}, call_id="call_b"),
        make_call("echo", {"value": "c"}, call_id="call_c"),
    ]
    session, provider, _ui = _session(
        workspace,
        [make_response("", tool_calls=calls), make_response("All done")],
        registry,
        session_store=store,
    )
    starts: list[ToolExecutionStartEvent] = []
    ends: list[ToolExecutionEndEvent] = []
    session.subscribe("tool_execution_start", starts.append)
    session.subscribe("tool_execution_end", ends.append)

    result = session.run_turn("Echo three values")
    assert result.stop_reason == "complete"
    assert result.content == "All done"
    assert len(starts) == 3 and len(ends) == 3
    assert [event.tool_call_id for event in starts] == ["call_a", "call_b", "call_c"]
    assert {event.tool_call_id for event in ends} == {"call_a", "call_b", "call_c"}
    assert all(event.is_error is False and event.ok is True for event in ends)
    assert all(event.duration >= 0 for event in ends)

    expected_roles = ["user", "assistant", "tool", "tool", "tool", "assistant"]
    history = session.context.history
    assert [message["role"] for message in history] == expected_roles
    tool_messages = [message for message in history if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in tool_messages] == [
        "call_a",
        "call_b",
        "call_c",
    ]
    assert [message["content"] for message in tool_messages] == [
        "echo:a",
        "echo:b",
        "echo:c",
    ]
    second_request = provider.calls[1]["messages"]
    assert [message["role"] for message in second_request] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "tool",
    ]
    assert [message["tool_call_id"] for message in second_request if message["role"] == "tool"] == [
        "call_a",
        "call_b",
        "call_c",
    ]
    stored = store.load_messages()
    assert [message["role"] for message in stored] == expected_roles
    assert [message["tool_call_id"] for message in stored if message["role"] == "tool"] == [
        "call_a",
        "call_b",
        "call_c",
    ]
    assert session.state.pending_tool_calls == set()


def test_agent_parallel_runtime_failure_feeds_back_and_continues(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store = JsonlSessionStore(tmp_path / "session.jsonl")

    def fail(_args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        raise RuntimeError("parallel boom")

    def ok(_args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        return ToolResult(content="ok result", summary="ok")

    registry = ToolRegistry(
        [
            _tool("fail", fail, parameters={"type": "object"}),
            _tool("ok", ok, parameters={"type": "object"}),
        ]
    )
    session, provider, _ui = _session(
        workspace,
        [
            make_response(
                "",
                tool_calls=[
                    make_call("fail", {}, call_id="call_fail"),
                    make_call("ok", {}, call_id="call_ok"),
                ],
            ),
            make_response("Recovered."),
        ],
        registry,
        session_store=store,
    )
    result = session.run_turn("Try both")
    assert result.stop_reason == "complete"
    assert result.steps == 2
    assert result.content == "Recovered."
    tool_messages = [message for message in store.load_messages() if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in tool_messages] == [
        "call_fail",
        "call_ok",
    ]
    assert tool_messages[0]["content"] == "Error: RuntimeError: parallel boom"
    assert tool_messages[1]["content"] == "ok result"
    assert provider.calls[1]["messages"][-2]["role"] == "tool"
    assert session.state.pending_tool_calls == set()


def test_agent_cancellation_emits_one_result_per_call_and_keeps_session_valid(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    store = JsonlSessionStore(tmp_path / "session.jsonl")
    registry = ToolRegistry(
        [
            _tool(
                "echo",
                lambda args, _ctx: ToolResult(content=f"echo:{args['value']}"),
                parameters={
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "required": ["value"],
                    "additionalProperties": False,
                },
                execution_mode="sequential",
            )
        ]
    )
    session, provider, _ui = _session(
        workspace,
        [
            make_response(
                "",
                tool_calls=[
                    make_call("echo", {"value": "a"}, call_id="call_a"),
                    make_call("echo", {"value": "b"}, call_id="call_b"),
                ],
            ),
            make_response("Recovered after cancel."),
        ],
        registry,
        session_store=store,
    )

    def cancel_hook(_ctx: Any) -> BeforeToolCallResult:
        raise KeyboardInterrupt

    session.register_hook("before_tool_call", cancel_hook)
    starts: list[ToolExecutionStartEvent] = []
    ends: list[ToolExecutionEndEvent] = []
    session.subscribe("tool_execution_start", starts.append)
    session.subscribe("tool_execution_end", ends.append)

    result = session.run_turn("Run both")
    assert result.stop_reason == "cancelled"
    assert result.steps == 1
    assert [event.tool_call_id for event in starts] == ["call_a", "call_b"]
    assert [event.tool_call_id for event in ends] == ["call_a", "call_b"]
    assert all(event.summary == "cancelled" and event.is_error for event in ends)
    assert ends[1].details.get("skipped") is True

    stored = store.load_messages()
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert [message["tool_call_id"] for message in stored[2:]] == [
        "call_a",
        "call_b",
    ]
    assert all("Cancelled by user" in message["content"] for message in stored[2:])

    second = session.run_turn("Try again")
    assert second.stop_reason == "complete"
    messages = store.load_messages()
    assert messages[-1]["content"] == "Recovered after cancel."
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
        "assistant",
    ]
    assert [message["tool_call_id"] for message in messages if message["role"] == "tool"] == [
        "call_a",
        "call_b",
    ]
    assert [message["role"] for message in provider.calls[1]["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
    ]


def test_agent_dynamic_tool_loadout_updates_requests_and_session_state(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manager = SessionManager.create(
        workspace, base_dir=tmp_path / "sessions", metadata={"model": "m"}
    )
    executions: list[str] = []

    def echo_handler(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        executions.append(f"echo:{args.get('value', '')}")
        return ToolResult(content=f"echo:{args['value']}", summary="echoed")

    def helper_handler(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        executions.append(f"helper:{args.get('value', '')}")
        return ToolResult(content=f"helper:{args['value']}", summary="helped")

    schema = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    registry = ToolRegistry(
        [
            _tool("echo", echo_handler, parameters=schema),
            _tool("helper", helper_handler, parameters=schema, exposure="internal"),
            _tool(
                "deferred_tool",
                lambda _a, _c: ToolResult(content="deferred"),
                parameters={"type": "object"},
                exposure="deferred",
            ),
            _tool(
                "hidden_tool",
                lambda _a, _c: ToolResult(content="hidden"),
                parameters={"type": "object"},
                exposure="hidden",
            ),
        ]
    )
    responses = [
        make_response(
            "", tool_calls=[make_call("helper", {"value": "x"}, call_id="call_init")]
        ),
        make_response("Internal blocked"),
        make_response(
            "", tool_calls=[make_call("helper", {"value": "y"}, call_id="call_deferred")]
        ),
        make_response("Deferred ran"),
        make_response(
            "", tool_calls=[make_call("helper", {"value": "z"}, call_id="call_hidden")]
        ),
        make_response("Hidden blocked"),
        make_response(
            "", tool_calls=[make_call("helper", {"value": "w"}, call_id="call_direct")]
        ),
        make_response("Direct ran"),
    ]
    session, provider, _ui = _session(
        workspace, responses, registry, session_manager=manager
    )

    initial = session.run_turn("Try internal helper")
    assert initial.content == "Internal blocked"
    assert [tool["function"]["name"] for tool in provider.calls[0]["tools"]] == ["echo"]
    tool_messages = [
        message for message in manager.build_conversation_context() if message["role"] == "tool"
    ]
    assert tool_messages[-1]["tool_call_id"] == "call_init"
    assert "internal and not directly callable by the model" in tool_messages[-1]["content"]
    assert executions == []

    assert session.set_tool_exposure("helper", "deferred").exposure == "deferred"
    assert session.activate_deferred_tool("helper") is True
    assert session.activate_deferred_tool("deferred_tool") is True
    runner = session.run_turn("Try deferred helper")
    assert runner.content == "Deferred ran"
    assert [tool["function"]["name"] for tool in provider.calls[2]["tools"]] == [
        "echo",
        "helper",
        "deferred_tool",
    ]
    system_entries = [entry for entry in manager.get_branch() if entry.type == "system"]
    assert [item["name"] for item in system_entries[-1].get("toolsAdded")] == [
        "helper",
        "deferred_tool",
    ]
    assert executions == ["helper:y"]

    assert session.deactivate_deferred_tool("deferred_tool") is None
    assert session.set_tool_exposure("helper", "hidden").exposure == "hidden"
    hidden_result = session.run_turn("Try hidden helper")
    assert hidden_result.content == "Hidden blocked"
    assert [tool["function"]["name"] for tool in provider.calls[4]["tools"]] == ["echo"]
    system_entries = [entry for entry in manager.get_branch() if entry.type == "system"]
    assert system_entries[-1].get("toolsRemoved") == ["helper", "deferred_tool"]

    assert session.set_tool_exposure("helper", "direct").exposure == "direct"
    direct_result = session.run_turn("Try direct helper")
    assert direct_result.content == "Direct ran"
    assert [tool["function"]["name"] for tool in provider.calls[6]["tools"]] == [
        "echo",
        "helper",
    ]
    system_entries = [entry for entry in manager.get_branch() if entry.type == "system"]
    assert [item["name"] for item in system_entries[-1].get("toolsAdded")] == ["helper"]
    assert executions == ["helper:y", "helper:w"]



def test_nested_cancellation_propagates_and_records_parent_child(tmp_path: Path) -> None:
    def inner_handler(_args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        raise KeyboardInterrupt

    def outer_handler(_args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        assert ctx.call_tool is not None
        nested = ctx.call_tool("inner", {}, call_id="nested_cancel")
        return ToolResult(content=f"unreachable:{nested.content}")

    pipeline, events = _pipeline(
        tmp_path,
        [
            _tool(
                "outer",
                outer_handler,
                parameters={"type": "object"},
                mutating=True,
            ),
            _tool(
                "inner",
                inner_handler,
                parameters={"type": "object"},
                exposure="internal",
            ),
        ],
    )
    result = pipeline.execute(
        make_call("outer", {}, call_id="call_outer"), step=5
    )
    assert result.ok is False and result.is_error is True
    assert result.cancelled is True
    assert result.summary == "cancelled"
    records = result.details["nested_calls"]
    assert len(records) == 1
    assert records[0]["tool_call_id"] == "nested_cancel"
    assert records[0]["tool_name"] == "inner"
    assert records[0]["parent_call_id"] == "call_outer"
    assert records[0]["depth"] == 1
    assert records[0]["cancelled"] is True
    assert records[0]["is_error"] is True

    starts = [event for event in events if isinstance(event, ToolExecutionStartEvent)]
    ends = [event for event in events if isinstance(event, ToolExecutionEndEvent)]
    assert [(event.tool_call_id, event.depth) for event in starts] == [
        ("call_outer", 0),
        ("nested_cancel", 1),
    ]
    assert [(event.tool_call_id, event.depth) for event in ends] == [
        ("nested_cancel", 1),
        ("call_outer", 0),
    ]
    assert all(event.summary == "cancelled" for event in ends)
    assert all(event.is_error is True for event in ends)
    assert ends[1].details["nested_calls"][0]["tool_call_id"] == "nested_cancel"



def strict_schema(*required: str) -> dict[str, Any]:
    properties = {name: {"type": "string"} for name in required}
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }
