"""Offline tests for progressive tool discovery, activation, and safety."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pico_core.agent import Agent
from pico_core.core.runtime import AgentSession
from pico_core.permissions import (
    ApprovalDecision,
    ApprovalRequest,
    AutoApprover,
    PermissionManager,
)
from pico_core.sessions.manager import SessionManager
from pico_core.tools import (
    DISCOVER_TOOLS_NAME,
    DISCOVER_TOOLS_TOOL,
    DiscoveredTool,
    Tool,
    ToolActivationState,
    ToolContext,
    ToolDiscoveryManager,
    ToolDiscoveryResult,
    ToolPipeline,
    ToolRegistry,
    ToolResult,
    build_default_registry,
    validate_discovered_tool_definition,
)
from tests.helpers import (
    FakeProvider,
    FakeUI,
    ScriptedApprover,
    make_call,
    make_config,
    make_response,
)

SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "metric": {"type": "string", "enum": ["complexity", "security"]},
    },
    "required": ["path"],
    "additionalProperties": False,
}


def _deferred_tool(
    name: str,
    *,
    description: str = "",
    category: str = "analysis",
    schema: dict[str, Any] | None = None,
    handler: Any = None,
    mutating: bool = False,
    plan_allowed: bool = True,
) -> Tool:
    calls = getattr(handler, "calls", None)

    def default_handler(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        return ToolResult(
            content=f"{name}:{args.get('path', '')}:{args.get('metric', '')}",
            summary=f"{name} ok",
        )

    return Tool(
        name=name,
        description=description or f"Specialized {name} analysis tool.",
        parameters=schema if schema is not None else SCHEMA,
        handler=handler or default_handler,
        mutating=mutating,
        plan_allowed=plan_allowed,
        exposure="deferred",
        category=category,
    )


def _discovery_response(name: str, *, reason: str = "Matches the requested capability.", raw_prefix: str = "") -> str:
    # The prefix simulates intermediate model text that must not enter the main transcript.
    payload = {"found": True, "selected": [{"name": name, "reason": reason}]}
    return raw_prefix + json.dumps(payload)


def _make_registry(*extra_tools: Tool) -> ToolRegistry:
    registry = build_default_registry()
    for tool in extra_tools:
        registry.register(tool)
    return registry


def _make_session_agent(
    workspace: Path,
    registry: ToolRegistry,
    responses: list[Any],
    *,
    session_manager: SessionManager | None = None,
    approver: Any = None,
) -> tuple[Agent, FakeProvider, FakeUI]:
    provider = FakeProvider(responses)
    ui = FakeUI()
    agent = Agent(
        config=make_config(),
        workspace=workspace,
        provider=provider,
        tools=registry,
        permissions=PermissionManager("ask", approver or AutoApprover()),
        ui=ui,
        session_manager=session_manager,
    )
    return agent, provider, ui


def _tool_names(call: dict[str, Any]) -> list[str]:
    return [tool["function"]["name"] for tool in call["tools"]]


def _tool_messages(agent: Agent) -> list[dict[str, Any]]:
    return [message for message in agent.context.history if message.get("role") == "tool"]


# ------------------------------------------------------------------ discovery flow


def test_discovery_flow_activates_selected_tool_for_next_request_with_context_isolation(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    executed: list[dict[str, Any]] = []

    def analyze_handler(args: dict[str, Any], _ctx: ToolContext) -> ToolResult:
        executed.append(dict(args))
        return ToolResult(
            content=f"ANALYSIS_RESULT:{args.get('path')}:{args.get('metric')}",
            summary="analyzed",
        )

    analyze = _deferred_tool(
        "analyze_code",
        description="Analyze Python source code for complexity and security issues.",
        category="code-analysis",
        handler=analyze_handler,
    )
    irrelevant = _deferred_tool(
        "format_report",
        description="Format release notes into a PDF report.",
        category="reporting",
    )
    registry = _make_registry(analyze, irrelevant)

    def subagent_response(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        assert tools == []  # discovery subagent gets catalog metadata, no tool execution
        prompt = str(messages[-1].get("content", ""))
        assert "analyze_code" in prompt and "Analyze Python source code" in prompt
        assert "format_report" in prompt
        assert "MAIN_REQUEST_SENTINEL" not in prompt  # main conversation stays isolated
        assert '"properties"' not in prompt  # detailed schemas are not loaded for the whole catalog
        return make_response(
            _discovery_response(
                "analyze_code",
                reason="Computes the requested code metrics.",
                raw_prefix="SUBAGENT_INTERMEDIATE_REASONING_SENTINEL\n",
            )
        )

    responses = [
        make_response(
            "",
            tool_calls=[
                make_call(
                    DISCOVER_TOOLS_NAME,
                    {"capability": "analyze Python code complexity and security"},
                    call_id="call_discover",
                )
            ],
        ),
        subagent_response,
        make_response(
            "",
            tool_calls=[
                make_call(
                    "analyze_code",
                    {"path": "app.py", "metric": "security"},
                    call_id="call_analyze",
                )
            ],
        ),
        make_response("Analysis complete."),
    ]
    agent, provider, _ui = _make_session_agent(workspace, registry, responses)

    direct_names = {
        "read_file", "write_file", "edit_file", "list_dir", "search_files",
        "find_files", "web_search", "run_shell", "update_plan",
    }
    assert DISCOVER_TOOLS_NAME in registry.names()
    assert direct_names.issubset(set(registry.names()))
    assert "analyze_code" not in registry.names()  # deferred tools are not initially declared

    result = agent.run_turn("MAIN_REQUEST_SENTINEL")
    assert result.stop_reason == "complete"
    assert result.content == "Analysis complete."
    assert executed == [{"path": "app.py", "metric": "security"}]

    assert len(provider.calls) == 4
    main_before, subagent_call, main_after_discovery, main_after_tool = provider.calls
    assert set(direct_names) | {DISCOVER_TOOLS_NAME} == set(_tool_names(main_before))
    assert "analyze_code" not in _tool_names(main_before)
    assert "format_report" not in _tool_names(main_before)

    assert subagent_call["tools"] == []
    assert len(subagent_call["messages"]) >= 2

    # Only selected tools activate and appear in the next main-agent request.
    tools_after = _tool_names(main_after_discovery)
    assert "analyze_code" in tools_after
    assert "format_report" not in tools_after
    assert "discover_tools" in tools_after
    assert agent.active_discovered_tools == {"analyze_code"}
    assert "analyze_code" not in registry.names()  # activation state is separate from the registry
    analyze_spec = next(tool for tool in main_after_discovery["tools"] if tool["function"]["name"] == "analyze_code")
    assert analyze_spec["function"]["parameters"] == SCHEMA

    # Discovery tool result contains only selected definitions/reasons, not the full catalog or intermediate text.
    discovery_tool_message = _tool_messages(agent)[0]
    assert discovery_tool_message["tool_call_id"] == "call_discover"
    payload = json.loads(discovery_tool_message["content"])
    assert payload["found"] is True
    assert [item["name"] for item in payload["tools"]] == ["analyze_code"]
    assert payload["tools"][0]["description"].startswith("Analyze Python source code")
    assert payload["tools"][0]["inputSchema"] == SCHEMA
    assert "Computes the requested code metrics." in payload["tools"][0]["reason"]
    assert "format_report" not in discovery_tool_message["content"]
    assert "SUBAGENT_INTERMEDIATE_REASONING_SENTINEL" not in json.dumps(agent.context.history)
    assert "SUBAGENT_INTERMEDIATE_REASONING_SENTINEL" not in discovery_tool_message["content"]

    # The discovered tool result returned through the central pipeline as a normal tool message.
    analysis_tool_message = _tool_messages(agent)[1]
    assert analysis_tool_message["tool_call_id"] == "call_analyze"
    assert analysis_tool_message["content"] == "ANALYSIS_RESULT:app.py:security"
    assert "analyze_code" in _tool_names(main_after_tool)


def test_discovery_returns_clear_not_found_without_breaking_session(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    registry = _make_registry(
        _deferred_tool("analyze_code", description="Analyze Python source code complexity.")
    )
    responses = [
        make_response(
            "",
            tool_calls=[make_call(DISCOVER_TOOLS_NAME, {"capability": "translate audio to sheet music"}, call_id="call_discover")],
        ),
        make_response(json.dumps({"found": False, "selected": [], "message": "No fitting tool."})),
        make_response("I could not find an extra tool, continuing with direct tools."),
    ]
    agent, provider, _ui = _make_session_agent(workspace, registry, responses)
    result = agent.run_turn("Do something unsupported")
    assert result.stop_reason == "complete"
    assert "continuing with direct tools" in result.content
    assert agent.active_discovered_tools == set()
    payload = json.loads(_tool_messages(agent)[0]["content"])
    assert payload["found"] is False and payload["tools"] == []
    assert "No fitting tool." in payload["message"]
    assert len(provider.calls) == 3
    assert "analyze_code" not in _tool_names(provider.calls[2])


def test_discovery_failures_are_isolated_from_main_session(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    registry = _make_registry(
        _deferred_tool("analyze_code", description="Analyze Python source code complexity.")
    )
    # Subagent provider raises: discovery returns a normal error tool result; main continues.
    responses = [
        make_response(
            "",
            tool_calls=[make_call(DISCOVER_TOOLS_NAME, {"capability": "analyze code complexity"}, call_id="call_discover")],
        ),
        RuntimeError("discovery backend exploded"),
        make_response("Recovered after discovery failure."),
    ]
    agent, provider, _ui = _make_session_agent(workspace, registry, responses)
    result = agent.run_turn("Analyze code")
    assert result.stop_reason == "complete"
    assert result.content == "Recovered after discovery failure."
    assert agent.active_discovered_tools == set()
    payload = json.loads(_tool_messages(agent)[0]["content"])
    assert payload["found"] is False
    assert "discovery backend exploded" in payload["error"]
    assert len(provider.calls) == 3

    # Malformed discovery JSON is also handled gracefully (no crash, clear result).
    workspace2 = tmp_path / "workspace2"
    workspace2.mkdir()
    registry2 = _make_registry(
        _deferred_tool("analyze_code", description="Analyze Python source code complexity.")
    )
    responses2 = [
        make_response(
            "",
            tool_calls=[make_call(DISCOVER_TOOLS_NAME, {"capability": "analyze code complexity"}, call_id="call_discover")],
        ),
        make_response("this is not JSON at all"),
        make_response("Continued after malformed discovery result."),
    ]
    agent2, provider2, _ui2 = _make_session_agent(workspace2, registry2, responses2)
    result2 = agent2.run_turn("Analyze code")
    assert result2.content == "Continued after malformed discovery result."
    assert agent2.active_discovered_tools == set()
    payload2 = json.loads(_tool_messages(agent2)[0]["content"])
    assert payload2["found"] is False and "invalid discovery result" in payload2["error"]
    assert len(provider2.calls) == 3


def test_direct_tools_avoid_subagent_and_repeated_discovery_does_not_duplicate(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    registry = _make_registry(
        _deferred_tool("analyze_code", description="Analyze Python source code complexity."),
        _deferred_tool("format_report", description="Format release reports."),
    )
    provider = FakeProvider(
        [
            make_response(
                _discovery_response("analyze_code", reason="Needed for code inspection.")
            )
        ]
    )
    activation = ToolActivationState()
    manager = ToolDiscoveryManager(
        workspace=workspace,
        config=make_config(),
        provider=provider,
        registry=registry,
        activation=activation,
    )

    # A direct tool already supplies file reading: no subagent call, no activation needed.
    direct = manager.discover("read a text file from the workspace")
    assert direct.found is True
    assert [tool.name for tool in direct.tools] == ["read_file"]
    assert direct.tools[0].already_active is True
    assert provider.calls == []
    assert activation.active == set()

    # First real discovery activates only the selected tool.
    first = manager.discover("analyze Python code complexity")
    assert first.found is True
    assert [tool.name for tool in first.tools] == ["analyze_code"]
    assert activation.active == {"analyze_code"}
    assert len(provider.calls) == 1
    assert manager.catalog_metadata() == [
        {"name": "analyze_code", "description": "Analyze Python source code complexity.", "category": "analysis", "active": True},
        {"name": "format_report", "description": "Format release reports.", "category": "analysis", "active": False},
    ]

    # Repeating discovery for the now-active capability does not spawn another subagent or duplicate state.
    calls_before_repeat = len(provider.calls)
    repeated = manager.discover("analyze Python code complexity")
    assert repeated.found is True
    assert repeated.tools[0].name == "analyze_code"
    assert repeated.tools[0].already_active is True
    assert activation.active == {"analyze_code"}
    assert len(provider.calls) == calls_before_repeat

    # Even if a subagent ignores the catalog filter and returns an active tool, activation is idempotent.
    provider.responses.append(make_response(_discovery_response("analyze_code")))
    second = manager.discover("some other completely unrelated capability wording")
    assert activation.active == {"analyze_code"}
    assert second.tools[0].name == "analyze_code"
    assert second.tools[0].already_active is True
    assert len(provider.calls) == calls_before_repeat + 1


def test_discovered_tool_validation_schema_permissions_and_plan_mode_not_bypassed(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    calls: list[dict[str, Any]] = []

    def guarded_handler(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        request = ApprovalRequest(
            tool="guarded_tool",
            action="Run guarded action",
            target=str(args.get("value")),
            preview="guarded preview",
        )
        if not ctx.permissions.require(request):
            return ToolResult(content="Permission denied by normal approval.", ok=False, summary="denied")
        calls.append(dict(args))
        return ToolResult(content=f"ran:{args.get('value')}", summary="ran")

    schema = {
        "type": "object",
        "properties": {"value": {"type": "integer", "minimum": 1}},
        "required": ["value"],
        "additionalProperties": False,
    }
    guarded = _deferred_tool(
        "guarded_tool",
        description="Run a guarded numeric action.",
        schema=schema,
        handler=guarded_handler,
        mutating=True,
        plan_allowed=False,
    )
    bad_schema = _deferred_tool(
        "bad_schema_tool",
        description="Tool with an invalid schema.",
        schema={"type": "array"},  # type: ignore[arg-type]
    )
    registry = _make_registry(guarded, bad_schema)

    assert validate_discovered_tool_definition(guarded) == []
    assert any("type must be 'object'" in error for error in validate_discovered_tool_definition(bad_schema))

    # Activation validates schema; bad definitions are rejected and never activated.
    provider = FakeProvider([make_response(_discovery_response("bad_schema_tool"))])
    activation = ToolActivationState()
    manager = ToolDiscoveryManager(
        workspace=workspace,
        config=make_config(),
        provider=provider,
        registry=registry,
        activation=activation,
    )
    rejected = manager.discover("invalid schema capability")
    assert rejected.found is False
    assert "invalid tool definition" in rejected.message
    assert activation.active == set()

    # Discover guarded tool while in ACT, then switch to Plan mode: activation must not bypass Plan checks.
    provider.responses = [make_response(_discovery_response("guarded_tool"))]
    assert manager.discover("guarded numeric action").found is True
    assert activation.active == {"guarded_tool"}
    agent, provider2, _ui = _make_session_agent(
        workspace,
        registry,
        [
            make_response("", tool_calls=[make_call("guarded_tool", {"value": "not-an-int"}, call_id="call_invalid")]),
            make_response("", tool_calls=[make_call("guarded_tool", {"value": 3}, call_id="call_plan_blocked")]),
            make_response("Plan-safe finish."),
        ],
        approver=ScriptedApprover([ApprovalDecision.DENY]),
    )
    # Replace the agent's activation state so it sees the manager's discovery result.
    agent.tool_activation.replace(activation.snapshot())
    agent.set_plan_mode(True)
    plan_result = agent.run_turn("Try forbidden mutating tool in plan mode")
    assert plan_result.content == "Plan-safe finish."
    assert calls == []
    assert any("disabled in Plan mode" in message["content"] for message in _tool_messages(agent))
    assert "guarded_tool" not in _tool_names(provider2.calls[0])  # plan_allowed=False omitted in Plan mode

    # Invalid args are rejected by central validation before the handler runs, even in ACT.
    agent.set_plan_mode(False)
    provider3 = FakeProvider(
        [
            make_response("", tool_calls=[make_call("guarded_tool", {"value": "bad"}, call_id="call_bad_args")]),
            make_response("", tool_calls=[make_call("guarded_tool", {"value": 5}, call_id="call_denied")]),
            make_response("Denied safely."),
        ]
    )
    agent.provider = provider3
    denied_result = agent.run_turn("Try guarded tool")
    assert denied_result.content == "Denied safely."
    tool_messages = _tool_messages(agent)
    assert any("must be an integer" in message["content"] for message in tool_messages)
    assert any("Permission denied by normal approval." in message["content"] for message in tool_messages)
    assert calls == []
    # The discovered tool was declared in Act mode, with its schema.
    assert "guarded_tool" in _tool_names(provider3.calls[0])
    assert len(provider3.calls[0]["tools"]) == len(_tool_names({"tools": provider3.calls[0]["tools"]}))
    # Deactivation updates the next request and session state.
    agent.deactivate_deferred_tool("guarded_tool")
    assert "guarded_tool" not in agent.active_discovered_tools
    provider4 = FakeProvider([make_response("After deactivation.")])
    agent.provider = provider4
    assert agent.run_turn("After deactivation").content == "After deactivation."
    assert "guarded_tool" not in _tool_names(provider4.calls[0])


def test_discovered_tool_activation_persists_across_resume_and_branch_navigation(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    base_dir = tmp_path / "sessions"
    session = SessionManager.create(workspace, base_dir=base_dir, metadata={"model": "gpt-4o-mini"})

    def registry_factory() -> ToolRegistry:
        return _make_registry(
            _deferred_tool("analyze_code", description="Analyze Python code complexity.")
        )

    def discovery_flow_responses() -> list[Any]:
        return [
            make_response(
                "",
                tool_calls=[make_call(DISCOVER_TOOLS_NAME, {"capability": "analyze Python code"}, call_id="call_discover")],
            ),
            make_response(_discovery_response("analyze_code")),
            make_response("Discovery turn finished."),
        ]

    provider = FakeProvider(
        [
            make_response("Intro answer."),
            *discovery_flow_responses(),
            make_response("After branch restore."),
            make_response("After switching back."),
        ]
    )
    ui = FakeUI()
    agent = Agent(
        config=make_config(),
        workspace=workspace,
        provider=provider,
        tools=registry_factory(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=ui,
        session_manager=session,
    )
    assert agent.run_turn("Intro").content == "Intro answer."
    first_msg = next(e for e in session.get_branch() if e.type == "message" and e.message["role"] == "user")
    first_assistant = session.get_branch()[-1]
    assert "analyze_code" not in _tool_names(provider.calls[0])

    assert agent.run_turn("Discover analyzer").content == "Discovery turn finished."
    assert agent.active_discovered_tools == {"analyze_code"}
    assert "analyze_code" in _tool_names(provider.calls[-1])
    # Last main request from discovery turn is call index 4 (discover, subagent, final? let's inspect)
    discovery_leaf = session.leaf_id
    assert [tool.name for tool in session.effective_tools() if tool.name == "analyze_code"]

    # Switch to a branch before activation: discovered tool is absent and not executable/declared.
    agent.switch_session_leaf(first_assistant.id)
    assert agent.active_discovered_tools == set()
    assert "analyze_code" not in [tool.name for tool in session.effective_tools()]
    assert agent.run_turn("Old branch question").content == "After branch restore."
    assert "analyze_code" not in _tool_names(provider.calls[-1])

    # Switch back to the discovered-tool leaf: activation restores from session tool state.
    agent.switch_session_leaf(discovery_leaf or first_assistant.id)
    assert agent.active_discovered_tools == {"analyze_code"}
    assert "analyze_code" in [tool.name for tool in session.effective_tools()]
    assert agent.run_turn("New branch question").content == "After switching back."
    assert "analyze_code" in _tool_names(provider.calls[-1])

    # Reload the session from disk: the saved branch restores the discovered tool activation.
    reloaded_manager = SessionManager.load(session.session_id, workspace=workspace, base_dir=base_dir)
    assert "analyze_code" in [tool.name for tool in reloaded_manager.effective_tools()]
    reload_provider = FakeProvider([make_response("Resumed with tool available.")])
    reload_agent = Agent(
        config=make_config(),
        workspace=workspace,
        provider=reload_provider,
        tools=registry_factory(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=FakeUI(),
        session_manager=reloaded_manager,
    )
    assert "analyze_code" in reload_agent.active_discovered_tools
    assert reload_agent.run_turn("Continue after reload").content == "Resumed with tool available."
    assert "analyze_code" in _tool_names(reload_provider.calls[0])
    assert "analyze_code" not in reload_agent.tools.names()  # still registry-separate


def test_discover_tools_tool_without_manager_fails_gracefully(tmp_path: Path) -> None:
    ctx = ToolContext(
        workspace=tmp_path,
        config=make_config(),
        permissions=PermissionManager("auto", AutoApprover()),
        plan=__import__("pico_core.planner", fromlist=["Plan"]).Plan(),
        ui=FakeUI(),
    )
    result = DISCOVER_TOOLS_TOOL.handler({"capability": "anything"}, ctx)
    assert isinstance(result, ToolResult)
    assert result.ok is False and result.is_error is True
    payload = json.loads(result.content)
    assert payload["found"] is False and payload["error"] == "discovery_unavailable"

    # With a configured manager, empty capability raises a model-facing ToolError.
    from pico_core.errors import ToolError

    ctx.tool_discovery = ToolDiscoveryManager(
        workspace=tmp_path,
        config=make_config(),
        provider=FakeProvider([]),
        registry=ToolRegistry(),
    )
    with pytest.raises(ToolError, match="capability"):
        DISCOVER_TOOLS_TOOL.handler({}, ctx)
