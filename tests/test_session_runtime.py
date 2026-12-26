from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pico_core.agent import Agent
from pico_core.permissions import AutoApprover, PermissionManager
from pico_core.sessions.manager import SessionError, SessionManager
from pico_core.tools import (
    Tool,
    ToolDeclaration,
    ToolRegistry,
    ToolResult,
    build_default_registry,
)
from tests.helpers import (
    FakeProvider,
    FakeUI,
    make_call,
    make_compaction_summary,
    make_config,
    make_response,
)


def make_agent(
    workspace: Path,
    provider: FakeProvider,
    manager: SessionManager | None = None,
    *,
    tools: ToolRegistry | None = None,
    plan_mode: bool = False,
    config: Any = None,
) -> Agent:
    return Agent(
        config=config or make_config(),
        workspace=workspace,
        provider=provider,
        tools=tools or build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=FakeUI(),
        plan_mode=plan_mode,
        session_manager=manager,
    )


def _echo_tool(name: str = "echo", *, exposure: str = "direct") -> Tool:
    def handler(args: dict[str, Any], _ctx: Any) -> ToolResult:
        return ToolResult(content=f"{name}:{args.get('value', '')}")

    return Tool(
        name=name,
        description=f"{name} value",
        parameters={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
            "additionalProperties": False,
        },
        handler=handler,
        exposure=exposure,
    )


def _message_contents(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [
        (str(message.get("role")), str(message.get("content", "")))
        for message in messages
        if message.get("role") in {"user", "assistant", "tool"}
    ]


def test_agent_runtime_persists_messages_and_resumes_session(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    base_dir = tmp_path / "sessions"
    manager = SessionManager.create(
        workspace,
        base_dir=base_dir,
        metadata={"model": "gpt-4o-mini", "provider": "openai", "title": "Runtime"},
    )
    session_id = manager.session_id
    session_file = manager.session_file
    provider = FakeProvider(
        [
            make_response("Hi there", reasoning="thinking"),
            make_response("Second reply"),
            make_response("After restart"),
        ]
    )
    agent = make_agent(workspace, provider, manager)

    first = agent.run_turn("Hello")
    assert first.stop_reason == "complete" and first.content == "Hi there"
    assert len(provider.calls) == 1
    first_request = provider.calls[0]
    assert first_request["messages"][0]["role"] == "system"
    assert "<!-- section:preamble -->" in first_request["messages"][0]["content"]
    assert first_request["messages"][1:] == [{"role": "user", "content": "Hello"}]
    assert "read_file" in {tool["function"]["name"] for tool in first_request["tools"]}

    branch = manager.get_branch()
    assert [entry.type for entry in branch] == ["session", "system", "message", "message"]
    assert [entry.message["role"] for entry in branch[-2:]] == ["user", "assistant"]
    assert branch[-1].message["content"] == "Hi there"
    assert branch[-1].message["reasoning_content"] == "thinking"
    system_entry = branch[1]
    assert system_entry.sections is not None and "preamble" in system_entry.sections
    assert "read_file" in {tool["name"] for tool in system_entry.get("toolsAdded")}
    assert manager.entry_count == 4
    assert len(session_file.read_text(encoding="utf-8").splitlines()) == 4

    second = agent.run_turn("Second question")
    assert second.content == "Second reply"
    second_request = provider.calls[1]
    assert _message_contents(second_request["messages"]) == [
        ("user", "Hello"),
        ("assistant", "Hi there"),
        ("user", "Second question"),
    ]
    # Unchanged prompt/tool state must not append redundant system entries.
    assert [entry.type for entry in manager.get_branch()].count("system") == 1
    assert manager.entry_count == 6

    # A fresh runtime resumes the persisted branch precisely.
    reloaded = SessionManager.load(session_id, workspace=workspace, base_dir=base_dir)
    resume_provider = FakeProvider([make_response("Resumed reply")])
    resumed_agent = make_agent(workspace, resume_provider, reloaded)
    assert resumed_agent.context.history == reloaded.build_conversation_context()
    assert _message_contents(resumed_agent.context.history) == [
        ("user", "Hello"),
        ("assistant", "Hi there"),
        ("user", "Second question"),
        ("assistant", "Second reply"),
    ]
    assert "<!-- section:preamble -->" in resumed_agent.context.system_prompt()

    resumed = resumed_agent.run_turn("Follow up")
    assert resumed.content == "Resumed reply"
    resumed_request = resume_provider.calls[0]
    assert _message_contents(resumed_request["messages"]) == [
        ("user", "Hello"),
        ("assistant", "Hi there"),
        ("user", "Second question"),
        ("assistant", "Second reply"),
        ("user", "Follow up"),
    ]
    assert [entry.type for entry in reloaded.get_branch()].count("system") == 1
    assert reloaded.entry_count == 8
    assert len(session_file.read_text(encoding="utf-8").splitlines()) == 8

    # Starting a new session leaves the previous file intact; resume switches back.
    old_snapshot = session_file.read_bytes()
    new_provider = FakeProvider([make_response("Fresh reply")])
    fresh_agent = make_agent(workspace, new_provider, reloaded)
    fresh = fresh_agent.new_session()
    assert fresh.session_id != session_id
    assert fresh.entry_count == 2  # session root + initial system config
    assert fresh_agent.context.history == []
    fresh_agent.run_turn("Fresh question")
    assert session_file.read_bytes() == old_snapshot
    assert fresh.entry_count == 4

    back_provider = FakeProvider([make_response("Old again")])
    back_agent = make_agent(workspace, back_provider, fresh)
    resumed_manager = back_agent.resume_session(session_id)
    assert resumed_manager.session_id == session_id
    assert _message_contents(back_agent.context.history)[-1] == ("assistant", "Resumed reply")
    assert len(back_agent.list_sessions()) == 2
    assert {item.session_id for item in back_agent.list_sessions()} == {
        session_id,
        fresh.session_id,
    }

    with pytest.raises(SessionError):
        back_agent.resume_session("missing-session")


def test_agent_runtime_branch_aware_prompt_and_tool_updates(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    base_dir = tmp_path / "sessions"
    manager = SessionManager.create(
        workspace,
        base_dir=base_dir,
        metadata={"model": "gpt-4o-mini", "provider": "openai"},
    )
    registry = ToolRegistry(
        [_echo_tool("echo"), _echo_tool("extended", exposure="deferred")]
    )
    provider = FakeProvider(
        [
            make_response("First answer"),
            make_response("Branch answer"),
            make_response("Plan answer"),
            make_response("Unchanged answer"),
            make_response("Old branch answer"),
            make_response("Reloaded answer"),
        ]
    )
    agent = make_agent(workspace, provider, manager, tools=registry)

    assert agent.run_turn("First question").content == "First answer"
    first_request = provider.calls[0]
    assert [tool["function"]["name"] for tool in first_request["tools"]] == ["echo"]
    assert "Mode: ACT" in first_request["messages"][0]["content"]
    assert "Plan mode (ACTIVE)" not in first_request["messages"][0]["content"]
    first_branch = manager.get_branch()
    first_user = next(
        entry for entry in first_branch if entry.type == "message" and entry.message["role"] == "user"
    )
    first_assistant = next(
        entry
        for entry in first_branch
        if entry.type == "message" and entry.message["role"] == "assistant"
    )

    # Branch from the first user message and continue independently.
    assert agent.switch_session_leaf(first_user.id) == first_user.id
    assert _message_contents(agent.context.history) == [("user", "First question")]
    branch_result = agent.run_turn("Branch question")
    assert branch_result.content == "Branch answer"
    branch_request = provider.calls[1]
    assert _message_contents(branch_request["messages"]) == [
        ("user", "First question"),
        ("user", "Branch question"),
    ]
    assert first_assistant.id in manager.get_children(first_user.id)
    branch_entries = manager.get_branch()
    assert [entry.message["content"] for entry in branch_entries if entry.type == "message"] == [
        "First question",
        "Branch question",
        "Branch answer",
    ]

    # Tool exposure changes and Plan mode changes are persisted incrementally in one entry.
    assert registry.activate_deferred("extended") is True
    agent.mark_session_state_dirty()
    agent.set_plan_mode(True)
    plan_result = agent.run_turn("Plan question")
    assert plan_result.content == "Plan answer"
    plan_request = provider.calls[2]
    assert "Mode: PLAN (read-only)" in plan_request["messages"][0]["content"]
    assert "Plan mode (ACTIVE)" in plan_request["messages"][0]["content"]
    assert [tool["function"]["name"] for tool in plan_request["tools"]] == [
        "echo",
        "extended",
    ]
    branch_entries = manager.get_branch()
    system_entries = [entry for entry in branch_entries if entry.type == "system"]
    assert len(system_entries) == 2
    update = system_entries[-1]
    assert "preamble" not in update.sections
    assert "model" in update.sections and "addendum" in update.sections
    assert [tool["name"] for tool in update.get("toolsAdded")] == ["extended"]
    assert update.get("toolsRemoved") is None
    assert [tool.name for tool in manager.effective_tools()] == ["echo", "extended"]
    assert "Plan mode (ACTIVE)" in manager.render_branch_system_prompt()

    # No dirty state means no redundant system entry, and the request stays identical.
    unchanged_result = agent.run_turn("Unchanged question")
    assert unchanged_result.content == "Unchanged answer"
    assert len(provider.calls) == 4
    assert provider.calls[3]["messages"][0] == plan_request["messages"][0]
    assert provider.calls[3]["tools"] == plan_request["tools"]
    assert [entry.type for entry in manager.get_branch()].count("system") == 2

    # Switching back to the original leaf restores the old prompt, tools, and context.
    agent.set_plan_mode(False)
    agent.switch_session_leaf(first_assistant.id)
    agent.set_plan_mode(False)
    assert [tool.name for tool in manager.effective_tools()] == ["echo"]
    assert "Plan mode (ACTIVE)" not in manager.render_branch_system_prompt()
    assert _message_contents(agent.context.history) == [
        ("user", "First question"),
        ("assistant", "First answer"),
    ]
    old_result = agent.run_turn("Old branch question")
    assert old_result.content == "Old branch answer"
    old_request = provider.calls[4]
    assert [tool["function"]["name"] for tool in old_request["tools"]] == ["echo"]
    assert "Mode: ACT" in old_request["messages"][0]["content"]
    assert "Plan mode (ACTIVE)" not in old_request["messages"][0]["content"]
    assert _message_contents(old_request["messages"]) == [
        ("user", "First question"),
        ("assistant", "First answer"),
        ("user", "Old branch question"),
    ]
    assert [entry.type for entry in manager.get_branch()].count("system") == 1

    # Restart restores the active old branch; switching to the newer branch restores its state.
    reloaded = SessionManager.load(
        manager.session_id, workspace=workspace, base_dir=base_dir
    )
    reload_provider = FakeProvider([make_response("Reloaded reply")])
    reload_agent = make_agent(workspace, reload_provider, reloaded, tools=registry)
    assert [tool.name for tool in reloaded.effective_tools()] == ["echo"]
    assert "Plan mode (ACTIVE)" not in reloaded.render_branch_system_prompt()
    assert _message_contents(reload_agent.context.history)[-2:] == [
        ("user", "Old branch question"),
        ("assistant", "Old branch answer"),
    ]
    reload_agent.run_turn("After reload")
    reload_request = reload_provider.calls[0]
    assert [tool["function"]["name"] for tool in reload_request["tools"]] == ["echo"]
    assert _message_contents(reload_request["messages"])[-2:] == [
        ("assistant", "Old branch answer"),
        ("user", "After reload"),
    ]
    # The newer branch (with plan prompt + extended tool) remains available in the tree.
    old_branch_leaf = reloaded.leaf_id
    newer_leaf = next(
        entry
        for entry in reloaded.order_entries()
        if entry.type == "message"
        and entry.message["role"] == "assistant"
        and entry.message["content"] == "Unchanged answer"
    )
    reload_agent.switch_session_leaf(newer_leaf.id)
    assert [tool.name for tool in reloaded.effective_tools()] == ["echo", "extended"]
    assert "Plan mode (ACTIVE)" in reloaded.render_branch_system_prompt()
    # Restoring the branch also restores its Plan-mode safety guard.
    assert reload_agent.plan_mode is True and reload_agent.context.plan_mode is True
    assert _message_contents(reload_agent.context.history)[-1] == (
        "assistant",
        "Unchanged answer",
    )
    reload_agent.switch_session_leaf(old_branch_leaf)
    assert reload_agent.plan_mode is False and reload_agent.context.plan_mode is False
    assert [tool.name for tool in reloaded.effective_tools()] == ["echo"]


def test_agent_runtime_persists_tool_turn_and_compaction(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    base_dir = tmp_path / "sessions"
    manager = SessionManager.create(
        workspace, base_dir=base_dir, metadata={"model": "gpt-4o-mini"}
    )
    registry = ToolRegistry([_echo_tool("echo")])
    summary_text = make_compaction_summary(
        "Keep working on the tool task", technical=["Tool echo returned hello"]
    )
    provider = FakeProvider(
        [
            make_response(
                "",
                tool_calls=[make_call("echo", {"value": "hello"}, call_id="call_1")],
            ),
            make_response("Tool finished"),
            make_response("Turn two"),
            make_response("Turn three"),
            make_response("Turn four"),
            make_response(summary_text, usage={"prompt_tokens": 321, "completion_tokens": 45}),
            make_response("After compact"),
        ]
    )
    agent = make_agent(workspace, provider, manager, tools=registry)

    result = agent.run_turn("Use the tool")
    assert result.stop_reason == "complete" and result.content == "Tool finished"
    assert len(provider.calls) == 2
    first_messages = provider.calls[0]["messages"]
    followup_messages = provider.calls[1]["messages"]
    assert _message_contents(first_messages) == [("user", "Use the tool")]
    assert followup_messages[1] == {"role": "user", "content": "Use the tool"}
    assert followup_messages[2]["role"] == "assistant"
    assert followup_messages[2]["tool_calls"][0]["id"] == "call_1"
    assert followup_messages[3] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "echo:hello",
    }

    branch = manager.get_branch()
    assert [entry.type for entry in branch].count("message") == 4
    assert [entry.message["role"] for entry in branch if entry.type == "message"] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert manager.build_conversation_context() == [
        *followup_messages[1:],
        {"role": "assistant", "content": "Tool finished", "reasoning_content": ""},
    ]
    jsonl_lines = manager.session_file.read_text(encoding="utf-8").splitlines()
    assert len(jsonl_lines) == manager.entry_count

    for prompt in ("Two", "Three", "Four"):
        assert agent.run_turn(prompt).content == f"Turn {prompt.lower()}"
    pre_compact_entries = manager.entry_count
    pre_compact_lines = manager.session_file.read_text(encoding="utf-8").splitlines()
    assert len(pre_compact_lines) == pre_compact_entries
    message_ids = {
        entry.id for entry in manager.order_entries() if entry.type == "message"
    }
    pre_compact_tree = manager.get_tree()

    compaction = agent.compact_session(keep_recent_messages=2)
    assert compaction is not None and compaction.type == "compaction"
    assert compaction.summary.startswith("# Compaction Summary")
    assert "Keep working on the tool task" in compaction.summary
    assert compaction.get("trigger") == "manual"
    assert compaction.get("summaryVersion") == 1
    assert isinstance(compaction.get("tokensBefore"), int) and compaction.get("tokensBefore") > 0
    assert isinstance(compaction.get("tokensAfter"), int)
    assert compaction.get("usage") == {"prompt_tokens": 321, "completion_tokens": 45}
    # The summarization request was a separate provider call without tools.
    summary_call = provider.calls[5]
    assert summary_call["tools"] == []
    assert "summarization request" in summary_call["messages"][1]["content"]
    assert manager.entry_count == pre_compact_entries + 1
    # Original entries remain in the tree; compaction is only an appended marker.
    assert len(pre_compact_lines) == pre_compact_entries
    assert len(manager.session_file.read_text(encoding="utf-8").splitlines()) == pre_compact_entries + 1
    assert message_ids <= set(manager.index.entries)
    assert pre_compact_tree[0]["children"]
    context = manager.build_conversation_context()
    assert context[0]["role"] == "user"
    assert "<conversation_summary>" in context[0]["content"]
    assert "Keep working on the tool task" in context[0]["content"]
    assert len(context) == 3

    final_result = agent.run_turn("After compaction")
    assert final_result.content == "After compact"
    final_request = provider.calls[-1]["messages"]
    assert final_request[0]["role"] == "system"
    assert final_request[1]["role"] == "user"
    assert "<conversation_summary>" in final_request[1]["content"]
    assert "Keep working on the tool task" in final_request[1]["content"]
    assert "Conversation summary (local deterministic compaction)" not in final_request[1]["content"]
    # The provider never receives copies of covered old messages next to the summary.
    assert [message["content"] for message in final_request[2:]] == [
        "Four",
        "Turn four",
        "After compaction",
    ]
    assert _message_contents(final_request)[-2:] == [
        ("assistant", "Turn four"),
        ("user", "After compaction"),
    ]

    # Compaction marker survives reload and is honored by resumed runtime requests.
    reloaded = SessionManager.load(
        manager.session_id, workspace=workspace, base_dir=base_dir
    )
    assert reloaded.build_conversation_context() == manager.build_conversation_context()
    reload_provider = FakeProvider([make_response("Resumed after compact")])
    reload_agent = make_agent(workspace, reload_provider, reloaded, tools=registry)
    assert reload_agent.context.history[0]["content"].startswith("<conversation_summary>")
    reload_agent.run_turn("Next")
    resumed_request = reload_provider.calls[0]["messages"]
    assert resumed_request[1]["role"] == "user"
    assert "<conversation_summary>" in resumed_request[1]["content"]


def test_agent_runtime_recovers_interrupted_tool_execution_on_resume(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    base_dir = tmp_path / "sessions"
    manager = SessionManager.create(
        workspace, base_dir=base_dir, metadata={"model": "gpt-4o-mini"}
    )
    manager.ensure_initial_system(
        [("preamble", "You are Pico."), ("rules", "Rules")],
        [ToolDeclaration("echo", "echo value", {"type": "object", "properties": {}})],
    )
    manager.append_message({"role": "user", "content": "Run the tool"})
    calls = [
        {
            "id": "call_stuck",
            "type": "function",
            "function": {"name": "echo", "arguments": '{"value": "x"}'},
        }
    ]
    manager.append_message({"role": "assistant", "content": "", "tool_calls": calls})
    # Simulate a crash after the assistant tool-call entry was written, before any result.
    raw_lines = manager.session_file.read_text(encoding="utf-8").splitlines()
    assert "call_stuck" in raw_lines[-1]

    reloaded = SessionManager.load(
        manager.session_id, workspace=workspace, base_dir=base_dir
    )
    assert any("interrupted tool execution" in warning for warning in reloaded.warnings)
    assert [entry.message["role"] for entry in reloaded.get_branch() if entry.type == "message"] == [
        "user",
        "assistant",
        "tool",
    ]
    repaired_context = reloaded.build_conversation_context()
    assert repaired_context[-1]["role"] == "tool"
    assert repaired_context[-1]["tool_call_id"] == "call_stuck"
    assert "interrupted" in repaired_context[-1]["content"]

    provider = FakeProvider([make_response("Recovered")])
    agent = make_agent(
        workspace, provider, reloaded, tools=ToolRegistry([_echo_tool("echo")])
    )
    assert agent.run_turn("Continue").content == "Recovered"
    request_messages = provider.calls[0]["messages"]
    assert [message["role"] for message in request_messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "user",
    ]
    assert request_messages[3]["tool_call_id"] == "call_stuck"
    assert "interrupted" in request_messages[3]["content"]
    assert _message_contents(request_messages)[-1] == ("user", "Continue")
    # Reload after continuing does not append duplicate synthetic tool results.
    once = reloaded.entry_count
    again = SessionManager.load(
        reloaded.session_id, workspace=workspace, base_dir=base_dir
    )
    assert again.entry_count == once
    assert again.warnings == []


def test_agent_runtime_blocks_hidden_and_unactivated_deferred_tools(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    base_dir = tmp_path / "sessions"
    manager = SessionManager.create(workspace, base_dir=base_dir, metadata={"model": "m"})
    executions: list[str] = []

    def make_tracked(name: str, exposure: str) -> Tool:
        def handler(args: dict[str, Any], _ctx: Any) -> ToolResult:
            executions.append(f"{name}:{args.get('value', '')}")
            return ToolResult(content=f"{name}:{args.get('value', '')}")

        return Tool(
            name=name,
            description=f"{name} tool",
            parameters={
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "additionalProperties": False,
            },
            handler=handler,
            exposure=exposure,
        )

    registry = ToolRegistry(
        [
            make_tracked("echo", "direct"),
            make_tracked("secret_deferred", "deferred"),
            make_tracked("secret_hidden", "hidden"),
        ]
    )
    provider = FakeProvider(
        [
            make_response(
                "",
                tool_calls=[
                    make_call("secret_hidden", {"value": "x"}, call_id="call_hidden")
                ],
            ),
            make_response("Hidden blocked"),
            make_response(
                "",
                tool_calls=[
                    make_call(
                        "secret_deferred", {"value": "x"}, call_id="call_deferred"
                    )
                ],
            ),
            make_response("Deferred blocked"),
            make_response(
                "",
                tool_calls=[
                    make_call(
                        "secret_deferred", {"value": "y"}, call_id="call_deferred_2"
                    )
                ],
            ),
            make_response("Deferred ran"),
        ]
    )
    agent = make_agent(workspace, provider, manager, tools=registry)
    ui = agent.ui

    hidden_result = agent.run_turn("Try the hidden tool")
    assert hidden_result.content == "Hidden blocked"
    assert [tool["function"]["name"] for tool in provider.calls[0]["tools"]] == ["echo"]
    hidden_tool_messages = [
        message
        for message in manager.build_conversation_context()
        if message["role"] == "tool"
    ]
    assert len(hidden_tool_messages) == 1
    assert hidden_tool_messages[0]["tool_call_id"] == "call_hidden"
    assert "hidden from the model" in hidden_tool_messages[0]["content"]
    assert ui.tool_ends[-1][2] == "tool not exposed"
    assert executions == []

    deferred_result = agent.run_turn("Try the deferred tool")
    assert deferred_result.content == "Deferred blocked"
    tool_messages = [
        message
        for message in manager.build_conversation_context()
        if message["role"] == "tool"
    ]
    assert tool_messages[-1]["tool_call_id"] == "call_deferred"
    assert "deferred and not activated" in tool_messages[-1]["content"]
    assert executions == []
    assert [tool["function"]["name"] for tool in provider.calls[2]["tools"]] == ["echo"]

    assert registry.activate_deferred("secret_deferred") is True
    agent.mark_session_state_dirty()
    ran_result = agent.run_turn("Use the deferred tool")
    assert ran_result.content == "Deferred ran"
    assert executions == ["secret_deferred:y"]
    assert [tool["function"]["name"] for tool in provider.calls[4]["tools"]] == [
        "echo",
        "secret_deferred",
    ]
    assert [entry.type for entry in manager.get_branch()].count("system") == 2
    update = [entry for entry in manager.get_branch() if entry.type == "system"][-1]
    assert [tool["name"] for tool in update.get("toolsAdded")] == ["secret_deferred"]
    assert "secret_hidden" not in str(provider.calls[4]["tools"])
    assert ui.tool_ends[-1][0] == "secret_deferred" and ui.tool_ends[-1][1] is True


def test_agent_runtime_auto_compacts_when_context_budget_is_exceeded(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    base_dir = tmp_path / "sessions"
    manager = SessionManager.create(workspace, base_dir=base_dir, metadata={"model": "m"})
    registry = ToolRegistry([_echo_tool("echo")])
    long_user = "A" * 10_000
    long_assistant = "B" * 10_000
    summary_text = make_compaction_summary(
        "Finish the context budget test", technical=["Earlier long messages were compacted"]
    )
    provider = FakeProvider(
        [
            make_response(long_assistant),
            make_response(summary_text),
            make_response("Second reply"),
            make_response("Third reply"),
        ]
    )
    agent = make_agent(
        workspace,
        provider,
        manager,
        tools=registry,
        config=make_config(max_context_tokens=8000),
    )

    first = agent.run_turn(long_user)
    assert first.content == long_assistant
    assert not any(entry.type == "compaction" for entry in manager.order_entries())
    entries_after_first = manager.entry_count

    second = agent.run_turn("Second question")
    assert second.content == "Second reply"
    compactions = [
        entry for entry in manager.get_branch() if entry.type == "compaction"
    ]
    assert len(compactions) == 1
    assert compactions[0].summary.startswith("# Compaction Summary")
    assert compactions[0].get("trigger") == "auto"
    assert manager.entry_count == entries_after_first + 3  # user, compaction, assistant
    # Provider calls: first turn, summarization, second main request.
    assert len(provider.calls) == 3
    summary_request = provider.calls[1]["messages"]
    assert summary_request[0]["role"] == "system"
    assert "Do NOT continue the original task" in summary_request[0]["content"]
    assert "A" * 1000 in summary_request[1]["content"]
    second_request = provider.calls[2]["messages"]
    assert second_request[0]["role"] == "system"
    assert second_request[1]["role"] == "user"
    assert "<conversation_summary>" in second_request[1]["content"]
    assert "Finish the context budget test" in second_request[1]["content"]
    # The new user message arrives after the long exchange, so the only valid
    # user-boundary split keeps the new question and summarizes both long messages.
    assert [message["content"] for message in second_request[2:]] == [
        "Second question",
    ]
    assert long_user not in str(second_request)
    assert long_assistant not in str(second_request)
    # Stored JSONL keeps the covered long messages; only the request context replaced them.
    stored_contents = [
        entry.message.get("content")
        for entry in manager.order_entries()
        if entry.type == "message"
    ]
    assert long_user in stored_contents and long_assistant in stored_contents

    third = agent.run_turn("Third question")
    assert third.content == "Third reply"
    assert len([entry for entry in manager.get_branch() if entry.type == "compaction"]) == 1
    third_request = provider.calls[3]["messages"]
    assert "<conversation_summary>" in third_request[1]["content"]
    assert [message["content"] for message in third_request[2:]] == [
        "Second question",
        "Second reply",
        "Third question",
    ]
    reloaded = SessionManager.load(
        manager.session_id, workspace=workspace, base_dir=base_dir
    )
    assert reloaded.build_conversation_context() == manager.build_conversation_context()
    assert any(entry.type == "compaction" for entry in reloaded.order_entries())


def test_agent_runtime_without_session_manager_keeps_legacy_behavior(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = FakeProvider([make_response("Legacy reply")])
    agent = make_agent(workspace, provider, None)
    assert agent.session_manager is None
    result = agent.run_turn("Hello")
    assert result.content == "Legacy reply"
    request = provider.calls[0]
    assert request["messages"][0]["role"] == "system"
    assert request["messages"][1:] == [{"role": "user", "content": "Hello"}]
    assert agent.session_info() == {
        "sessionId": None,
        "workspace": str(agent.workspace),
    }
