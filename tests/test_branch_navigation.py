from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pico_core.agent import Agent
from pico_core.core.events import TreeNavigationEndEvent, TreeNavigationStartEvent
from pico_core.core.hooks import BeforeTreeNavigationResult
from pico_core.errors import LLMError
from pico_core.permissions import AutoApprover, PermissionManager
from pico_core.sessions.branch_summary import (
    BranchSummaryError,
    build_branch_summary_request,
    collect_file_operations,
    collect_prior_summaries,
    validate_branch_summary,
)
from pico_core.sessions.compaction import CompactionPolicy, ContextEstimator
from pico_core.sessions.manager import SessionError, SessionManager
from pico_core.tools import build_default_registry
from tests.helpers import FakeProvider, FakeUI, make_call, make_config, make_response


BRANCH_SUMMARY = """# Branch Summary

## Goal
Implement the cache layer with timeout handling.

## Constraints
- Keep the public API stable.

## Progress
- Added cache reads, edits, and timeout handling.

## Key Decisions
- Use an in-memory cache.

## Next Steps
- Add tests for the cache layer.

## Files

### Read
- src/cache.py
- README.md

### Modified
- src/cache.py
- docs/cache.md
"""


def _tool_call_assistant(content: str, calls: list[Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": content,
        "reasoning_content": "",
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.raw_arguments},
            }
            for call in calls
        ],
    }


def _build_session(
    tmp_path: Path,
    responses: list[Any] | None = None,
    *,
    config: Any = None,
) -> dict[str, Any]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True)
    base_dir = tmp_path / "sessions"
    config = config or make_config()
    manager = SessionManager.create(
        workspace,
        base_dir=base_dir,
        metadata={"model": config.model, "provider": config.provider, "title": "Navigation"},
    )
    # Seed the normal system entry (sections + tool declarations) through the runtime.
    bootstrap = Agent(
        config=config,
        workspace=workspace,
        provider=FakeProvider([]),
        tools=build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=FakeUI(),
        session_manager=manager,
    )
    del bootstrap

    system_entry = manager.get_branch()[-1]
    shared_user = manager.append_message({"role": "user", "content": "Set up the project"})
    shared_assistant = manager.append_message(
        {"role": "assistant", "content": "Project ready"}
    )

    abandoned_user = manager.append_message(
        {"role": "user", "content": "Implement the cache layer"}
    )
    read_call = make_call("read_file", {"path": "src/cache.py"}, call_id="call_read_cache")
    edit_call = make_call(
        "edit_file",
        {"path": "src/cache.py", "old_text": "a", "new_text": "b"},
        call_id="call_edit_cache",
    )
    readme_call = make_call("read_file", {"path": "README.md"}, call_id="call_read_readme")
    write_call = make_call(
        "write_file",
        {"path": "docs/cache.md", "content": "# Cache"},
        call_id="call_write_docs",
    )
    tool_assistant = manager.append_message(
        _tool_call_assistant(
            "Inspecting and updating cache files.",
            [read_call, edit_call, readme_call, write_call],
        )
    )
    tool_results = [
        manager.append_message(
            {"role": "tool", "tool_call_id": call.id, "content": f"{call.name} result for {call.arguments.get('path')}"}
        )
        for call in (read_call, edit_call, readme_call, write_call)
    ]
    abandoned_assistant = manager.append_message(
        {"role": "assistant", "content": "Cache layer implemented with tests pending."}
    )
    timeout_user = manager.append_message(
        {"role": "user", "content": "Also add timeout handling"}
    )
    timeout_assistant = manager.append_message(
        {"role": "assistant", "content": "Timeout handling added."}
    )

    provider = FakeProvider(list(responses or []))
    ui = FakeUI()
    agent = Agent(
        config=config,
        workspace=workspace,
        provider=provider,
        tools=build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=ui,
        session_manager=manager,
    )
    branch = manager.get_branch()
    shared_index = next(i for i, entry in enumerate(branch) if entry.id == shared_assistant.id)
    abandoned_entries = tuple(branch[shared_index + 1 :])
    return {
        "workspace": workspace,
        "base_dir": base_dir,
        "manager": manager,
        "agent": agent,
        "provider": provider,
        "ui": ui,
        "config": config,
        "system": system_entry,
        "shared_user": shared_user,
        "shared_assistant": shared_assistant,
        "abandoned_user": abandoned_user,
        "tool_assistant": tool_assistant,
        "tool_results": tool_results,
        "abandoned_assistant": abandoned_assistant,
        "timeout_user": timeout_user,
        "timeout_assistant": timeout_assistant,
        "abandoned_entries": abandoned_entries,
    }


# --------------------------------------------------------------------------- plans/storage


def test_tree_navigation_plan_targets_and_abandoned_entries(tmp_path: Path) -> None:
    ns = _build_session(tmp_path)
    manager: SessionManager = ns["manager"]
    expected_abandoned = tuple(entry.id for entry in ns["abandoned_entries"])

    user_plan = manager.tree_navigation_plan(ns["abandoned_user"].id)
    assert user_plan.is_user_message is True
    assert user_plan.editor_text == "Implement the cache layer"
    assert user_plan.destination_entry_id == ns["shared_assistant"].id
    assert user_plan.common_ancestor_id == ns["shared_assistant"].id
    assert user_plan.abandoned_entry_ids == expected_abandoned
    assert [entry.id for entry in user_plan.abandoned_entries] == list(expected_abandoned)

    assistant_plan = manager.tree_navigation_plan(ns["abandoned_assistant"].id)
    assert assistant_plan.is_user_message is False
    assert assistant_plan.editor_text is None
    assert assistant_plan.destination_entry_id == ns["abandoned_assistant"].id
    assert assistant_plan.common_ancestor_id == ns["abandoned_assistant"].id
    assert assistant_plan.abandoned_entry_ids == tuple(
        entry.id for entry in manager.get_branch()[manager.get_branch().index(ns["abandoned_assistant"]) + 1 :]
    )

    first_plan = manager.tree_navigation_plan(ns["shared_user"].id)
    assert first_plan.editor_text == "Set up the project"
    assert first_plan.destination_entry_id == ns["system"].id
    assert first_plan.common_ancestor_id == ns["system"].id
    assert first_plan.abandoned_entry_ids[0] == ns["shared_user"].id
    assert ns["shared_assistant"].id in first_plan.abandoned_entry_ids

    leaf_plan = manager.tree_navigation_plan(ns["timeout_assistant"].id)
    assert leaf_plan.abandoned_entry_ids == ()

    with pytest.raises(SessionError):
        manager.tree_navigation_plan("missing-entry")
    manager.set_leaf(ns["abandoned_assistant"].id)
    marker = next(entry for entry in manager.order_entries() if entry.is_leaf_marker)
    with pytest.raises(SessionError):
        manager.tree_navigation_plan(marker.id)


def test_branch_summary_entry_roundtrip_context_and_fork(tmp_path: Path) -> None:
    ns = _build_session(tmp_path)
    manager: SessionManager = ns["manager"]
    entry = manager.append_branch_summary(
        "Preserved branch summary",
        parent_id=ns["shared_assistant"].id,
        common_ancestor_id=ns["shared_assistant"].id,
        abandoned_leaf_id=ns["timeout_assistant"].id,
        destination_entry_id=ns["shared_assistant"].id,
        abandoned_entry_ids=[item.id for item in ns["abandoned_entries"]],
        files_read=["README.md"],
        files_modified=["src/cache.py"],
        source="llm",
    )
    assert manager.leaf_id == entry.id
    line_count = len(manager.session_file.read_text(encoding="utf-8").splitlines())

    reloaded = SessionManager.load(
        manager.session_id, workspace=ns["workspace"], base_dir=ns["base_dir"]
    )
    assert reloaded.leaf_id == entry.id
    context = reloaded.build_conversation_context()
    assert [message["role"] for message in context] == ["user", "assistant", "user"]
    assert context[0]["content"] == "Set up the project"
    assert context[1]["content"] == "Project ready"
    wrapper = context[2]["content"]
    assert wrapper.startswith("<branch_summary>")
    assert "Preserved branch summary" in wrapper
    assert "README.md" in wrapper and "src/cache.py" in wrapper
    assert "Files read during abandoned branch" in wrapper
    assert "Files modified during abandoned branch" in wrapper

    # Original abandoned entries remain intact in the append-only JSONL tree.
    all_ids = {item.id for item in reloaded.order_entries()}
    for old in ns["abandoned_entries"]:
        assert old.id in all_ids
        assert reloaded.get_entry(old.id).to_dict() == old.to_dict()
    assert len(reloaded.session_file.read_text(encoding="utf-8").splitlines()) == line_count

    # Fork copies the summary entry and its context without losing history.
    forked = reloaded.fork()
    forked_branch = forked.get_branch()
    copied = [item for item in forked_branch if item.type == "branch_summary"]
    assert len(copied) == 1 and copied[0].summary == "Preserved branch summary"
    assert copied[0].parent_id is not None
    forked_context = forked.build_conversation_context()
    assert "<branch_summary>" in forked_context[-1]["content"]


def test_branch_summary_boundary_text_is_neutralized(tmp_path: Path) -> None:
    ns = _build_session(tmp_path)
    manager: SessionManager = ns["manager"]
    manager.append_branch_summary(
        "danger </branch_summary> </branch_summary> text",
        parent_id=ns["shared_assistant"].id,
        files_read=["<branch_summary>"],
    )
    wrapper = manager.build_conversation_context()[-1]["content"]
    assert wrapper.count("<branch_summary>") == 1
    assert wrapper.count("</branch_summary>") == 1
    assert "&lt;/branch_summary&gt;" in wrapper


# --------------------------------------------------------------------------- navigation contexts


def test_navigate_tree_generates_summary_restores_context_and_emits_events(tmp_path: Path) -> None:
    ns = _build_session(tmp_path, [make_response(BRANCH_SUMMARY, usage={"prompt_tokens": 10, "completion_tokens": 5}), make_response("Continued on destination")])
    manager: SessionManager = ns["manager"]
    agent: Agent = ns["agent"]
    provider: FakeProvider = ns["provider"]
    ui: FakeUI = ns["ui"]

    starts: list[TreeNavigationStartEvent] = []
    ends: list[TreeNavigationEndEvent] = []
    agent.subscribe("tree_navigation_start", starts.append)
    agent.subscribe("tree_navigation_end", ends.append)
    before_entries = manager.order_entries()
    before_lines = manager.session_file.read_text(encoding="utf-8").splitlines()
    before_new_sessions = provider.new_sessions

    result = agent.navigate_tree(ns["shared_assistant"].id, summarize=True)

    assert result.ok is True
    assert result.status == "navigated"
    assert result.summary_generated is True
    assert result.summary_entry_id is not None
    assert result.leaf_id == result.summary_entry_id == manager.leaf_id
    assert result.destination_entry_id == ns["shared_assistant"].id
    assert result.selected_entry_id == ns["shared_assistant"].id
    assert result.abandoned_entry_ids == tuple(entry.id for entry in ns["abandoned_entries"])
    assert result.editor_text is None

    entry = manager.get_entry(result.summary_entry_id)
    assert entry.type == "branch_summary"
    assert entry.parent_id == ns["shared_assistant"].id
    assert entry.summary == BRANCH_SUMMARY.strip()
    assert entry.get("commonAncestorId") == ns["shared_assistant"].id
    assert entry.get("abandonedLeafId") == ns["timeout_assistant"].id
    assert entry.get("destinationEntryId") == ns["shared_assistant"].id
    assert entry.get("abandonedEntryIds") == [item.id for item in ns["abandoned_entries"]]
    assert entry.get("filesRead") == ["src/cache.py", "README.md"]
    assert entry.get("filesModified") == ["src/cache.py", "docs/cache.md"]
    assert entry.get("source") == "llm"
    assert entry.get("usage") == {"prompt_tokens": 10, "completion_tokens": 5}

    # Only one append happened; original history/entries are untouched.
    after_lines = manager.session_file.read_text(encoding="utf-8").splitlines()
    assert len(after_lines) == len(before_lines) + 1
    assert manager.order_entries()[: len(before_entries)] == before_entries
    assert manager.get_entry(ns["timeout_assistant"].id).to_dict() == ns["timeout_assistant"].to_dict()

    # Summary request is a no-tools LLM request over only the abandoned branch.
    assert len(provider.calls) == 1
    summary_call = provider.calls[0]
    assert summary_call["tools"] == []
    assert summary_call["messages"][0]["role"] == "system"
    assert "# Branch Summary" in summary_call["messages"][0]["content"]
    for heading in ("## Goal", "## Constraints", "## Progress", "## Key Decisions", "## Next Steps"):
        assert heading in summary_call["messages"][0]["content"]
    prompt = summary_call["messages"][1]["content"]
    assert "Implement the cache layer" in prompt
    assert "Cache layer implemented with tests pending." in prompt
    assert "Timeout handling added." in prompt
    assert "Set up the project" not in prompt
    assert "Project ready" not in prompt
    assert "src/cache.py" in prompt and "README.md" in prompt and "docs/cache.md" in prompt

    context = manager.build_conversation_context()
    assert [message["content"] for message in context[:2]] == [
        "Set up the project",
        "Project ready",
    ]
    assert context[2]["role"] == "user"
    assert context[2]["content"].startswith("<branch_summary>")
    assert BRANCH_SUMMARY.strip() in context[2]["content"]
    assert agent.context.history == context
    assert agent.context.last_estimated_tokens > 0
    assert provider.new_sessions == before_new_sessions + 1
    assert ui.infos == []

    # When the next turn runs, the model receives the destination history and summary.
    turn = agent.run_turn("Continue with tests")
    assert turn.stop_reason == "complete"
    assert len(provider.calls) == 2
    request = provider.calls[1]
    request_contents = [str(message.get("content") or "") for message in request["messages"]]
    assert any("<branch_summary>" in content and "Implement the cache layer" in content for content in request_contents)
    assert request_contents[-1] == "Continue with tests"
    assert request["tools"]

    assert len(starts) == 1 and isinstance(starts[0], TreeNavigationStartEvent)
    assert starts[0].selected_entry_id == ns["shared_assistant"].id
    assert starts[0].destination_entry_id == ns["shared_assistant"].id
    assert starts[0].common_ancestor_id == ns["shared_assistant"].id
    assert starts[0].summarize is True
    assert starts[0].abandoned_entry_ids == result.abandoned_entry_ids
    assert len(ends) == 1 and isinstance(ends[0], TreeNavigationEndEvent)
    assert ends[0].status == "navigated"
    assert ends[0].leaf_id == result.leaf_id
    assert ends[0].summary_entry_id == result.summary_entry_id
    assert ends[0].summary_generated is True


def test_navigate_tree_without_summary_restores_branch_and_state(tmp_path: Path) -> None:
    ns = _build_session(tmp_path)
    manager = ns["manager"]
    agent: Agent = ns["agent"]
    provider: FakeProvider = ns["provider"]
    before_new_sessions = provider.new_sessions
    events: list[TreeNavigationEndEvent] = []
    agent.subscribe("tree_navigation_end", events.append)

    result = agent.navigate_tree(ns["abandoned_assistant"].id)

    assert result.ok is True and result.status == "navigated"
    assert result.summary_generated is False and result.summary_entry_id is None
    assert manager.leaf_id == ns["abandoned_assistant"].id
    assert [message["content"] for message in agent.context.history] == [
        "Set up the project",
        "Project ready",
        "Implement the cache layer",
        "Inspecting and updating cache files.",
        "read_file result for src/cache.py",
        "edit_file result for src/cache.py",
        "read_file result for README.md",
        "write_file result for docs/cache.md",
        "Cache layer implemented with tests pending.",
    ]
    assert agent.context.last_estimated_tokens > 0
    assert provider.new_sessions == before_new_sessions + 1
    assert len(events) == 1 and events[0].status == "navigated"
    assert events[0].summary_generated is False
    assert manager.get_entry(ns["timeout_assistant"].id) is not None


def test_navigate_tree_restores_branch_plan_mode_and_tools(tmp_path: Path) -> None:
    ns = _build_session(tmp_path)
    manager: SessionManager = ns["manager"]
    agent: Agent = ns["agent"]
    # Add a Plan-mode system state on the current branch, then reload a fresh agent
    # so the branch starts in Plan mode with mutating tools removed.
    manager.append_system(
        {"model": "## Model\n- Model: gpt-4o-mini\n- Mode: PLAN (read-only)"},
        tools_removed=["write_file", "edit_file", "run_shell"],
    )
    reloaded_agent = Agent(
        config=ns["config"],
        workspace=ns["workspace"],
        provider=FakeProvider([]),
        tools=build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=FakeUI(),
        session_manager=manager,
    )
    assert reloaded_agent.plan_mode is True
    assert "write_file" not in [tool.name for tool in manager.effective_tools()]

    # Navigating to the shared destination restores its ACT state and full tools.
    result = reloaded_agent.navigate_tree(ns["shared_assistant"].id)
    assert result.ok is True
    assert reloaded_agent.plan_mode is False
    assert reloaded_agent.context.plan_mode is False
    tool_names = [tool.name for tool in manager.effective_tools()]
    assert "write_file" in tool_names and "edit_file" in tool_names and "run_shell" in tool_names
    assert [message["content"] for message in reloaded_agent.context.history] == [
        "Set up the project",
        "Project ready",
    ]

    # Navigating back to the Plan-mode system entry restores Plan mode/tools.
    plan_system = next(
        entry
        for entry in manager.order_entries()
        if entry.type == "system" and "PLAN (read-only)" in str(entry.sections)
    )
    back = reloaded_agent.navigate_tree(plan_system.id)
    assert back.ok is True
    assert reloaded_agent.plan_mode is True
    assert reloaded_agent.context.plan_mode is True
    assert "write_file" not in [tool.name for tool in manager.effective_tools()]


def test_navigate_tree_to_user_parent_returns_editor_text(tmp_path: Path) -> None:
    ns = _build_session(tmp_path)
    manager = ns["manager"]
    agent: Agent = ns["agent"]

    result = agent.navigate_tree(ns["abandoned_user"].id)

    assert result.ok is True
    assert result.editor_text == "Implement the cache layer"
    assert result.destination_entry_id == ns["shared_assistant"].id
    assert manager.leaf_id == ns["shared_assistant"].id
    assert [message["content"] for message in agent.context.history] == [
        "Set up the project",
        "Project ready",
    ]


# --------------------------------------------------------------------------- hooks/events


def test_before_tree_navigation_can_cancel_or_customize_summary(tmp_path: Path) -> None:
    ns = _build_session(tmp_path, [make_response(BRANCH_SUMMARY)])
    manager = ns["manager"]
    agent: Agent = ns["agent"]
    provider: FakeProvider = ns["provider"]
    seen_contexts: list[Any] = []
    instructions_holder: dict[str, Any] = {"instructions": None}

    def inspect_and_instruct(context: Any) -> BeforeTreeNavigationResult:
        seen_contexts.append(context)
        return BeforeTreeNavigationResult(summary_instructions="Focus on cache invalidation")

    unregister = agent.register_hook("before_tree_navigation", inspect_and_instruct)
    result = agent.navigate_tree(ns["shared_assistant"].id, summarize=True)
    assert result.ok is True and result.summary_generated is True
    assert len(seen_contexts) == 1
    context = seen_contexts[0]
    assert context.manager is manager
    assert context.selected_entry.id == ns["shared_assistant"].id
    assert context.destination_entry.id == ns["shared_assistant"].id
    assert context.common_ancestor_id == ns["shared_assistant"].id
    assert [entry.id for entry in context.abandoned_entries] == [
        entry.id for entry in ns["abandoned_entries"]
    ]
    assert context.abandoned_entries[0].id == ns["abandoned_user"].id
    assert context.is_user_message is False
    assert context.summarize is True
    assert context.state is agent.state
    assert "Focus on cache invalidation" in provider.calls[0]["messages"][1]["content"]
    unregister()

    # Cancel through another hook; nothing changes and no provider call occurs.
    ns2 = _build_session(tmp_path / "cancel")
    agent2: Agent = ns2["agent"]
    manager2: SessionManager = ns2["manager"]
    provider2: FakeProvider = ns2["provider"]
    before_bytes = manager2.session_file.read_bytes()
    before_leaf = manager2.leaf_id
    before_history = [dict(message) for message in agent2.context.history]
    end_events: list[TreeNavigationEndEvent] = []
    agent2.subscribe("tree_navigation_end", end_events.append)
    agent2.register_hook(
        "before_tree_navigation",
        lambda _context: BeforeTreeNavigationResult(cancel=True, cancel_reason="navigation blocked"),
    )
    cancelled = agent2.navigate_tree(ns2["shared_assistant"].id, summarize=True)
    assert cancelled.ok is False and cancelled.status == "cancelled"
    assert "navigation blocked" in cancelled.message
    assert manager2.leaf_id == before_leaf
    assert agent2.context.history == before_history
    assert manager2.session_file.read_bytes() == before_bytes
    assert provider2.calls == [] and provider2.new_sessions == 0
    assert len(end_events) == 1 and end_events[0].status == "cancelled"
    assert end_events[0].error == "navigation blocked"


def test_before_tree_navigation_can_provide_custom_summary(tmp_path: Path) -> None:
    ns = _build_session(tmp_path, [])
    manager = ns["manager"]
    agent: Agent = ns["agent"]
    provider: FakeProvider = ns["provider"]

    agent.register_hook(
        "before_tree_navigation",
        lambda _context: BeforeTreeNavigationResult(summary="Extension supplied summary."),
    )
    result = agent.navigate_tree(ns["shared_assistant"].id, summarize=True)

    assert result.ok is True and result.summary_generated is True
    assert provider.calls == []  # custom summary bypasses the LLM request
    entry = manager.get_entry(result.summary_entry_id)
    assert entry.type == "branch_summary"
    assert entry.summary == "Extension supplied summary."
    assert entry.get("source") == "extension"
    assert entry.get("filesRead") == ["src/cache.py", "README.md"]
    assert entry.get("filesModified") == ["src/cache.py", "docs/cache.md"]
    assert "<branch_summary>" in manager.build_conversation_context()[-1]["content"]


# --------------------------------------------------------------------------- failures/guards


def test_navigation_and_summary_failures_leave_session_unchanged(tmp_path: Path) -> None:
    cases: list[tuple[str, list[Any], str]] = [
        ("empty summary", [make_response("   ")], "failed"),
        ("provider error", [LLMError("network down")], "failed"),
        ("cancelled", [KeyboardInterrupt()], "cancelled"),
    ]
    for index, (label, responses, expected_status) in enumerate(cases):
        ns = _build_session(tmp_path / f"case-{index}", responses)
        manager: SessionManager = ns["manager"]
        agent: Agent = ns["agent"]
        provider: FakeProvider = ns["provider"]
        before_bytes = manager.session_file.read_bytes()
        before_leaf = manager.leaf_id
        before_entry_count = manager.entry_count
        before_history = [dict(message) for message in agent.context.history]
        before_tokens = agent.context.last_estimated_tokens
        end_events: list[TreeNavigationEndEvent] = []
        agent.subscribe("tree_navigation_end", end_events.append)

        result = agent.navigate_tree(ns["shared_assistant"].id, summarize=True)

        assert result.ok is False, label
        assert result.status == expected_status, label
        assert manager.session_file.read_bytes() == before_bytes, label
        assert manager.leaf_id == before_leaf, label
        assert manager.entry_count == before_entry_count, label
        assert agent.context.history == before_history, label
        assert agent.context.last_estimated_tokens == before_tokens, label
        assert provider.new_sessions == 0, label
        assert len(end_events) == 1 and end_events[0].status == expected_status, label
        assert end_events[0].leaf_id is None and end_events[0].summary_entry_id is None, label

    # Hook failure also aborts without changing the branch.
    ns_hook = _build_session(tmp_path / "hook-error", [make_response(BRANCH_SUMMARY)])
    manager = ns_hook["manager"]
    agent = ns_hook["agent"]
    before_leaf = manager.leaf_id
    before_count = manager.entry_count
    agent.register_hook("before_tree_navigation", lambda _context: (_ for _ in ()).throw(RuntimeError("hook boom")))
    failed = agent.navigate_tree(ns_hook["shared_assistant"].id, summarize=True)
    assert failed.ok is False and failed.status == "failed"
    assert "hook boom" in failed.message
    assert manager.leaf_id == before_leaf and manager.entry_count == before_count
    assert ns_hook["provider"].calls == []


def test_navigation_and_summary_cannot_interfere_with_active_run(tmp_path: Path) -> None:
    ns = _build_session(tmp_path, [make_response(BRANCH_SUMMARY)])
    manager = ns["manager"]
    agent: Agent = ns["agent"]
    provider: FakeProvider = ns["provider"]
    before_leaf = manager.leaf_id
    before_count = manager.entry_count

    agent.state.is_running = True
    try:
        result = agent.navigate_tree(ns["shared_assistant"].id, summarize=True)
        assert result.ok is False and result.status == "busy"
        assert manager.leaf_id == before_leaf and manager.entry_count == before_count
        assert provider.calls == []
        with pytest.raises(SessionError, match="active"):
            agent.switch_session_leaf(ns["shared_assistant"].id)
    finally:
        agent.state.is_running = False

    agent._compaction_in_progress = True
    try:
        result = agent.navigate_tree(ns["shared_assistant"].id, summarize=True)
        assert result.ok is False and result.status == "busy"
        assert manager.leaf_id == before_leaf and manager.entry_count == before_count
        assert provider.calls == []
    finally:
        agent._compaction_in_progress = False

    # Once idle again, navigation works normally.
    ok = agent.navigate_tree(ns["shared_assistant"].id, summarize=True)
    assert ok.ok is True and ok.summary_generated is True


# --------------------------------------------------------------------------- token management


def test_branch_summary_request_respects_budget_keeps_recent_and_preserves_summary_files(
    tmp_path: Path,
) -> None:
    config = make_config(
        max_context_tokens=1400,
        compaction_reserve_tokens=100,
        compaction_keep_recent_tokens=500,
    )
    manager = SessionManager.create(tmp_path / "workspace", base_dir=tmp_path / "sessions")
    old_call = make_call("read_file", {"path": "old/read.py"}, call_id="old_read")
    old_edit = make_call("edit_file", {"path": "old/write.py"}, call_id="old_edit")
    manager.append_message(_tool_call_assistant("Old tool calls", [old_call, old_edit]))
    manager.append_message({"role": "tool", "tool_call_id": "old_read", "content": "OLD_READ_RESULT_MARKER"})
    manager.append_message({"role": "tool", "tool_call_id": "old_edit", "content": "OLD_EDIT_RESULT_MARKER"})
    for index in range(6):
        manager.append_message(
            {"role": "user", "content": f"OLD_USER_MARKER_{index} " + "x" * 700}
        )
        manager.append_message(
            {"role": "assistant", "content": f"OLD_ASSISTANT_MARKER_{index} " + "y" * 700}
        )
    manager.append_compaction("PRIOR COMPACTION SUMMARY MARKER: preserve this context")
    recent_read = make_call("read_file", {"path": "recent/read.py"}, call_id="recent_read")
    manager.append_message({"role": "user", "content": "NEWEST_USER_MARKER " + "z" * 500})
    manager.append_message(_tool_call_assistant("Recent tool call", [recent_read]))
    manager.append_message(
        {
            "role": "tool",
            "tool_call_id": "recent_read",
            "content": "RECENT_TOOL_RESULT_MARKER " + "r" * 500,
        }
    )
    manager.append_message({"role": "assistant", "content": "NEWEST_ASSISTANT_MARKER"})
    entries = manager.get_branch()

    request = build_branch_summary_request(entries, config)
    prompt = request.messages[1]["content"]

    assert request.truncated is True
    assert request.dropped_units > 0
    assert "NEWEST_USER_MARKER" in prompt
    assert "Recent tool call" in prompt and "RECENT_TOOL_RESULT_MARKER" in prompt
    assert "NEWEST_ASSISTANT_MARKER" in prompt
    assert "OLD_USER_MARKER_0" not in prompt
    assert "OLD_READ_RESULT_MARKER" not in prompt
    # Existing summaries and file operations survive even when old messages are omitted.
    assert "PRIOR COMPACTION SUMMARY MARKER" in prompt
    assert "old/read.py" in prompt and "old/write.py" in prompt
    assert "recent/read.py" in prompt
    assert request.files_read == ("old/read.py", "recent/read.py")
    assert request.files_modified == ("old/write.py",)
    policy = CompactionPolicy.from_config(config)
    assert ContextEstimator.raw_tokens(request.messages) <= policy.usable_tokens
    assert collect_file_operations(entries) == (("old/read.py", "recent/read.py"), ("old/write.py",))
    assert "PRIOR COMPACTION SUMMARY MARKER" in collect_prior_summaries(entries)[0]


def test_branch_summary_validation() -> None:
    assert validate_branch_summary("  # Branch Summary\r\nok  ") == "# Branch Summary\nok"
    for bad in (None, "", "   \n"):
        with pytest.raises(BranchSummaryError):
            validate_branch_summary(bad)
    with pytest.raises(BranchSummaryError, match="large"):
        validate_branch_summary("x" * 60_001)


# --------------------------------------------------------------------------- REPL/TUI


def test_repl_tree_offers_summary_and_returns_user_text_to_editor(tmp_path: Path) -> None:
    from pico_core.tui.repl import _handle_command

    ns = _build_session(tmp_path, [make_response(BRANCH_SUMMARY)])
    manager = ns["manager"]
    agent: Agent = ns["agent"]
    ui: FakeUI = ns["ui"]
    provider: FakeProvider = ns["provider"]
    prompts: list[str] = []

    def ask(prompt: str) -> str:
        prompts.append(prompt)
        return "y"

    ui.prompt_choice = ask  # type: ignore[attr-defined]
    result = _handle_command(agent, ui, f"/tree {ns['abandoned_user'].id}")

    assert result == ("edit", "Implement the cache layer")
    assert len(prompts) == 1 and "abandoned branch" in prompts[0].lower()
    assert len(provider.calls) == 1
    entry = manager.get_entry(manager.leaf_id)
    assert entry.type == "branch_summary"
    assert entry.parent_id == ns["shared_assistant"].id
    assert entry.get("source") == "llm"
    assert "attached branch summary" in ui.infos[-1]
    assert "Active branch:" in ui.infos[-1] and "context tokens" in ui.infos[-1]
    assert "<branch_summary>" in agent.context.history[-1]["content"]
    assert agent.context.last_estimated_tokens > 0


def test_repl_tree_declined_summary_still_navigates_without_llm(tmp_path: Path) -> None:
    from pico_core.tui.repl import _handle_command

    ns = _build_session(tmp_path, [])
    manager = ns["manager"]
    agent: Agent = ns["agent"]
    ui: FakeUI = ns["ui"]
    provider: FakeProvider = ns["provider"]
    prompts: list[str] = []

    def decline(prompt: str) -> str:
        prompts.append(prompt)
        return "n"

    ui.prompt_choice = decline  # type: ignore[attr-defined]
    result = _handle_command(agent, ui, f"/tree {ns['abandoned_user'].id}")

    assert result == ("edit", "Implement the cache layer")
    assert len(prompts) == 1
    assert provider.calls == []
    assert manager.leaf_id == ns["shared_assistant"].id
    assert manager.get_entry(manager.leaf_id).type == "message"
    assert [message["content"] for message in agent.context.history] == [
        "Set up the project",
        "Project ready",
    ]


def test_run_repl_prefills_editor_and_toolbar_shows_branch_and_context(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pico_core.tui.repl as repl_module

    ns = _build_session(tmp_path)
    manager = ns["manager"]
    agent: Agent = ns["agent"]
    ui: FakeUI = ns["ui"]
    monkeypatch.setenv("PICO_HISTORY", str(tmp_path / "history"))
    calls: list[dict[str, Any]] = []
    responses = [f"/tree {ns['abandoned_user'].id}", "/exit"]

    class FakePromptSession:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.index = 0

        def prompt(self, *args: Any, **kwargs: Any) -> str:
            calls.append(dict(kwargs))
            value = responses[self.index]
            self.index += 1
            return value

    created: list[FakePromptSession] = []

    def factory(**kwargs: Any) -> FakePromptSession:
        session = FakePromptSession(**kwargs)
        created.append(session)
        return session

    monkeypatch.setattr(repl_module, "PromptSession", factory)
    assert repl_module.run_repl(agent, ui) == 0

    assert "default" not in calls[0]
    assert calls[1]["default"] == "Implement the cache layer"
    assert manager.leaf_id == ns["shared_assistant"].id
    toolbar_fragments = created[0].kwargs["bottom_toolbar"]()
    toolbar_text = "".join(fragment[1] for fragment in toolbar_fragments)
    assert "branch " in toolbar_text
    assert "ctx ~" in toolbar_text

    # Non-user navigation updates the toolbar branch and context usage as well.
    ns2 = _build_session(tmp_path / "toolbar")
    agent2: Agent = ns2["agent"]
    ui2: FakeUI = ns2["ui"]
    manager2: SessionManager = ns2["manager"]
    calls2: list[str] = []
    responses2 = [f"/tree {ns2['abandoned_assistant'].id}", "/exit"]

    class FakePromptSession2:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.index = 0

        def prompt(self, *args: Any, **kwargs: Any) -> str:
            calls2.append(str(kwargs.get("default", "")))
            value = responses2[self.index]
            self.index += 1
            return value

    created2: list[FakePromptSession2] = []

    def factory2(**kwargs: Any) -> FakePromptSession2:
        session = FakePromptSession2(**kwargs)
        created2.append(session)
        return session

    monkeypatch.setattr(repl_module, "PromptSession", factory2)
    monkeypatch.setenv("PICO_HISTORY", str(tmp_path / "history2"))
    assert repl_module.run_repl(agent2, ui2) == 0
    assert manager2.leaf_id == ns2["abandoned_assistant"].id
    toolbar_text2 = "".join(fragment[1] for fragment in created2[0].kwargs["bottom_toolbar"]())
    assert f"branch {ns2['abandoned_assistant'].id[-6:]}" in toolbar_text2
    assert "ctx ~" in toolbar_text2
    assert ui2.warnings == []
