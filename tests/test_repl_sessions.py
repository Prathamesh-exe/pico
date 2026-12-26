from __future__ import annotations

from pathlib import Path
from typing import Any

from pico_core.agent import Agent
from pico_core.permissions import AutoApprover, PermissionManager
from pico_core.tui.repl import _handle_command, _run_turn
from pico_core.sessions.manager import SessionManager
from pico_core.tools import build_default_registry
from tests.helpers import (
    FakeProvider,
    FakeUI,
    make_compaction_summary,
    make_config,
    make_response,
)


def make_session_agent(
    tmp_path: Path, responses: list[Any] | None = None
) -> tuple[Agent, FakeProvider, FakeUI, SessionManager, Path]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    base_dir = tmp_path / "sessions"
    manager = SessionManager.create(
        workspace,
        base_dir=base_dir,
        metadata={
            "model": "gpt-4o-mini",
            "provider": "openai",
            "title": "Repl session",
        },
    )
    provider = FakeProvider(responses or [])
    ui = FakeUI()
    agent = Agent(
        config=make_config(),
        workspace=workspace,
        provider=provider,
        tools=build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=ui,
        session_manager=manager,
    )
    return agent, provider, ui, manager, base_dir


def test_repl_session_and_sessions_commands(tmp_path: Path) -> None:
    agent, _provider, ui, manager, _base = make_session_agent(tmp_path)

    assert _handle_command(agent, ui, "/session") == ("handled", None)
    title, rows = ui.kv_tables[-1]
    table = dict(rows)
    assert title == "Session"
    assert table["session"] == manager.session_id
    assert table["path"] == str(manager.session_file)
    assert table["workspace"] == str(agent.workspace)
    assert table["leaf"] == manager.leaf_id
    assert table["entries"] == "2 (2 on active branch)"
    assert table["model"] == "gpt-4o-mini"
    assert table["provider"] == "openai"

    assert _handle_command(agent, ui, "/sessions") == ("handled", None)
    title, rows = ui.kv_tables[-1]
    assert title == "Sessions"
    assert len(rows) == 1
    assert rows[0][0] == "1."
    assert manager.session_id in rows[0][1]
    assert "Repl session" in rows[0][1]
    assert "gpt-4o-mini" in rows[0][1]
    assert "/resume" in ui.infos[-1]

    # Legacy facade without a session manager gives a useful message.
    plain_ui = FakeUI()
    plain_provider = FakeProvider([])
    plain_workspace = tmp_path / "plain"
    plain_workspace.mkdir()
    plain_agent = Agent(
        config=make_config(),
        workspace=plain_workspace,
        provider=plain_provider,
        tools=build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=plain_ui,
    )
    assert _handle_command(plain_agent, plain_ui, "/session") == ("handled", None)
    assert "No active persistent session" in plain_ui.warnings[-1]
    assert _handle_command(plain_agent, plain_ui, "/tree") == ("handled", None)
    assert "No active persistent session" in plain_ui.warnings[-1]
    assert _handle_command(plain_agent, plain_ui, "/compact") == ("handled", None)
    assert "No active session" in plain_ui.warnings[-1]


def test_repl_tree_fork_new_resume_and_session_switching(tmp_path: Path) -> None:
    agent, _provider, ui, original, base_dir = make_session_agent(
        tmp_path,
        [
            make_response("Answer one"),
            make_response("Branch answer"),
            make_response("Fork answer"),
            make_response("Fresh answer"),
        ],
    )
    original_id = original.session_id
    original_file = original.session_file

    _run_turn(agent, ui, "First question")
    assert original.entry_count == 4
    first_user = next(
        entry
        for entry in original.get_branch()
        if entry.type == "message" and entry.message["role"] == "user"
    )
    first_assistant = original.get_branch()[-1]

    # /tree displays entries with the active branch marked and supports index selection.
    assert _handle_command(agent, ui, "/tree") == ("handled", None)
    title, rows = ui.kv_tables[-1]
    assert title == "Session tree"
    labels = [label for label, _text in rows]
    assert labels == ["1.", "2.", "3.", "4."]
    texts = [text for _label, text in rows]
    assert "[session]" in texts[0] and "[leaf]" not in texts[0]
    assert "[system]" in texts[1]
    assert "[message]" in texts[2] and "user: First question" in texts[2]
    assert (
        "[message]" in texts[3]
        and "assistant: Answer one" in texts[3]
        and "[leaf]" in texts[3]
    )
    assert all(text.startswith("*") for text in texts)
    assert "/tree <number|entry-id>" in ui.infos[-1]

    # Select the user message (entry 3) and continue on a separate branch.
    assert _handle_command(agent, ui, "/tree 3") == ("handled", None)
    assert original.leaf_id == first_user.id
    assert agent.context.history == [{"role": "user", "content": "First question"}]
    assert "Selected entry" in ui.infos[-1]
    _run_turn(agent, ui, "Branch question")
    branch_context = original.build_conversation_context()
    assert [message["content"] for message in branch_context] == [
        "First question",
        "Branch question",
        "Branch answer",
    ]
    # The old assistant entry is preserved as a child of the same user message.
    assert set(original.get_children(first_user.id)) >= {first_assistant.id}
    assert original.leaf_id != first_assistant.id

    assert _handle_command(agent, ui, "/tree 999") == ("handled", None)
    assert "Unknown tree entry" in ui.warnings[-1]
    assert _handle_command(agent, ui, "/tree missing") == ("handled", None)
    assert "Unknown tree entry" in ui.warnings[-1]

    # Selecting an entry by explicit id also works.
    assert _handle_command(agent, ui, f"/tree {first_assistant.id}") == ("handled", None)
    assert original.leaf_id == first_assistant.id
    assert [m["content"] for m in agent.context.history] == [
        "First question",
        "Answer one",
    ]
    assert _handle_command(agent, ui, f"/tree {first_user.id}") == ("handled", None)
    assert [m["content"] for m in agent.context.history] == ["First question"]

    # /fork copies only the active branch into a new session.
    assert _handle_command(agent, ui, "/fork") == ("handled", None)
    forked = agent.session_manager
    assert forked is not None and forked.session_id != original_id
    assert "Forked current branch" in ui.infos[-1]
    assert forked.metadata["forkedFrom"] == original_id
    assert forked.metadata["forkedFromLeafId"] == first_user.id
    assert forked.metadata["title"] == "Fork of Repl session"
    assert agent.context.history == [{"role": "user", "content": "First question"}]
    assert len(agent.list_sessions()) == 2
    assert original.session_file == original_file
    original_context_before = original.build_conversation_context()

    _run_turn(agent, ui, "Branch question")
    assert [m["content"] for m in forked.build_conversation_context()] == [
        "First question",
        "Branch question",
        "Fork answer",
    ]
    assert original.build_conversation_context() == original_context_before

    # /new starts an empty session and keeps earlier sessions.
    assert _handle_command(agent, ui, "/new") == ("handled", None)
    fresh = agent.session_manager
    assert fresh is not None
    assert fresh.session_id not in {original_id, forked.session_id}
    assert fresh.entry_count == 2
    assert agent.context.history == []
    assert "Started new session" in ui.infos[-1]
    _run_turn(agent, ui, "Fresh question")
    assert [m["content"] for m in fresh.build_conversation_context()] == [
        "Fresh question",
        "Fresh answer",
    ]
    assert len(agent.list_sessions()) == 3

    # /sessions lists all saved sessions in recency order.
    assert _handle_command(agent, ui, "/sessions") == ("handled", None)
    title, rows = ui.kv_tables[-1]
    assert title == "Sessions" and len(rows) == 3
    assert fresh.session_id in rows[0][1]

    # /resume by id and by number restore the persisted session and its history.
    assert _handle_command(agent, ui, f"/resume {original_id}") == ("handled", None)
    assert agent.session_manager.session_id == original_id
    # The original session is still positioned at the branch point selected in /tree.
    assert [m["content"] for m in agent.context.history] == ["First question"]
    assert "Resumed session" in ui.infos[-1]

    sessions = agent.list_sessions()
    assert len(sessions) == 3
    fork_index = next(
        index
        for index, item in enumerate(sessions, 1)
        if item.session_id == forked.session_id
    )
    assert _handle_command(agent, ui, f"/resume {fork_index}") == ("handled", None)
    assert agent.session_manager.session_id == forked.session_id
    assert [m["content"] for m in agent.context.history] == [
        "First question",
        "Branch question",
        "Fork answer",
    ]

    # Interactive /resume prompts with a numbered list.
    original_index = next(
        index
        for index, item in enumerate(agent.list_sessions(), 1)
        if item.session_id == original_id
    )
    ui.prompt_choice = lambda _prompt: str(original_index)  # type: ignore[attr-defined]
    assert _handle_command(agent, ui, "/resume") == ("handled", None)
    assert agent.session_manager.session_id == original_id
    title, rows = ui.kv_tables[-2]
    assert title == "Sessions" and len(rows) == 3

    assert _handle_command(agent, ui, "/resume 999") == ("handled", None)
    assert "Unknown session number" in ui.warnings[-1]
    assert _handle_command(agent, ui, "/resume missing-session") == ("handled", None)
    assert "Unknown session id" in ui.warnings[-1]
    assert agent.session_manager.session_id == original_id

    # Forked branch remains intact after switching away and back.
    reloaded_fork = SessionManager.load(
        forked.session_id, workspace=agent.workspace, base_dir=base_dir
    )
    assert [m["content"] for m in reloaded_fork.build_conversation_context()] == [
        "First question",
        "Branch question",
        "Fork answer",
    ]
    assert reloaded_fork.metadata["title"] == "Fork of Repl session"


def test_repl_compact_and_clear_commands_with_sessions(tmp_path: Path) -> None:
    agent, _provider, ui, manager, base_dir = make_session_agent(
        tmp_path,
        [
            make_response("Answer one"),
            make_response("Answer two"),
            make_response("Answer three"),
            make_response(make_compaction_summary("Continue the REPL task")),
            make_response("After clear"),
        ],
    )
    original_id = manager.session_id
    original_file = manager.session_file

    # Fewer than four messages: nothing to compact.
    _run_turn(agent, ui, "First question")
    assert _handle_command(agent, ui, "/compact") == ("handled", None)
    assert "Nothing to compact" in ui.infos[-1]
    assert manager.entry_count == 4

    _run_turn(agent, ui, "Second question")
    _run_turn(agent, ui, "Third question")
    assert manager.entry_count == 8
    conversation_before = manager.build_conversation_context()
    assert len(conversation_before) == 6

    assert _handle_command(agent, ui, "/compact") == ("handled", None)
    assert "Conversation compacted into a summary" in ui.infos[-1]
    compaction = next(
        entry for entry in manager.order_entries() if entry.type == "compaction"
    )
    assert manager.leaf_id == compaction.id
    assert manager.entry_count == 9
    # Old messages are still in the JSONL/tree; only the reconstructed context is compacted.
    jsonl = manager.session_file.read_text(encoding="utf-8").splitlines()
    assert len(jsonl) == 9
    message_entries = [entry for entry in manager.order_entries() if entry.type == "message"]
    assert len(message_entries) == 6
    compacted_context = manager.build_conversation_context()
    assert len(compacted_context) == 5  # summary + four retained messages
    assert compacted_context[0]["content"].startswith("<conversation_summary>")
    assert [m["content"] for m in compacted_context[1:]] == [
        "Second question",
        "Answer two",
        "Third question",
        "Answer three",
    ]
    assert agent.context.history == compacted_context

    reloaded = SessionManager.load(
        original_id, workspace=agent.workspace, base_dir=base_dir
    )
    assert reloaded.build_conversation_context() == compacted_context

    # /clear resets the runtime and moves to a fresh session, preserving the old file.
    old_snapshot = original_file.read_bytes()
    assert _handle_command(agent, ui, "/clear") == ("handled", None)
    assert "cleared" in ui.infos[-1]
    assert agent.context.history == []
    assert agent.session_manager.session_id != original_id
    assert agent.session_manager.entry_count == 2
    assert original_file.read_bytes() == old_snapshot
    _run_turn(agent, ui, "Fresh after clear")
    assert [m["content"] for m in agent.session_manager.build_conversation_context()] == [
        "Fresh after clear",
        "After clear",
    ]
    assert len(agent.list_sessions()) == 2
