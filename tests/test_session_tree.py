from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from pico_core.sessions.prompt_builder import PromptBuilder, PromptSection
from pico_core.sessions.manager import (
    SessionEntry,
    SessionLoadError,
    SessionManager,
    SessionError,
    SessionSummary,
    ensure_tool_pairing,
    project_hash,
)
from pico_core.tools import ToolDeclaration


def make_manager(tmp_path: Path, *, base: Path | None = None, metadata: dict | None = None):
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    base_dir = base or tmp_path / "sessions"
    manager = SessionManager.create(
        workspace,
        base_dir=base_dir,
        metadata=metadata or {"model": "demo-model", "provider": "demo-provider", "title": "Demo"},
    )
    return manager, workspace, base_dir


def test_create_load_append_and_reconstruct_linear_context(tmp_path: Path) -> None:
    manager, workspace, base_dir = make_manager(tmp_path)
    assert manager.is_new is True
    assert manager.session_file == base_dir / project_hash(workspace) / f"{manager.session_id}.jsonl"
    assert manager.session_file.is_file()
    assert list(manager.session_file.parent.glob("*.tmp-*")) == []
    existing_bytes = manager.session_file.read_bytes()
    with pytest.raises(SessionError, match="already exists"):
        SessionManager.create(
            workspace, base_dir=base_dir, session_id=manager.session_id
        )
    assert manager.session_file.read_bytes() == existing_bytes
    with pytest.raises(SessionError, match="Unknown session entry type"):
        manager.append_entry("bogus")

    root = manager.get_entry(manager.session_id)
    assert root.type == "session"
    assert root.parent_id is None
    assert root.fields["sessionId"] == manager.session_id
    assert root.fields["cwd"] == str(workspace.resolve())
    assert root.fields["metadata"]["model"] == "demo-model"
    assert manager.get_leaf_id() == root.id
    assert manager.get_parent(root.id) is None

    user = manager.append_message({"role": "user", "content": "Read a.txt"})
    assistant = manager.append_message(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_read",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                }
            ],
        }
    )
    result = manager.append_message(
        {"role": "tool", "tool_call_id": "call_read", "content": "1 | hello"}
    )
    final = manager.append_message({"role": "assistant", "content": "The file says hello."})

    assert user.parent_id == root.id
    assert assistant.parent_id == user.id
    assert result.parent_id == assistant.id
    assert final.parent_id == result.id
    assert manager.leaf_id == final.id
    assert manager.get_parent(final.id) == result
    assert manager.get_children(assistant.id) == [result.id]
    assert [entry.type for entry in manager.get_branch()] == [
        "session",
        "message",
        "message",
        "message",
        "message",
    ]
    assert manager.build_conversation_context() == [
        {"role": "user", "content": "Read a.txt"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_read",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_read", "content": "1 | hello"},
        {"role": "assistant", "content": "The file says hello."},
    ]

    lines = manager.session_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    for line in lines:
        record = json.loads(line)
        assert {"id", "parentId", "type", "timestamp"} <= set(record)

    loaded = SessionManager.load(manager.session_id, workspace=workspace, base_dir=base_dir)
    assert loaded.warnings == []
    assert set(loaded.index.entries) == set(manager.index.entries)
    assert loaded.get_leaf_id() == final.id
    assert [entry.id for entry in loaded.get_branch()] == [entry.id for entry in manager.get_branch()]
    assert loaded.build_conversation_context() == manager.build_conversation_context()

    opened = SessionManager.open(manager.session_file, workspace=workspace)
    assert opened.session_id == manager.session_id
    assert opened.get_leaf_id() == final.id
    assert opened.build_conversation_context() == manager.build_conversation_context()


def test_branching_preserves_old_branch_and_active_leaf(tmp_path: Path) -> None:
    manager, workspace, base_dir = make_manager(tmp_path)
    m1 = manager.append_message({"role": "user", "content": "Question one"})
    a1 = manager.append_message({"role": "assistant", "content": "Answer one"})
    m2 = manager.append_message({"role": "user", "content": "Question two"})
    a2 = manager.append_message({"role": "assistant", "content": "Answer two"})

    manager.set_leaf(a1.id)
    assert manager.get_leaf_id() == a1.id
    assert manager.get_branch()[-1].id == a1.id

    branch_user = manager.append_message({"role": "user", "content": "Alternative question"})
    branch_assistant = manager.append_message({"role": "assistant", "content": "Alternative answer"})
    assert branch_user.parent_id == a1.id
    assert branch_assistant.parent_id == branch_user.id
    assert manager.get_children(a1.id) == [m2.id, branch_user.id]

    # Old branch and old leaf data remain intact in the same file.
    assert manager.get_entry(m2.id) == m2
    assert manager.get_entry(a2.id) == a2
    assert [entry.id for entry in manager.get_branch(a2.id)] == [
        manager.session_id,
        m1.id,
        a1.id,
        m2.id,
        a2.id,
    ]
    assert manager.build_conversation_context(a2.id) == [
        {"role": "user", "content": "Question one"},
        {"role": "assistant", "content": "Answer one"},
        {"role": "user", "content": "Question two"},
        {"role": "assistant", "content": "Answer two"},
    ]
    assert manager.build_conversation_context() == [
        {"role": "user", "content": "Question one"},
        {"role": "assistant", "content": "Answer one"},
        {"role": "user", "content": "Alternative question"},
        {"role": "assistant", "content": "Alternative answer"},
    ]

    tree = manager.get_tree()
    assert len(tree) == 1
    assert tree[0]["id"] == manager.session_id
    root_children = tree[0]["children"][0]["children"]
    assert len(root_children) == 1

    lines = manager.format_tree_lines()
    assert any("Question one" in line for line in lines)
    assert any("Alternative question" in line for line in lines)
    assert any(line.lstrip().startswith("*") and "Alternative answer" in line for line in lines)

    loaded = SessionManager.load(manager.session_id, workspace=workspace, base_dir=base_dir)
    assert loaded.get_leaf_id() == branch_assistant.id
    assert loaded.get_children(a1.id) == [m2.id, branch_user.id]
    assert loaded.build_conversation_context() == manager.build_conversation_context()

    # Selecting the old branch leaf restores that branch's context and survives reload.
    loaded.set_leaf(a2.id)
    reloaded = SessionManager.load(manager.session_id, workspace=workspace, base_dir=base_dir)
    assert reloaded.get_leaf_id() == a2.id
    assert reloaded.build_conversation_context() == manager.build_conversation_context(a2.id)
    # Both branches still present.
    assert reloaded.get_entry(branch_assistant.id).parent_id == branch_user.id

    with pytest.raises(SessionError):
        reloaded.set_leaf("does-not-exist")
    leaf_markers = [
        entry.id for entry in reloaded.index.entries.values() if entry.is_leaf_marker
    ]
    assert leaf_markers
    with pytest.raises(SessionError):
        reloaded.set_leaf(leaf_markers[0])


def test_resume_fork_list_switch_and_export(tmp_path: Path) -> None:
    manager, workspace, base_dir = make_manager(tmp_path)
    manager.ensure_initial_system(
        [PromptSection("preamble", "Prompt"), PromptSection("tools", "Tools")],
        [ToolDeclaration("read", "Read file", {"type": "object", "properties": {}})],
    )
    m1 = manager.append_message({"role": "user", "content": "Old question"})
    a1 = manager.append_message({"role": "assistant", "content": "Old answer"})
    manager.set_leaf(m1.id)
    new_user = manager.append_message({"role": "user", "content": "Branch question"})
    manager.append_message({"role": "assistant", "content": "Branch answer"})
    manager.append_message({"role": "user", "content": "Follow-up"})
    manager.append_message({"role": "assistant", "content": "Branch follow-up answer"})
    original_bytes = manager.session_file.read_bytes()

    forked = manager.fork()
    assert forked.session_id != manager.session_id
    assert forked.session_file != manager.session_file
    assert forked.session_file.parent == manager.session_file.parent
    assert forked.session_file.is_file()
    assert forked.metadata["forkedFrom"] == manager.session_id
    assert forked.metadata["forkedFromLeafId"] == manager.leaf_id
    assert forked.build_conversation_context() == manager.build_conversation_context()
    assert len(forked.get_branch()) == len(manager.get_branch())
    fork_contents = [
        entry.message.get("content")
        for entry in forked.get_branch()
        if entry.type == "message" and isinstance(entry.message, dict)
    ]
    assert fork_contents == [
        "Old question",
        "Branch question",
        "Branch answer",
        "Follow-up",
        "Branch follow-up answer",
    ]
    # Entries get fresh IDs in the forked file, while unrelated branches are dropped.
    assert new_user.id not in {entry.id for entry in forked.index.entries.values()}
    assert manager.get_entry(a1.id) is not None
    assert a1.id not in {entry.id for entry in forked.index.entries.values()}
    assert manager.session_file.read_bytes() == original_bytes

    forked.append_message({"role": "user", "content": "Fork only"})
    assert manager.session_file.read_bytes() == original_bytes
    assert forked.build_conversation_context() != manager.build_conversation_context()

    sessions = manager.list_sessions()
    assert [item.session_id for item in sessions] == sorted(
        [manager.session_id, forked.session_id],
        key=lambda sid: next(s.updated_at for s in sessions if s.session_id == sid),
        reverse=True,
    )
    by_id = {item.session_id: item for item in sessions}
    assert set(by_id) == {manager.session_id, forked.session_id}
    assert all(isinstance(item, SessionSummary) for item in sessions)
    assert by_id[manager.session_id].model == "demo-model"
    assert by_id[manager.session_id].provider == "demo-provider"
    assert by_id[manager.session_id].title == "Demo"
    available = SessionManager.list_available_sessions(workspace, base_dir=base_dir)
    assert {item.session_id for item in available} == {manager.session_id, forked.session_id}

    switched = manager.switch(manager.session_id)
    assert switched.session_id == manager.session_id
    assert switched.build_conversation_context() == manager.build_conversation_context()
    resumed = SessionManager.load(manager.session_id, workspace=workspace, base_dir=base_dir)
    assert resumed.build_conversation_context() == manager.build_conversation_context()
    assert resumed.session_info()["sessionId"] == manager.session_id
    assert resumed.session_info()["leafId"] == manager.leaf_id
    assert resumed.session_info()["entryCount"] == manager.entry_count

    exported = resumed.export_session()
    assert exported["sessionId"] == manager.session_id
    assert exported["leafId"] == manager.leaf_id
    assert exported["entries"] == resumed.export_history()
    assert exported["messages"] == resumed.build_conversation_context()
    parsed = json.loads(resumed.export_json())
    assert parsed["sessionId"] == manager.session_id


def test_system_prompt_updates_and_tool_state_are_branch_aware(tmp_path: Path) -> None:
    manager, workspace, base_dir = make_manager(tmp_path)
    initial_sections = [
        PromptSection("preamble", "You are Pico."),
        PromptSection("rules", "Rules v1"),
        PromptSection("tools", "Tools v1"),
        PromptSection("model", "Model v1"),
    ]
    initial_tools = [
        ToolDeclaration("read", "Read files", {"type": "object", "properties": {}}),
        ToolDeclaration("bash", "Run shell", {"type": "object", "properties": {}}),
    ]
    initial_entry = manager.ensure_initial_system(initial_sections, initial_tools)
    assert initial_entry is not None
    assert initial_entry.type == "system"
    assert initial_entry.sections == {
        "preamble": "You are Pico.",
        "rules": "Rules v1",
        "tools": "Tools v1",
        "model": "Model v1",
    }
    assert [tool["name"] for tool in initial_entry.get("toolsAdded")] == ["read", "bash"]
    assert manager.ensure_initial_system(initial_sections, initial_tools) is None
    assert manager.effective_prompt_dict() == {section.name: section.content for section in initial_sections}
    assert [tool.name for tool in manager.effective_tools()] == ["read", "bash"]
    rendered = manager.render_branch_system_prompt()
    assert "You are Pico." in rendered and "<!-- section:rules -->" in rendered

    manager.append_message({"role": "user", "content": "Before update"})
    assistant_before = manager.append_message({"role": "assistant", "content": "Reply"})

    # Updating a section appends only changed sections, no redundant entries.
    updated_sections = [
        PromptSection("preamble", "You are Pico."),
        PromptSection("rules", "Rules v2"),
        PromptSection("tools", "Tools v1"),
        PromptSection("model", "Model v1"),
    ]
    count_before = manager.entry_count
    update_entry = manager.sync_system_sections(updated_sections)
    assert update_entry is not None
    assert update_entry.type == "system"
    assert update_entry.sections == {"rules": "Rules v2"}
    assert update_entry.get("toolsAdded") is None
    assert manager.entry_count == count_before + 1
    assert manager.sync_system_sections(updated_sections) is None
    assert manager.entry_count == count_before + 1
    assert manager.effective_prompt_dict()["rules"] == "Rules v2"

    # Removing a section is stored as explicit null.
    removed_entry = manager.sync_system_sections(
        [section for section in updated_sections if section.name != "model"]
    )
    assert removed_entry is not None
    assert removed_entry.sections == {"model": None}
    assert "model" not in manager.effective_prompt_dict()

    # Tool changes persist declarations added/removed only when different.
    new_tools = [
        ToolDeclaration("read", "Read files", {"type": "object", "properties": {}}),
        ToolDeclaration("web_search", "Search web", {"type": "object", "properties": {}}),
    ]
    count_before_tools = manager.entry_count
    tool_entry = manager.sync_tool_declarations(new_tools)
    assert tool_entry is not None
    assert [item["name"] for item in tool_entry.get("toolsAdded")] == ["web_search"]
    assert tool_entry.get("toolsRemoved") == ["bash"]
    assert manager.sync_tool_declarations(new_tools) is None
    assert manager.entry_count == count_before_tools + 1
    assert [tool.name for tool in manager.effective_tools()] == ["read", "web_search"]

    # Combined prompt + tool change uses one entry.
    combined_sections = [
        PromptSection("preamble", "You are Pico."),
        PromptSection("rules", "Rules v3"),
        PromptSection("tools", "Tools v2"),
    ]
    combined_tools = [
        ToolDeclaration("read", "Read files", {"type": "object", "properties": {}}),
        ToolDeclaration("web_search", "Search web", {"type": "object", "properties": {}}),
        ToolDeclaration("write", "Write files", {"type": "object", "properties": {}}),
    ]
    combined_entry = manager.sync_system_state(combined_sections, combined_tools)
    assert combined_entry is not None
    assert combined_entry.sections == {"rules": "Rules v3", "tools": "Tools v2"}
    assert [item["name"] for item in combined_entry.get("toolsAdded")] == ["write"]
    assert manager.sync_system_state(combined_sections, combined_tools) is None
    assert [tool.name for tool in manager.effective_tools()] == ["read", "web_search", "write"]

    # Old branch from before updates keeps old prompt and tools.
    manager.set_leaf(assistant_before.id)
    assert manager.effective_prompt_dict()["rules"] == "Rules v1"
    assert "model" in manager.effective_prompt_dict()
    assert [tool.name for tool in manager.effective_tools()] == ["read", "bash"]
    manager.append_message({"role": "user", "content": "Old branch continuation"})
    manager.append_message({"role": "assistant", "content": "Old branch reply"})
    old_leaf = manager.leaf_id
    assert manager.effective_prompt_dict()["rules"] == "Rules v1"
    assert [tool.name for tool in manager.effective_tools()] == ["read", "bash"]

    manager.set_leaf(combined_entry.id)
    assert manager.effective_prompt_dict()["rules"] == "Rules v3"
    assert "model" not in manager.effective_prompt_dict()
    assert [tool.name for tool in manager.effective_tools()] == ["read", "web_search", "write"]

    # Restart replays branch-specific state.
    reloaded = SessionManager.load(manager.session_id, workspace=workspace, base_dir=base_dir)
    assert reloaded.leaf_id == combined_entry.id
    assert reloaded.effective_prompt_dict()["rules"] == "Rules v3"
    assert [tool.name for tool in reloaded.effective_tools()] == ["read", "web_search", "write"]
    reloaded.set_leaf(old_leaf)
    assert reloaded.effective_prompt_dict()["rules"] == "Rules v1"
    assert [tool.name for tool in reloaded.effective_tools()] == ["read", "bash"]


def test_compaction_preserves_history_and_branch_awareness(tmp_path: Path) -> None:
    manager, workspace, base_dir = make_manager(tmp_path)
    entries = []
    for index in range(4):
        entries.append(manager.append_message({"role": "user", "content": f"User {index}"}))
        entries.append(
            manager.append_message({"role": "assistant", "content": f"Assistant {index}"})
        )
    old_leaf = entries[-1].id
    covered_contents: list[str] = []

    def summarizer(messages: list[dict]) -> str:
        covered_contents.extend(str(message.get("content")) for message in messages)
        return "SUMMARY: " + " | ".join(str(message.get("content")) for message in messages)

    compaction = manager.compact(keep_recent_messages=2, summarizer=summarizer)
    assert compaction is not None
    assert compaction.type == "compaction"
    assert compaction.parent_id == old_leaf
    assert compaction.summary.startswith("SUMMARY:")
    assert compaction.get("firstKeptEntryId") == entries[-2].id
    assert covered_contents == [
        "User 0",
        "Assistant 0",
        "User 1",
        "Assistant 1",
        "User 2",
        "Assistant 2",
    ]
    assert manager.leaf_id == compaction.id
    # Original history entries were not deleted or rewritten.
    assert all(entry.id in manager.index.entries for entry in entries)
    assert manager.build_conversation_context(old_leaf) == [
        message
        for index in range(4)
        for message in (
            {"role": "user", "content": f"User {index}"},
            {"role": "assistant", "content": f"Assistant {index}"},
        )
    ]
    context = manager.build_conversation_context()
    assert context[0]["role"] == "user"
    assert "SUMMARY:" in context[0]["content"]
    assert context[1:] == [
        {"role": "user", "content": "User 3"},
        {"role": "assistant", "content": "Assistant 3"},
    ]

    manager.append_message({"role": "user", "content": "After compaction"})
    manager.append_message({"role": "assistant", "content": "New answer"})
    after_context = manager.build_conversation_context()
    assert after_context[0]["role"] == "user" and "SUMMARY:" in after_context[0]["content"]
    assert after_context[-2:] == [
        {"role": "user", "content": "After compaction"},
        {"role": "assistant", "content": "New answer"},
    ]
    reloaded = SessionManager.load(manager.session_id, workspace=workspace, base_dir=base_dir)
    assert reloaded.build_conversation_context() == after_context
    assert all(entry.id in reloaded.index.entries for entry in entries)
    assert reloaded.maybe_compact(100_000) is None

    # Forking after compaction remaps entry references while preserving the summary context.
    forked = reloaded.fork()
    assert forked.build_conversation_context() == reloaded.build_conversation_context()
    assert any(entry.type == "compaction" for entry in forked.get_branch())
    forked_reloaded = SessionManager.load(
        forked.session_id, workspace=workspace, base_dir=base_dir
    )
    assert forked_reloaded.build_conversation_context() == after_context
    assert len(forked_reloaded.order_entries()) == len(reloaded.get_branch())
    assert set(entry.id for entry in entries).isdisjoint(
        {entry.id for entry in forked_reloaded.order_entries()}
    )


def test_recovery_handles_corrupt_lines_duplicates_missing_parents_and_bad_leaf(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    base_dir = tmp_path / "sessions"
    project_dir = base_dir / project_hash(workspace)
    project_dir.mkdir(parents=True)
    session_id = "manual-session"
    path = project_dir / f"{session_id}.jsonl"
    now = "2026-12-26T10:00:00.000Z"
    lines = [
        json.dumps(
            {
                "id": session_id,
                "parentId": None,
                "type": "session",
                "timestamp": now,
                "sessionId": session_id,
                "cwd": str(workspace),
            }
        ),
        json.dumps(
            {
                "id": "m1",
                "parentId": session_id,
                "type": "message",
                "timestamp": now,
                "message": {"role": "user", "content": "valid one"},
            }
        ),
        json.dumps(
            {
                "id": "m1",
                "parentId": session_id,
                "type": "message",
                "timestamp": now,
                "message": {"role": "user", "content": "duplicate id"},
            }
        ),
        "{not valid json",
        json.dumps({"id": "bad-entry", "parentId": session_id, "type": "message", "timestamp": now}),
        json.dumps(
            {
                "id": "unknown-entry",
                "parentId": session_id,
                "type": "bogus",
                "timestamp": now,
            }
        ),
        json.dumps(
            {
                "id": "m2",
                "parentId": "m1",
                "type": "message",
                "timestamp": now,
                "message": {"role": "assistant", "content": "valid two"},
            }
        ),
        json.dumps(
            {
                "id": "orphan",
                "parentId": "missing-parent",
                "type": "message",
                "timestamp": now,
                "message": {"role": "user", "content": "orphan entry"},
            }
        ),
        json.dumps(
            {
                "id": "leaf-bad",
                "parentId": "m2",
                "type": "custom",
                "timestamp": now,
                "customType": "leaf",
                "leafId": "does-not-exist",
            }
        ),
        '{"id":"truncated","parentId":"',
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded = SessionManager.open(path, workspace=workspace, auto_repair=False)
    warnings = "\n".join(loaded.warnings)
    assert "duplicate entry id 'm1'" in warnings
    assert "incomplete/corrupted JSON" in warnings
    assert "invalid session entry" in warnings
    assert "unsupported entry type 'bogus'" in warnings
    assert "missing parent 'missing-parent'" in warnings
    assert "Invalid active leaf reference 'does-not-exist'" in warnings
    assert "m1" in loaded.index.entries and loaded.index.entries["m1"].message["content"] == "valid one"
    assert "m2" in loaded.index.entries
    assert "orphan" in loaded.index.entries  # valid entries are not silently discarded
    assert "bad-entry" not in loaded.index.entries
    assert "unknown-entry" not in loaded.index.entries
    assert loaded.get_leaf_id() == "orphan"
    assert loaded.build_conversation_context() == [{"role": "user", "content": "orphan entry"}]
    assert loaded.build_conversation_context("m2") == [
        {"role": "user", "content": "valid one"},
        {"role": "assistant", "content": "valid two"},
    ]
    # Appending after a corrupt final line starts a fresh valid JSON line.
    loaded.append_message({"role": "user", "content": "after recovery"})
    reloaded = SessionManager.open(path, workspace=workspace, auto_repair=False)
    assert reloaded.index.entries["orphan"].message["content"] == "orphan entry"
    assert any(
        entry.message and entry.message.get("content") == "after recovery"
        for entry in reloaded.get_branch()
    )
    assert reloaded.warnings  # still reports the unmodified corrupt line

    all_bad = project_dir / "all-bad.jsonl"
    all_bad.write_text("not json\n{broken\n", encoding="utf-8")
    with pytest.raises(SessionLoadError, match="No valid session entries"):
        SessionManager.open(all_bad, workspace=workspace, auto_repair=False)


def test_recover_interrupted_tool_execution_and_tool_pairing(tmp_path: Path) -> None:
    manager, workspace, base_dir = make_manager(tmp_path)
    manager.append_message({"role": "user", "content": "Run tools"})
    manager.append_message(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_a",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                },
                {
                    "id": "call_b",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                },
            ],
        }
    )
    loaded = SessionManager.load(manager.session_id, workspace=workspace, base_dir=base_dir)
    assert any("Recovered interrupted tool execution" in warning for warning in loaded.warnings)
    context = loaded.build_conversation_context()
    assert [message["role"] for message in context] == ["user", "assistant", "tool", "tool"]
    assert [message["tool_call_id"] for message in context[2:]] == ["call_a", "call_b"]
    assert all("interrupted" in message["content"] for message in context[2:])
    count_after_first_repair = loaded.entry_count
    reloaded = SessionManager.load(manager.session_id, workspace=workspace, base_dir=base_dir)
    assert reloaded.entry_count == count_after_first_repair

    # A pure canonical-history pairing helper fills missing tool results defensively.
    paired = ensure_tool_pairing(
        [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}},
                    {"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ]
    )
    assert [message["role"] for message in paired] == ["user", "assistant", "tool", "tool"]
    assert paired[-1]["tool_call_id"] == "c2"
    assert "interrupted" in paired[-1]["content"]
