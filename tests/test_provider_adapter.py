from __future__ import annotations

import copy

import pytest

from pico_core.sessions.prompt_builder import PromptSection
from pico_core.providers.adapter import OpenAICompatibleAdapter, ProviderRequest
from pico_core.sessions.manager import SessionEntry, SessionManager, ensure_tool_pairing
from pico_core.tools import ToolDeclaration


def _tool(name: str, description: str = "Tool") -> ToolDeclaration:
    return ToolDeclaration(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "additionalProperties": False,
        },
    )


def test_adapter_builds_openai_compatible_request_from_canonical_messages() -> None:
    adapter = OpenAICompatibleAdapter()
    messages = [
        {"role": "user", "content": "Read a.txt"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_read",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path": "a.txt"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_read", "content": "hello"},
        {"role": "assistant", "content": "The file says hello."},
    ]
    original = copy.deepcopy(messages)
    request = adapter.build_request(messages, "You are Pico.", [_tool("read", "Read files")])
    assert isinstance(request, ProviderRequest)
    assert request.messages[0] == {"role": "system", "content": "You are Pico."}
    assert request.messages[1:] == original
    assert request.tools == [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read files",
                "parameters": {
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "additionalProperties": False,
                },
            },
        }
    ]
    assert messages == original
    assert messages[0] is not request.messages[1]

    request.messages.append({"role": "user", "content": "mutated"})
    assert len(messages) == len(original)


def test_adapter_accepts_plain_declaration_mappings_and_empty_tools() -> None:
    adapter = OpenAICompatibleAdapter()
    request = adapter.build_request(
        [{"role": "user", "content": "Hi"}],
        "Prompt",
        [{"name": "read", "description": "Read", "parameters": {"type": "object"}}],
    )
    assert request.tools[0]["function"]["name"] == "read"
    assert request.tools[0]["function"]["parameters"] == {"type": "object"}
    assert adapter.build_request([], "", []).messages == [{"role": "system", "content": ""}]
    assert adapter.build_request([], "", []).tools == []


def test_adapter_collapses_system_entries_and_system_messages_into_current_prompt(
    tmp_path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manager = SessionManager.create(
        workspace, base_dir=tmp_path / "sessions", metadata={"model": "m"}
    )
    manager.ensure_initial_system(
        [PromptSection("preamble", "OLD PREAMBLE"), PromptSection("rules", "Rules v1")],
        [_tool("read", "Read v1"), _tool("bash", "Shell")],
    )
    manager.append_message({"role": "user", "content": "First"})
    manager.append_message({"role": "assistant", "content": "Reply"})
    manager.sync_system_sections(
        [PromptSection("preamble", "NEW PREAMBLE"), PromptSection("rules", "Rules v2")]
    )
    manager.sync_tool_declarations([_tool("read", "Read v2"), _tool("web", "Search")])
    manager.append_message({"role": "user", "content": "Second"})
    manager.append_message({"role": "assistant", "content": "Second reply"})

    branch = manager.get_branch()
    assert sum(entry.type == "system" for entry in branch) == 3
    effective_sections = manager.effective_prompt_sections()
    effective_prompt = manager.render_branch_system_prompt()
    effective_tools = manager.effective_tools()

    adapter = OpenAICompatibleAdapter()
    from_entries = adapter.build_request(branch, effective_prompt, effective_tools)
    system_messages = [m for m in from_entries.messages if m.get("role") == "system"]
    assert system_messages == [{"role": "system", "content": effective_prompt}]
    assert [m.get("content") for m in from_entries.messages[1:]] == [
        "First",
        "Reply",
        "Second",
        "Second reply",
    ]
    assert "NEW PREAMBLE" in from_entries.messages[0]["content"]
    assert "OLD PREAMBLE" not in from_entries.messages[0]["content"]
    assert "Rules v1" not in from_entries.messages[0]["content"]
    assert [tool["function"]["name"] for tool in from_entries.tools] == ["read", "web"]
    assert "Read v2" in str(from_entries.tools[0])
    assert "Read v1" not in str(from_entries.tools[0])
    assert [section.name for section in effective_sections] == ["preamble", "rules"]

    # Historical system messages supplied in canonical form are dropped too.
    with_system_messages = [
        {"role": "system", "content": "STALE SYSTEM"},
        *manager.build_conversation_context(),
        {"role": "system", "content": "ANOTHER STALE SYSTEM"},
    ]
    converted = adapter.build_request(
        with_system_messages,
        "CURRENT PROMPT",
        effective_tools,
    )
    assert [m for m in converted.messages if m.get("role") == "system"] == [
        {"role": "system", "content": "CURRENT PROMPT"}
    ]
    assert "STALE SYSTEM" not in str(converted.messages)

    # Entry mappings (the JSONL representation) work the same way as objects.
    raw_entries = [entry.to_dict() for entry in branch]
    assert adapter.build_request(raw_entries, effective_prompt, effective_tools) == from_entries

    # Only changed sections are stored on each update; unchanged prompt reuses the state.
    assert manager.sync_system_state(effective_sections, effective_tools) is None
    assert adapter.build_request(
        manager.get_branch(), manager.render_branch_system_prompt(), manager.effective_tools()
    ) == from_entries


def test_adapter_converts_compaction_entries_into_summary_message(tmp_path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manager = SessionManager.create(workspace, base_dir=tmp_path / "sessions")
    first = manager.append_message({"role": "user", "content": "Old user"})
    second = manager.append_message({"role": "assistant", "content": "Old assistant"})
    third = manager.append_message({"role": "user", "content": "Recent user"})
    manager.append_message({"role": "assistant", "content": "Recent assistant"})
    compaction = manager.compact(
        keep_recent_messages=2, summarizer=lambda _messages: "Compact summary"
    )
    assert compaction is not None
    branch = manager.get_branch()
    assert [entry.type for entry in branch].count("message") == 4
    assert first.id in manager.index.entries and second.id in manager.index.entries
    assert third.id in manager.index.entries

    adapter = OpenAICompatibleAdapter()
    request = adapter.build_request(branch, "Prompt", [])
    assert [message["role"] for message in request.messages] == [
        "system",
        "user",
        "user",
        "assistant",
    ]
    assert "Compact summary" in request.messages[1]["content"]
    assert request.messages[2:] == [
        {"role": "user", "content": "Recent user"},
        {"role": "assistant", "content": "Recent assistant"},
    ]
    assert "Old user" not in str(request.messages)
    # Canonical context (already expanded to summary + retained messages) is not double-converted.
    canonical_request = adapter.build_request(
        manager.build_conversation_context(), "Prompt", []
    )
    assert canonical_request == request


def test_adapter_pairs_missing_tool_results_and_preserves_existing_pairs() -> None:
    adapter = OpenAICompatibleAdapter()
    messages = [
        {"role": "user", "content": "Run both"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_a",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                },
                {
                    "id": "call_b",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_a", "content": "already answered"},
        {"role": "user", "content": "Next"},
    ]
    request = adapter.build_request(messages, "Prompt", [])
    assert [message["role"] for message in request.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
    ]
    assert request.messages[3] == {
        "role": "tool",
        "tool_call_id": "call_a",
        "content": "already answered",
    }
    assert request.messages[4]["role"] == "tool"
    assert request.messages[4]["tool_call_id"] == "call_b"
    assert "interrupted" in request.messages[4]["content"]
    assert request.messages[5] == {"role": "user", "content": "Next"}

    # Assistant entries without tool calls are unchanged, and duplicates are not injected.
    plain = [{"role": "assistant", "content": "No tools"}]
    assert adapter.convert_messages(plain) == plain
    paired = ensure_tool_pairing(
        [
            messages[1],
            {"role": "tool", "tool_call_id": "call_a", "content": "a"},
            {"role": "tool", "tool_call_id": "call_b", "content": "b"},
        ]
    )
    assert [m["role"] for m in paired] == ["assistant", "tool", "tool"]
    assert [m["tool_call_id"] for m in paired[1:]] == ["call_a", "call_b"]

    # Entry input produces the same repair as canonical-message input.
    entries = [
        SessionEntry.from_dict(
            {
                "id": "root",
                "parentId": None,
                "type": "session",
                "timestamp": "2026-01-01T00:00:00.000Z",
            }
        ),
        {
            "id": "m1",
            "parentId": "root",
            "type": "message",
            "timestamp": "2026-01-01T00:00:01.000Z",
            "message": messages[0],
        },
        {
            "id": "m2",
            "parentId": "m1",
            "type": "message",
            "timestamp": "2026-01-01T00:00:02.000Z",
            "message": messages[1],
        },
        {
            "id": "m3",
            "parentId": "m2",
            "type": "message",
            "timestamp": "2026-01-01T00:00:03.000Z",
            "message": messages[2],
        },
    ]
    converted = adapter.convert_messages(entries)
    assert [m["role"] for m in converted] == ["user", "assistant", "tool", "tool"]
    assert [m.get("tool_call_id") for m in converted[2:]] == ["call_a", "call_b"]


def test_adapter_ignores_non_message_entries_and_unsupported_items() -> None:
    adapter = OpenAICompatibleAdapter()
    entries = [
        {
            "id": "root",
            "parentId": None,
            "type": "session",
            "timestamp": "2026-01-01T00:00:00.000Z",
        },
        {
            "id": "sys",
            "parentId": "root",
            "type": "system",
            "timestamp": "2026-01-01T00:00:01.000Z",
            "sections": {"preamble": "Old"},
        },
        {
            "id": "custom",
            "parentId": "sys",
            "type": "custom",
            "timestamp": "2026-01-01T00:00:02.000Z",
            "customType": "leaf",
            "leafId": "root",
        },
        {"type": "message", "id": "invalid-no-timestamp"},
        {
            "id": "m1",
            "parentId": "custom",
            "type": "message",
            "timestamp": "2026-01-01T00:00:03.000Z",
            "message": {"role": "user", "content": "Kept"},
        },
    ]
    # Mapping entries without enough structure are skipped by the canonical converter.
    converted = adapter.convert_messages(entries)
    assert converted == [{"role": "user", "content": "Kept"}]
    request = adapter.build_request(
        entries, "Current prompt", [_tool("read")]
    )
    assert request.messages == [
        {"role": "system", "content": "Current prompt"},
        {"role": "user", "content": "Kept"},
    ]

    # The abstract adapter is a real extension point.
    from pico_core.providers.adapter import ProviderAdapter

    with pytest.raises(TypeError):
        ProviderAdapter()  # type: ignore[abstract]
