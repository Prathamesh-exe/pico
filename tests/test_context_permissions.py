from __future__ import annotations

from pathlib import Path

import pytest

from pico_core.workspace.codebase import scan_workspace
from pico_core.config import Config
from pico_core.sessions.context import ContextManager, estimate_messages_tokens, estimate_tokens, split_turns
from pico_core.permissions import (
    ApprovalDecision,
    ApprovalRequest,
    AutoApprover,
    PermissionManager,
)
from pico_core.planner import Plan
from tests.helpers import RecordingApprover, ScriptedApprover, make_call, make_config


# --------------------------------------------------------------------- permissions
def _request(tool: str = "write_file") -> ApprovalRequest:
    return ApprovalRequest(tool=tool, action=f"Act with {tool}", target="x", preview="+x")


def test_ask_mode_decisions_and_session_grants() -> None:
    approver = ScriptedApprover(
        [ApprovalDecision.DENY, ApprovalDecision.ALLOW, ApprovalDecision.ALLOW_SESSION]
    )
    manager = PermissionManager("ask", approver)

    assert manager.require(_request()) is False
    assert manager.denied_count == 1
    assert manager.require(_request()) is True
    assert manager.require(_request("edit_file")) is True
    assert manager.session_allowed == {"edit_file"}
    assert manager.require(_request("edit_file")) is True  # reused without asking
    assert len(approver.requests) == 3
    assert manager.approved_count == 3
    assert manager.denied_count == 1


def test_auto_policy_and_pre_granted_tools_skip_the_approver() -> None:
    approver = RecordingApprover(ApprovalDecision.DENY)
    manager = PermissionManager("ask", approver)
    manager.session_allowed.add("run_shell")
    assert manager.require(_request("run_shell")) is True
    assert approver.requests == []

    manager.set_policy("auto")
    assert manager.session_allowed == set()
    assert manager.require(_request("write_file")) is True
    assert approver.requests == []

    auto = PermissionManager("auto", RecordingApprover(ApprovalDecision.DENY))
    assert auto.require(_request()) is True


def test_set_policy_validation_and_grant_clearing() -> None:
    manager = PermissionManager("ask", ScriptedApprover())
    manager.session_allowed.add("write_file")
    manager.set_policy("ask")
    assert manager.session_allowed == {"write_file"}  # unchanged policy keeps grants
    manager.set_policy("auto")
    assert manager.session_allowed == set()
    manager.set_policy("ask")
    assert manager.session_allowed == set()
    with pytest.raises(ValueError):
        manager.set_policy("sometimes")


# ------------------------------------------------------------------------ context
def _workspace(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo\n", encoding="utf-8")
    (tmp_path / "PICO.md").write_text("# House rules\nAlways run pytest.\n", encoding="utf-8")
    return tmp_path


def test_system_prompt_contains_project_awareness_and_todos(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    codebase = scan_workspace(workspace)
    plan = Plan()
    plan.set_items(
        [
            {"content": "Inspect app", "status": "completed"},
            {"content": "Add feature", "status": "in_progress"},
        ]
    )
    context = ContextManager(
        workspace=workspace,
        config=make_config(),
        codebase=codebase,
        plan=plan,
        plan_mode=False,
    )
    messages = context.build_messages()
    assert [m["role"] for m in messages] == ["system"]
    system = messages[0]["content"]

    assert str(workspace) in system
    assert make_config().model in system
    assert "Mode: ACT" in system
    assert "House rules" in system and "Always run pytest." in system
    assert 'PICO.md' in system
    assert "- src/app.py" in system
    assert "Current todo list" in system
    assert "[x] 1. Inspect app" in system
    assert "[~] 2. Add feature" in system
    assert "Plan mode (ACTIVE)" not in system
    assert "omitted" not in system
    assert "web_search" in system
    assert "untrusted external content" in system

    context.plan_mode = True
    plan_mode_system = context.build_messages()[0]["content"]
    assert "Plan mode (ACTIVE)" in plan_mode_system
    assert "Mode: PLAN (read-only)" in plan_mode_system
    assert "Only read_file, list_dir, search_files, find_files, web_search, and update_plan are available" in plan_mode_system


def test_system_prompt_without_pico_md_or_files(tmp_path: Path) -> None:
    context = ContextManager(
        workspace=tmp_path,
        config=make_config(),
        codebase=scan_workspace(tmp_path),
        plan=Plan(),
    )
    system = context.build_messages()[0]["content"]
    assert "(no files discovered)" in system
    assert "PICO.md" not in system or "Project instructions" not in system
    assert "Current todo list" not in system


def test_add_assistant_serializes_tool_calls_and_reasoning(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    context = ContextManager(
        workspace=workspace,
        config=make_config(),
        codebase=scan_workspace(workspace),
        plan=Plan(),
    )
    call = make_call("read_file", {"path": "src/app.py"}, call_id="call_1", raw='{"path": "src/app.py"}')
    context.add_user("look at the app")
    context.add_assistant("", "I should read it.", [call])
    context.add_tool_result("call_1", "file contents")

    assert context.history == [
        {"role": "user", "content": "look at the app"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "I should read it.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "src/app.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "file contents"},
    ]
    messages = context.build_messages()
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool"]
    assert messages[2]["tool_calls"][0]["function"]["arguments"] == '{"path": "src/app.py"}'

    no_reasoning = ContextManager(
        workspace=workspace,
        config=make_config(send_reasoning=False),
        codebase=scan_workspace(workspace),
        plan=Plan(),
    )
    no_reasoning.add_user("hi")
    no_reasoning.add_assistant("hello", "private reasoning", [])
    assert no_reasoning.history[-1] == {"role": "assistant", "content": "hello"}


def test_estimate_tokens_and_split_turns() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    msgs = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
        {"role": "assistant", "content": "d"},
    ]
    groups = split_turns(msgs)
    assert [[m["content"] for m in group] for group in groups] == [["a", "b"], ["c", "d"]]
    assert estimate_messages_tokens(msgs) > 0
    assert split_turns([]) == []


def _add_tool_turn(context: ContextManager, index: int, output: str) -> str:
    call_id = f"call_{index}"
    context.add_user(f"turn {index}")
    context.add_assistant("", "", [make_call("read_file", {"path": f"f{index}.txt"}, call_id=call_id)])
    context.add_tool_result(call_id, output)
    return call_id


def test_context_trims_old_tool_outputs_without_dropping_turns(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    config = make_config(max_context_tokens=3000)
    context = ContextManager(
        workspace=workspace,
        config=config,
        codebase=scan_workspace(workspace),
        plan=Plan(),
    )
    for index in range(5):
        output = ("x" * 8000) if index in {0, 1} else f"short-{index}"
        _add_tool_turn(context, index, output)
    context.add_user("current question")
    original_history = list(context.history)

    messages = context.build_messages()
    assert context.last_omitted_turns == 0
    assert len(messages) == len(original_history) + 1
    assert context.last_estimated_tokens <= config.max_context_tokens

    history_messages = messages[1:]
    tool_messages = {m["tool_call_id"]: m["content"] for m in history_messages if m["role"] == "tool"}
    assert tool_messages["call_0"].startswith("x" * 2000)
    assert "truncated to save context" in tool_messages["call_0"]
    assert len(tool_messages["call_0"]) < 2100
    assert "truncated to save context" in tool_messages["call_1"]
    assert tool_messages["call_2"] == "short-2"
    assert tool_messages["call_3"] == "short-3"
    assert tool_messages["call_4"] == "short-4"
    # Compaction is ephemeral: the stored history keeps full outputs.
    stored_tool = next(m for m in context.history if m.get("tool_call_id") == "call_0")
    assert len(stored_tool["content"]) == 8000


def test_context_drops_oldest_turns_and_keeps_transcript_valid(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    workspace.mkdir()
    config = make_config(max_context_tokens=1200)
    context = ContextManager(
        workspace=workspace,
        config=config,
        codebase=scan_workspace(workspace),
        plan=Plan(),
    )
    for index in range(6):
        _add_tool_turn(context, index, f"output-{index}-" + "y" * 6000)
    context.add_user("latest question")
    original_length = len(context.history)

    messages = context.build_messages()
    assert context.last_omitted_turns >= 1
    assert len(context.history) == original_length  # ephemeral compaction
    assert messages[1]["role"] == "user"
    assert messages[-1] == {"role": "user", "content": "latest question"}
    assert "earlier conversation turn(s) were omitted" in messages[0]["content"]
    assert str(context.last_omitted_turns) in messages[0]["content"]

    # The surviving transcript must keep every tool_call paired with its result.
    history = messages[1:]
    for position, message in enumerate(history):
        if message.get("role") == "assistant" and message.get("tool_calls"):
            for call in message["tool_calls"]:
                following = history[position + 1]
                assert following["role"] == "tool"
                assert following["tool_call_id"] == call["id"]


def test_context_clear_resets_history(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    context = ContextManager(
        workspace=workspace,
        config=Config(api_key="k"),
        codebase=scan_workspace(workspace),
        plan=Plan(),
    )
    context.add_user("hello")
    context.build_messages()
    assert context.message_count == 1
    assert context.last_estimated_tokens > 0
    context.clear()
    assert context.history == []
    assert context.message_count == 0
    assert context.last_estimated_tokens == 0
    assert context.last_omitted_turns == 0
