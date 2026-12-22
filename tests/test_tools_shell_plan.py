from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from pico_core.errors import ToolError
from pico_core.permissions import ApprovalDecision
from pico_core.tools.plan_tool import update_plan
from pico_core.tools.shell import run_shell
from tests.helpers import FakeUI, ScriptedApprover, make_config, make_ctx

PYTHON = f'"{sys.executable}"'


def _python_cmd(code: str) -> str:
    # Run_shell uses PowerShell on Windows (where a quoted executable needs the
    # call operator) and bash/sh elsewhere.
    if os.name == "nt":
        return f'& "{sys.executable}" -c "{code}"'
    return f'"{sys.executable}" -c "{code}"'


def test_run_shell_success_and_working_directory(tmp_path: Path) -> None:
    approver = ScriptedApprover([ApprovalDecision.ALLOW])
    ctx = make_ctx(tmp_path, approver=approver, policy="ask")
    result = run_shell({"command": _python_cmd("import os; print(os.getcwd())")}, ctx)
    assert result.ok is True
    assert result.summary == "exit 0"
    assert "Exit code: 0" in result.content
    assert str(tmp_path.resolve()).lower() in result.content.lower()
    assert len(approver.requests) == 1
    request = approver.requests[0]
    assert request.tool == "run_shell"
    assert "os.getcwd" in request.target


def test_run_shell_nonzero_exit_and_output_capture(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path, policy="auto")
    result = run_shell({"command": _python_cmd("import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)")}, ctx)
    assert result.ok is False
    assert result.summary == "exit 3"
    assert "exited with code 3" in result.content
    assert "out" in result.content and "err" in result.content


def test_run_shell_denied_does_not_execute(tmp_path: Path) -> None:
    approver = ScriptedApprover([ApprovalDecision.DENY])
    ctx = make_ctx(tmp_path, approver=approver)
    marker = tmp_path / "should_not_exist.txt"
    command = _python_cmd(f"open(r'{marker}', 'w').write('x')")
    result = run_shell({"command": command}, ctx)
    assert result.ok is False
    assert "Permission denied" in result.content
    assert result.summary == "denied"
    assert not marker.exists()
    assert len(approver.requests) == 1


def test_run_shell_strips_api_key_from_child_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PICO_TEST_SECRET_KEY", "super-secret-value")
    config = make_config(api_key="super-secret-value", api_key_env="PICO_TEST_SECRET_KEY")
    ctx = make_ctx(tmp_path, config=config, policy="auto")
    code = "import os; print(os.environ.get('PICO_TEST_SECRET_KEY', 'MISSING')); print(os.environ.get('PICO', 'NO_PICO'))"
    result = run_shell({"command": _python_cmd(code)}, ctx)
    assert result.ok is True
    assert "MISSING" in result.content
    assert "super-secret-value" not in result.content
    assert "1" in result.content


def test_run_shell_timeout(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path, policy="auto")
    result = run_shell(
        {"command": _python_cmd("import time; time.sleep(30)"), "timeout": 0.4},
        ctx,
        )
    assert result.ok is False
    assert "timed out after 0.4s" in result.content
    assert "timed out" in result.summary


def test_run_shell_argument_validation(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path, policy="auto")
    with pytest.raises(ToolError, match="required"):
        run_shell({}, ctx)
    with pytest.raises(ToolError, match="cannot be empty"):
        run_shell({"command": "   "}, ctx)
    with pytest.raises(ToolError, match=">= 0.1"):
        run_shell({"command": _python_cmd("print(1)"), "timeout": 0.01}, ctx)
    with pytest.raises(ToolError, match="<= 600"):
        run_shell({"command": _python_cmd("print(1)"), "timeout": 601}, ctx)
    with pytest.raises(ToolError, match="Unknown argument"):
        run_shell({"command": _python_cmd("print(1)"), "cwd": "."}, ctx)


def test_update_plan_tool_updates_state_and_ui(tmp_path: Path) -> None:
    ui = FakeUI()
    ctx = make_ctx(tmp_path, ui=ui)
    todos = [
        {"content": "Read code", "status": "completed"},
        {"content": "Write fix", "status": "in_progress"},
        {"content": "Run tests", "status": "pending"},
    ]
    result = update_plan({"todos": todos, "explanation": "starting"}, ctx)
    assert result.ok is True
    assert result.summary == "todos 1/3"
    assert "Todo list updated (1/3 completed)" in result.content
    assert ctx.plan.completed == 1
    assert ui.todos == [[("Read code", "completed"), ("Write fix", "in_progress"), ("Run tests", "pending")]]
    assert ui.events[-1][0] == "todos"

    cleared = update_plan({"todos": []}, ctx)
    assert cleared.ok is True
    assert ctx.plan.total == 0
    assert "cleared" in cleared.content.lower()


def test_update_plan_tool_validation(tmp_path: Path) -> None:
    ui = FakeUI()
    ctx = make_ctx(tmp_path, ui=ui)
    update_plan({"todos": [{"content": "existing", "status": "in_progress"}]}, ctx)
    with pytest.raises(ToolError, match="required"):
        update_plan({}, ctx)
    with pytest.raises(ToolError, match="must be a list"):
        update_plan({"todos": "nope"}, ctx)
    with pytest.raises(ToolError, match="invalid status"):
        update_plan({"todos": [{"content": "x", "status": "doing"}]}, ctx)
    with pytest.raises(ToolError, match="Unknown argument"):
        update_plan({"todos": [], "title": "nope"}, ctx)
    # Failed updates leave the previous plan and UI alone.
    assert ctx.plan.total == 1
    assert ctx.plan.items[0].content == "existing"
    assert len(ui.todos) == 1
