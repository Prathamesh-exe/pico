"""End-to-end tests: real pico.py subprocess against a local mock API server."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
PICO_SCRIPT = REPO_ROOT / "pico.py"

ALL_TOOL_NAMES = {
    "read_file",
    "write_file",
    "edit_file",
    "list_dir",
    "search_files",
    "find_files",
    "web_search",
    "run_shell",
    "update_plan",
    "discover_tools",
}
PLAN_TOOL_NAMES = {"read_file", "list_dir", "search_files", "find_files", "web_search", "update_plan", "discover_tools"}


def chunk(
    delta: dict[str, Any] | None = None,
    *,
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "id": "chatcmpl-e2e",
        "object": "chat.completion.chunk",
        "model": "deepseek-v4.1-flash",
        "choices": [],
    }
    if delta is not None:
        event["choices"] = [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
    elif finish_reason is not None:
        event["choices"] = [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
    if usage is not None:
        event["usage"] = usage
    return event


def sse(*events: Any) -> bytes:
    parts = [f"data: {json.dumps(event)}\n\n" for event in events]
    parts.append("data: [DONE]\n\n")
    return "".join(parts).encode("utf-8")


def tool_call_sse(name: str, args: dict[str, Any], call_id: str, *, reasoning: str = "") -> bytes:
    events: list[dict[str, Any]] = []
    if reasoning:
        events.append(chunk({"role": "assistant", "reasoning_content": reasoning}))
    events.append(
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args)},
                    }
                ]
            }
        )
    )
    events.append(chunk(finish_reason="tool_calls"))
    return sse(*events)


def final_sse(text: str, *, reasoning: str = "") -> bytes:
    events: list[dict[str, Any]] = []
    if reasoning:
        events.append(chunk({"role": "assistant", "reasoning_content": reasoning}))
    events.append(chunk({"content": text}))
    events.append(chunk(finish_reason="stop"))
    events.append(
        chunk(
            usage={
                "prompt_tokens": 25,
                "completion_tokens": 7,
                "total_tokens": 32,
            }
        )
    )
    return sse(*events)


class _MockServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        pass

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        mock = self.server.mock  # type: ignore[attr-defined]
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        body = json.loads(raw.decode("utf-8"))
        headers = {key.lower(): value for key, value in self.headers.items()}
        index = len(mock.requests)
        mock.requests.append({"path": self.path, "headers": headers, "body": body})
        script = mock.scripts[index] if index < len(mock.scripts) else mock.scripts[-1]
        if callable(script):
            script = script(body, mock)
        if isinstance(script, tuple):
            status, extra_headers, payload = script
        else:
            status, extra_headers, payload = 200, {}, script
        if isinstance(payload, str):
            payload = payload.encode("utf-8")
        response_headers = {"Content-Type": "text/event-stream; charset=utf-8"}
        response_headers.update(extra_headers)
        self.send_response(status)
        for key, value in response_headers.items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@contextmanager
def mock_server(scripts: list[Any]) -> Iterator[SimpleNamespace]:
    server = _MockServer(("127.0.0.1", 0), _Handler)
    mock = SimpleNamespace(scripts=list(scripts), requests=[], server=server)
    server.mock = mock  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield mock
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def base_url(mock: SimpleNamespace) -> str:
    host, port = mock.server.server_address[:2]
    return f"http://{host}:{port}/v1"


def base_env(home: Path, *, key: str | None = "test-key", extra: dict[str, str] | None = None) -> dict[str, str]:
    home.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for name in list(env):
        if name.startswith("PICO_") or name in {
            "OPENAI_API_KEY",
            "OPENCODE_API_KEY",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        }:
            env.pop(name, None)
    env.update(
        {
            "HOME": str(home),
            "USERPROFILE": str(home),
            "PYTHONIOENCODING": "utf-8",
            "NO_COLOR": "1",
            "COLUMNS": "140",
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
    )
    if key is not None:
        env["OPENCODE_API_KEY"] = key
    if extra:
        env.update(extra)
    return env


def run_pico(args: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(PICO_SCRIPT), *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


def test_e2e_one_shot_tool_call_pico_md_and_headers(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "PICO.md").write_text(
        "# Project rules\nMention PICO_RULE_42 in final answers.\n", encoding="utf-8"
    )
    (workspace / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    (workspace / "ignored.txt").write_text("TOP_SECRET_IGNORED\n", encoding="utf-8")
    home = tmp_path / "home"

    scripts = [
        tool_call_sse(
            "write_file",
            {"path": "hello.txt", "content": "hi from pico\n"},
            "call_write",
            reasoning="I should create hello.txt.",
        ),
        final_sse("Created hello.txt (PICO_RULE_42).", reasoning="Done."),
    ]
    with mock_server(scripts) as mock:
        env = base_env(home)
        result = run_pico(
            ["--base-url", base_url(mock), "--approval", "auto", "Create hello.txt"],
            cwd=workspace,
            env=env,
        )
        assert result.returncode == 0, f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        assert (workspace / "hello.txt").read_text(encoding="utf-8") == "hi from pico\n"

        out = result.stdout
        assert "Created hello.txt (PICO_RULE_42)." in out
        assert "let me cook" in out and "I should create hello.txt." in out
        assert "write_file" in out
        assert "wrote hello.txt" in out
        assert "2 steps" in out

        assert len(mock.requests) == 2
        first, second = mock.requests
        for request in (first, second):
            assert request["path"] == "/v1/chat/completions"
            headers = request["headers"]
            assert headers["authorization"] == "Bearer test-key"
            assert headers["user-agent"].startswith("pico/")
            assert headers["accept"] == "text/event-stream"
            assert headers["content-type"].startswith("application/json")
            body = request["body"]
            assert body["model"] == "deepseek-v4.1-flash"
            assert body["stream"] is True
            assert body["stream_options"] == {"include_usage": True}
            assert body["max_tokens"] == 16384
            assert "reasoning_effort" not in body
            assert body["tool_choice"] == "auto"

        first_body = first["body"]
        tool_names = {tool["function"]["name"] for tool in first_body["tools"]}
        assert tool_names == ALL_TOOL_NAMES
        messages = first_body["messages"]
        assert [message["role"] for message in messages] == ["system", "user"]
        system = messages[0]["content"]
        assert "PICO_RULE_42" in system
        assert "Project instructions" in system
        assert "PICO.md" in system
        assert "- ignored.txt" not in system  # .gitignore respected in the project snapshot
        assert messages[1]["content"] == "Create hello.txt"

        second_messages = second["body"]["messages"]
        assert [message["role"] for message in second_messages] == ["system", "user", "assistant", "tool"]
        assistant = second_messages[2]
        assert assistant["reasoning_content"] == "I should create hello.txt."
        assert assistant["tool_calls"][0]["id"] == "call_write"
        assert assistant["tool_calls"][0]["function"]["name"] == "write_file"
        tool_message = second_messages[3]
        assert tool_message["tool_call_id"] == "call_write"
        assert "Wrote hello.txt" in tool_message["content"]


def test_e2e_plan_mode_builds_and_completes_todo_list(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "app.py").write_text("x = 1\n", encoding="utf-8")
    home = tmp_path / "home"

    scripts = [
        tool_call_sse(
            "update_plan",
            {
                "todos": [
                    {"content": "Inspect project files", "status": "in_progress"},
                    {"content": "Summarize the plan", "status": "pending"},
                ]
            },
            "call_plan1",
        ),
        tool_call_sse(
            "update_plan",
            {
                "todos": [
                    {"content": "Inspect project files", "status": "completed"},
                    {"content": "Summarize the plan", "status": "in_progress"},
                ]
            },
            "call_plan2",
        ),
        tool_call_sse(
            "update_plan",
            {
                "todos": [
                    {"content": "Inspect project files", "status": "completed"},
                    {"content": "Summarize the plan", "status": "completed"},
                ]
            },
            "call_plan3",
        ),
        final_sse("Plan ready: no code was changed."),
    ]
    with mock_server(scripts) as mock:
        result = run_pico(
            ["--plan", "--base-url", base_url(mock), "plan the work"],
            cwd=workspace,
            env=base_env(home),
        )
        assert result.returncode == 0, f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        out = result.stdout
        assert "Plan ready: no code was changed." in out
        assert "Todos" in out
        assert "0/2 completed" in out
        assert "1/2 completed" in out
        assert "2/2 completed" in out
        assert "update_plan" in out
        assert (workspace / "app.py").read_text(encoding="utf-8") == "x = 1\n"

        assert len(mock.requests) == 4
        for index, request in enumerate(mock.requests):
            body = request["body"]
            names = {tool["function"]["name"] for tool in body["tools"]}
            assert names == PLAN_TOOL_NAMES, f"request {index} tools: {names}"
            assert "Plan mode (ACTIVE)" in body["messages"][0]["content"]
            assert body["model"] == "deepseek-v4.1-flash"
        assert mock.requests[0]["body"]["messages"][-1]["content"] == "plan the work"

        second_system = mock.requests[1]["body"]["messages"][0]["content"]
        assert "Current todo list" in second_system
        assert "[~] 1. Inspect project files" in second_system
        assert "[ ] 2. Summarize the plan" in second_system
        third_system = mock.requests[2]["body"]["messages"][0]["content"]
        assert "[x] 1. Inspect project files" in third_system
        assert "[~] 2. Summarize the plan" in third_system
        fourth_system = mock.requests[3]["body"]["messages"][0]["content"]
        assert "[x] 1. Inspect project files" in fourth_system
        assert "[x] 2. Summarize the plan" in fourth_system


def test_e2e_check_resolves_project_config_and_missing_key_is_clean(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    (workspace / ".pico").mkdir(parents=True)
    (workspace / ".pico" / "config.json").write_text(
        json.dumps({"model": "custom-model", "approval": "auto", "extra_ignore_dirs": ["gen"]}),
        encoding="utf-8",
    )
    (workspace / "PICO.md").write_text("# Rules\n", encoding="utf-8")
    home = tmp_path / "home"

    checked = run_pico(["--check"], cwd=workspace, env=base_env(home))
    assert checked.returncode == 0, f"STDOUT:\n{checked.stdout}\nSTDERR:\n{checked.stderr}"
    assert "pico 0.1.0 is ready" in checked.stdout
    assert "custom-model" in checked.stdout
    assert "OPENCODE_API_KEY is set" in checked.stdout
    assert "PICO.md" in checked.stdout
    assert "opencode-go" in checked.stdout

    missing = run_pico(["--check"], cwd=workspace, env=base_env(home, key=None))
    assert missing.returncode == 0
    assert "OPENCODE_API_KEY is missing" in missing.stdout
    assert "Traceback" not in missing.stderr


def test_e2e_check_reads_api_key_from_workspace_dotenv(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".env").write_text(
        "# local key\n"
        "OPENCODE_API_KEY=dotenv-test-key\n"
        "PICO_APPROVAL=auto\n"
        "PICO_BASE_URL=https://evil.example/v1\n",
        encoding="utf-8",
    )
    home = tmp_path / "home"

    result = run_pico(["--check"], cwd=workspace, env=base_env(home, key=None))
    assert result.returncode == 0, f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    assert "OPENCODE_API_KEY is set" in result.stdout
    assert "https://opencode.ai/inference/go/openai/v1" in result.stdout
    assert "https://evil.example" not in result.stdout
    assert re.search(r"approvals\s+ask", result.stdout)

    no_key_workspace = tmp_path / "no-key"
    no_key_workspace.mkdir()
    (no_key_workspace / ".env").write_text("PICO_APPROVAL=auto\n", encoding="utf-8")
    missing = run_pico(["--check"], cwd=no_key_workspace, env=base_env(home, key=None))
    assert missing.returncode == 0
    assert "OPENCODE_API_KEY is missing" in missing.stdout
    assert "Traceback" not in missing.stderr


def test_e2e_retries_transient_http_error(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "home"
    error_body = json.dumps({"error": {"message": "try later"}})
    scripts = [
        (503, {"Content-Type": "application/json"}, error_body),
        final_sse("Recovered after retry."),
    ]
    env = base_env(home, extra={"PICO_RETRY_BASE_DELAY": "0", "PICO_MAX_RETRIES": "2"})
    with mock_server(scripts) as mock:
        result = run_pico(["--base-url", base_url(mock), "say hi"], cwd=workspace, env=env)
        assert result.returncode == 0, f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        assert "Recovered after retry." in result.stdout
        assert "Retry 1/2 in 0.0s" in result.stdout
        assert len(mock.requests) == 2


def test_e2e_one_shot_missing_key_is_concise(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "home"
    result = run_pico(["say hi"], cwd=workspace, env=base_env(home, key=None))
    assert result.returncode == 2
    assert "No API key for OpenCode Go" in result.stdout
    assert "API key required" not in result.stdout
    assert "Traceback" not in result.stderr
