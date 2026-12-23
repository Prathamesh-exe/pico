"""Shell tool: approved command execution with timeout and output limits."""

from __future__ import annotations

import base64
import os
import shutil
import signal
import subprocess
from pathlib import Path
from typing import Any

from ..errors import ToolError
from ..permissions import ApprovalRequest
from .base import Tool, ToolContext, ToolResult, check_keys, optional_number, require_str

MAX_OUTPUT_CHARS = 30_000
HEAD_OUTPUT_CHARS = 20_000
TAIL_OUTPUT_CHARS = 8_000
MAX_TIMEOUT = 600.0


def _shell_argv(command: str) -> list[str]:
    if os.name == "nt":
        executable = shutil.which("pwsh") or shutil.which("powershell") or "powershell.exe"
        # -EncodedCommand preserves quotes, spaces, and newlines exactly. The
        # suffix makes PowerShell return the native exit code of the last
        # external command instead of collapsing failures to 1.
        script = command + "\nif ($null -ne $LASTEXITCODE) { exit $LASTEXITCODE }\n"
        encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        return [executable, "-NoLogo", "-NoProfile", "-NonInteractive", "-OutputFormat", "Text", "-EncodedCommand", encoded]
    shell = "/bin/bash" if Path("/bin/bash").exists() else "/bin/sh"
    return [shell, "-c", command]


def _kill_process_tree(process: subprocess.Popen[str]) -> None:
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                capture_output=True,
                timeout=10,
            )
        except Exception:
            pass
    else:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except Exception:
            pass
    try:
        process.kill()
    except Exception:
        pass
    try:
        process.wait(timeout=5)
    except Exception:
        pass


def _truncate_output(output: str) -> str:
    if len(output) <= MAX_OUTPUT_CHARS:
        return output
    omitted = len(output) - HEAD_OUTPUT_CHARS - TAIL_OUTPUT_CHARS
    return (
        output[:HEAD_OUTPUT_CHARS]
        + f"\n... [{omitted:,} characters omitted] ...\n"
        + output[-TAIL_OUTPUT_CHARS:]
    )


def run_shell(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    check_keys(args, {"command", "timeout"})
    command = require_str(args, "command")
    timeout = optional_number(
        args,
        "timeout",
        ctx.config.shell_timeout,
        minimum=0.1,
        maximum=MAX_TIMEOUT,
    )
    timeout = min(float(timeout or ctx.config.shell_timeout), MAX_TIMEOUT)

    request = ApprovalRequest(
        tool="run_shell",
        action="Run shell command",
        target=command,
        preview=f"cwd: {ctx.workspace}",
    )
    if not ctx.permissions.require(request):
        return ToolResult(
            content=(
                "Permission denied: the command was not approved. Do not retry the same command; "
                "adjust your approach or ask the user how to proceed."
            ),
            ok=False,
            summary="denied",
        )

    env = os.environ.copy()
    # Do not leak Pico's model credentials into model-generated commands.
    for name in {
        ctx.config.api_key_env,
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENCODE_API_KEY",
        "PICO_API_KEY",
    }:
        env.pop(name, None)
    env["PICO"] = "1"
    env["PICO_WORKSPACE"] = str(ctx.workspace)

    popen_kwargs: dict[str, Any] = {
        "cwd": str(ctx.workspace),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "env": env,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True

    try:
        process = subprocess.Popen(_shell_argv(command), **popen_kwargs)
    except OSError as exc:
        raise ToolError(f"Could not start shell: {exc}") from exc

    timed_out = False
    try:
        output, _ = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_process_tree(process)
        try:
            output, _ = process.communicate(timeout=5)
        except Exception:
            output = ""
    except KeyboardInterrupt:
        _kill_process_tree(process)
        raise

    output = _truncate_output(output or "")
    code = process.returncode

    if timed_out:
        return ToolResult(
            content=f"Command timed out after {timeout:g}s (exit code {code}).\n{output or '(no output)'}",
            ok=False,
            summary=f"timed out after {timeout:g}s",
        )
    if code != 0:
        return ToolResult(
            content=f"Command exited with code {code}.\n{output or '(no output)'}",
            ok=False,
            summary=f"exit {code}",
        )
    return ToolResult(content=f"Exit code: 0\n{output or '(no output)'}", ok=True, summary="exit 0")


RUN_SHELL_TOOL = Tool(
    name="run_shell",
    description=(
        "Run a shell command in the workspace root and return its exit code plus combined stdout/stderr. "
        "Uses PowerShell on Windows and bash/sh on Linux/macOS. Use it for tests, builds, git status, and other "
        "local commands. Requires user approval. Output is capped at about 30,000 characters."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The shell command to run."},
            "timeout": {
                "type": "number",
                "description": "Optional timeout in seconds (0.1-600). Defaults to the configured shell_timeout.",
                "minimum": 0.1,
                "maximum": 600,
            },
        },
        "required": ["command"],
        "additionalProperties": False,
    },
    handler=run_shell,
    mutating=True,
    plan_allowed=False,
)
