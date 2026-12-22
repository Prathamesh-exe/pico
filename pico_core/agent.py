"""The agent core: streaming loop, tool execution, approvals, and termination."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .codebase import CodebaseInfo, scan_workspace
from .config import Config
from .context import ContextManager
from .errors import ToolError
from .llm import LLMProvider, LLMResponse, ToolCall
from .permissions import PermissionManager
from .planner import Plan
from .tools import ToolContext, ToolRegistry, ToolResult
from .ui import NullUI


@dataclass
class TurnResult:
    """Outcome of one user turn."""

    stop_reason: str = "complete"  # complete | max_steps | cancelled
    steps: int = 0
    content: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed: float = 0.0


def _usage_int(usage: Any, *keys: str) -> int:
    if not isinstance(usage, dict):
        return 0
    for key in keys:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0


class Agent:
    """Runs the model/tool loop for one conversation."""

    def __init__(
        self,
        *,
        config: Config,
        workspace: Path,
        provider: LLMProvider,
        tools: ToolRegistry,
        permissions: PermissionManager,
        plan: Plan | None = None,
        ui: Any = None,
        codebase: CodebaseInfo | None = None,
        plan_mode: bool = False,
    ) -> None:
        if ui is None:
            ui = NullUI()

        self.config = config
        self.workspace = Path(workspace).resolve()
        self.provider = provider
        self.tools = tools
        self.permissions = permissions
        self.plan = plan if plan is not None else Plan()
        self.ui = ui
        self.plan_mode = bool(plan_mode)
        self.codebase = codebase or scan_workspace(
            self.workspace, ignore_dirs=config.extra_ignore_dirs
        )
        self.context = ContextManager(
            workspace=self.workspace,
            config=config,
            codebase=self.codebase,
            plan=self.plan,
            plan_mode=self.plan_mode,
        )
        self.tool_ctx = ToolContext(
            workspace=self.workspace,
            config=config,
            permissions=permissions,
            plan=self.plan,
            ui=self.ui,
        )

    def set_plan_mode(self, enabled: bool) -> None:
        self.plan_mode = bool(enabled)
        self.context.plan_mode = self.plan_mode

    def reset(self) -> None:
        """Start a fresh conversation while keeping the session configuration."""
        self.context.clear()
        self.plan.clear()
        self.permissions.session_allowed.clear()
        self.provider.new_session()

    def run_turn(self, user_input: str) -> TurnResult:
        """Run one prompt to completion, including any tool-calling steps."""
        started = time.monotonic()
        prompt_tokens = 0
        completion_tokens = 0
        steps = 0
        final_text = ""
        self.context.add_user(user_input)

        try:
            for step in range(1, self.config.max_steps + 1):
                steps = step
                messages = self.context.build_messages()
                tool_specs = self.tools.specs(plan_mode=self.plan_mode)

                self.ui.on_stream_start(step)
                try:
                    response: LLMResponse = self.provider.stream_chat(
                        messages,
                        tool_specs,
                        on_text=self.ui.on_text_delta,
                        on_reasoning=self.ui.on_reasoning_delta,
                    )
                finally:
                    self.ui.on_stream_end()

                prompt_tokens += _usage_int(
                    response.usage, "prompt_tokens", "input_tokens"
                )
                completion_tokens += _usage_int(
                    response.usage, "completion_tokens", "output_tokens"
                )

                self.context.add_assistant(
                    response.content, response.reasoning, response.tool_calls
                )

                if not response.tool_calls:
                    final_text = response.content
                    if response.finish_reason == "length":
                        self.ui.warn(
                            "The response hit the output limit (max_tokens) and may be truncated."
                        )
                    elapsed = time.monotonic() - started
                    self.ui.turn_summary(
                        steps=steps,
                        elapsed=elapsed,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        stop_reason="complete",
                    )
                    return TurnResult(
                        stop_reason="complete",
                        steps=steps,
                        content=final_text,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        elapsed=elapsed,
                    )

                for tool_call in response.tool_calls:
                    content, _ok, _summary = self._execute_tool(tool_call)
                    self.context.add_tool_result(tool_call.id, content)

            elapsed = time.monotonic() - started
            self.ui.warn(
                f"Stopped after {self.config.max_steps} step(s) (max_steps). "
                "Send another message to continue."
            )
            self.ui.turn_summary(
                steps=steps,
                elapsed=elapsed,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                stop_reason="max_steps",
            )
            return TurnResult(
                stop_reason="max_steps",
                steps=steps,
                content=final_text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed=elapsed,
            )
        except KeyboardInterrupt:
            # Keep the transcript valid: every tool_call in the last assistant
            # message needs a matching tool result before the next user turn.
            self._ensure_tool_results("Cancelled by user before this tool finished.")
            elapsed = time.monotonic() - started
            self.ui.turn_summary(
                steps=steps,
                elapsed=elapsed,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                stop_reason="cancelled",
            )
            return TurnResult(
                stop_reason="cancelled",
                steps=steps,
                content=final_text,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed=elapsed,
            )

    def _execute_tool(self, tool_call: ToolCall) -> tuple[str, bool, str]:
        name = tool_call.name
        tool = self.tools.get(name)
        args = tool_call.arguments if isinstance(tool_call.arguments, dict) else {}

        self.ui.on_tool_start(name, args)
        started = time.monotonic()

        if tool is None:
            allowed = ", ".join(self.tools.names(plan_mode=self.plan_mode))
            result = ToolResult(
                content=f"Error: unknown tool '{name}'. Available tools: {allowed}.",
                ok=False,
                summary="unknown tool",
            )
        elif self.plan_mode and not tool.plan_allowed:
            allowed = ", ".join(self.tools.names(plan_mode=True))
            result = ToolResult(
                content=(
                    f"Error: tool '{name}' is disabled in Plan mode. Available tools: {allowed}. "
                    "Switch to Act mode (/act) before modifying files or running commands."
                ),
                ok=False,
                summary="blocked in plan mode",
            )
        elif tool_call.parse_error is not None:
            result = ToolResult(
                content=(
                    f"Error: could not parse arguments for {name}: {tool_call.parse_error}. "
                    "Pass a valid JSON object that matches the tool schema."
                ),
                ok=False,
                summary="invalid arguments",
            )
        else:
            try:
                result = tool.handler(tool_call.arguments, self.tool_ctx)
            except ToolError as exc:
                result = ToolResult(
                    content=f"Error: {exc}", ok=False, summary=str(exc)[:90]
                )
            except KeyboardInterrupt:
                self.ui.on_tool_end(
                    name, False, "cancelled", time.monotonic() - started
                )
                raise
            except Exception as exc:  # keep the loop alive on unexpected tool bugs
                result = ToolResult(
                    content=f"Error: {exc.__class__.__name__}: {exc}",
                    ok=False,
                    summary="tool failed",
                )

        duration = time.monotonic() - started
        self.ui.on_tool_end(name, result.ok, result.summary, duration)
        return result.content, result.ok, result.summary

    def _ensure_tool_results(self, content: str) -> None:
        history = self.context.history
        for index in range(len(history) - 1, -1, -1):
            message = history[index]
            if message.get("role") == "user":
                return
            if message.get("role") != "assistant":
                continue
            raw_calls = message.get("tool_calls")
            if not isinstance(raw_calls, list) or not raw_calls:
                continue

            expected: list[str] = []
            # History holds wire-format message dicts, so narrow the call list explicitly.
            for call in cast(list[object], raw_calls):
                if not isinstance(call, dict):
                    continue
                call_id = cast(dict[str, object], call).get("id")
                if isinstance(call_id, str) and call_id:
                    expected.append(call_id)

            answered: set[str] = set()
            for later in history[index + 1 :]:
                if later.get("role") != "tool":
                    continue
                tool_call_id = later.get("tool_call_id")
                if isinstance(tool_call_id, str):
                    answered.add(tool_call_id)

            for call_id in expected:
                if call_id not in answered:
                    self.context.add_tool_result(call_id, content)
                    answered.add(call_id)
            return
