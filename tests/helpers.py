"""Test helpers: scripted UI, approver, provider, and config factories."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from pico_core.config import Config
from pico_core.providers.llm import LLMProvider, LLMResponse, ToolCall
from pico_core.permissions import ApprovalDecision, ApprovalRequest, AutoApprover, PermissionManager
from pico_core.planner import Plan
from pico_core.tools import ToolContext


class FakeUI:
    show_reasoning = True

    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []
        self.text_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self.warnings: list[str] = []
        self.infos: list[str] = []
        self.errors: list[tuple[str, str | None]] = []
        self.tool_starts: list[tuple[str, dict[str, Any]]] = []
        self.tool_ends: list[tuple[str, bool, str, float]] = []
        self.todos: list[list[tuple[str, str]]] = []
        self.rendered_todos: list[list[tuple[str, str]]] = []
        self.approvals: list[ApprovalRequest] = []
        self.summaries: list[dict[str, Any]] = []
        self.kv_tables: list[tuple[str | None, list[tuple[str, str]]]] = []
        self.update_notifications: list[str] = []
        self.next_decision = ApprovalDecision.ALLOW

    def update_notification(self) -> None:
        message = "Update available! Run /update to upgrade PICO."
        self.update_notifications.append(message)
        self.events.append(("update_notification", message))

    def on_stream_start(self, step: int) -> None:
        self.events.append(("stream_start", step))

    def on_reasoning_delta(self, text: str) -> None:
        self.reasoning_parts.append(text)
        self.events.append(("reasoning", text))

    def on_text_delta(self, text: str) -> None:
        self.text_parts.append(text)
        self.events.append(("text", text))

    def on_stream_end(self) -> None:
        self.events.append(("stream_end",))

    def on_retry(self, attempt: int, retries_total: int, delay: float, reason: str) -> None:
        self.events.append(("retry", attempt, retries_total, delay, reason))

    def on_tool_start(self, name: str, args: dict[str, Any]) -> None:
        self.tool_starts.append((name, args))
        self.events.append(("tool_start", name, args))

    def on_tool_end(self, name: str, ok: bool, summary: str, duration: float) -> None:
        self.tool_ends.append((name, ok, summary, duration))
        self.events.append(("tool_end", name, ok, summary))

    def on_todos_updated(self, plan: Plan) -> None:
        snapshot = [(item.content, item.status) for item in plan.items]
        self.todos.append(snapshot)
        self.events.append(("todos", snapshot))

    def info(self, text: str) -> None:
        self.infos.append(text)

    def warn(self, text: str) -> None:
        self.warnings.append(text)

    def error(self, message: str, hint: str | None = None) -> None:
        self.errors.append((message, hint))

    def render_approval(self, request: ApprovalRequest) -> None:
        self.approvals.append(request)
        self.events.append(("approval", request.action))

    def prompt_approval(self) -> ApprovalDecision:
        self.events.append(("prompt_approval",))
        return self.next_decision

    def render_todos(self, plan: Plan) -> None:
        snapshot = [(item.content, item.status) for item in plan.items]
        self.rendered_todos.append(snapshot)
        self.events.append(("render_todos", snapshot))

    def print_kv(self, rows: list[tuple[str, str]], *, title: str | None = None) -> None:
        self.kv_tables.append((title, list(rows)))

    def turn_summary(
        self,
        *,
        steps: int,
        elapsed: float,
        prompt_tokens: int,
        completion_tokens: int,
        stop_reason: str,
    ) -> None:
        self.summaries.append(
            {
                "steps": steps,
                "elapsed": elapsed,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "stop_reason": stop_reason,
            }
        )
        self.events.append(("turn_summary", stop_reason))


class ScriptedApprover:
    def __init__(
        self,
        decisions: list[ApprovalDecision | BaseException] | None = None,
        default: ApprovalDecision = ApprovalDecision.DENY,
    ) -> None:
        self.decisions = list(decisions or [])
        self.default = default
        self.requests: list[ApprovalRequest] = []

    def ask(self, request: ApprovalRequest) -> ApprovalDecision:
        self.requests.append(request)
        if self.decisions:
            decision = self.decisions.pop(0)
            if isinstance(decision, BaseException):
                raise decision
            return decision
        return self.default


class RecordingApprover:
    def __init__(self, decision: ApprovalDecision = ApprovalDecision.ALLOW) -> None:
        self.decision = decision
        self.requests: list[ApprovalRequest] = []

    def ask(self, request: ApprovalRequest) -> ApprovalDecision:
        self.requests.append(request)
        return self.decision


def make_config(**overrides: Any) -> Config:
    # Pin generic provider behavior for tests that are not about defaults;
    # default-provider behavior is covered in test_config.py and test_e2e.py.
    values: dict[str, Any] = {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "api_key": "test-key",
        "retry_base_delay": 0.0,
    }
    values.update(overrides)
    return Config(**values)


def make_ctx(
    workspace: Path,
    config: Config | None = None,
    *,
    approver: Any = None,
    policy: str = "ask",
    ui: Any = None,
    plan: Plan | None = None,
) -> ToolContext:
    workspace = Path(workspace).resolve()
    config = config or make_config()
    if approver is None:
        approver = AutoApprover()
    permissions = PermissionManager(policy, approver)
    if ui is None:
        ui = FakeUI()
    return ToolContext(
        workspace=workspace,
        config=config,
        permissions=permissions,
        plan=plan if plan is not None else Plan(),
        ui=ui,
    )


def make_compaction_summary(
    goal: str = "Continue the current task",
    *,
    completed: list[str] | None = None,
    in_progress: list[str] | None = None,
    blocked: list[str] | None = None,
    next_steps: list[str] | None = None,
    technical: list[str] | None = None,
) -> str:
    """Build a valid structured compaction checkpoint for deterministic tests."""
    completed = completed or ["Initial work completed"]
    in_progress = in_progress or ["Current task in progress"]
    blocked = blocked or ["None known"]
    next_steps = next_steps or ["Continue from the latest user request"]
    technical = technical or ["Relevant source details preserved"]

    def bullets(items: list[str]) -> str:
        return "\n".join(f"- {item}" for item in items)

    numbered = "\n".join(f"{index}. {item}" for index, item in enumerate(next_steps, 1))
    return (
        "# Compaction Summary\n\n"
        f"## Current Goal\n{goal}\n\n"
        "## Constraints and Preferences\n- Preserve existing behavior\n\n"
        "## Progress\n\n"
        f"### Completed\n{bullets(completed)}\n\n"
        f"### In Progress\n{bullets(in_progress)}\n\n"
        f"### Blocked\n{bullets(blocked)}\n\n"
        "## Key Decisions\n- Keep the runtime lightweight\n\n"
        f"## Technical Context\n{bullets(technical)}\n\n"
        f"## Next Steps\n{numbered}\n\n"
        "## Files\n\n"
        "### Read\n- Existing files inspected\n\n"
        "### Modified\n- Files changed so far\n\n"
        "## Critical Context\n- Do not lose the current objective\n"
    )


def make_response(
    content: str = "",
    reasoning: str = "",
    tool_calls: list[ToolCall] | None = None,
    *,
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
) -> LLMResponse:
    calls = tool_calls or []
    if finish_reason is None:
        finish_reason = "tool_calls" if calls else "stop"
    return LLMResponse(
        content=content,
        reasoning=reasoning,
        tool_calls=calls,
        finish_reason=finish_reason,
        usage=usage or {},
        model="deepseek-v4.1-flash",
    )


def make_call(name: str, args: dict[str, Any], call_id: str | None = None, *, raw: str | None = None, parse_error: str | None = None) -> ToolCall:
    return ToolCall(
        id=call_id or f"call_{name}",
        name=name,
        arguments=args,
        raw_arguments=raw if raw is not None else json.dumps(args, ensure_ascii=False),
        parse_error=parse_error,
    )


class FakeProvider(LLMProvider):
    """Returns scripted responses and records every request."""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.new_sessions = 0
        self.closed = False

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        on_text: Callable[[str], None] | None = None,
        on_reasoning: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        self.calls.append({"messages": messages, "tools": tools})
        if not self.responses:
            raise AssertionError("FakeProvider ran out of scripted responses")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        if callable(response):
            response = response(messages, tools)
        if response.reasoning and on_reasoning is not None:
            on_reasoning(response.reasoning)
        if response.content and on_text is not None:
            on_text(response.content)
        return response

    def new_session(self) -> None:
        self.new_sessions += 1

    def close(self) -> None:
        self.closed = True
