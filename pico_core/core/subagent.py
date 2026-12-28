"""Temporary bounded read-only exploration agents built on the core loop."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

from .loop import AgentLoop, AgentLoopCallbacks
from ..workspace.codebase import CodebaseInfo
from ..config import Config
from ..sessions.context import ContextManager
from .hooks import BeforeToolCallResult, BeforeTurnResult
from ..providers.llm import LLMProvider
from ..permissions import DenyApprover, PermissionManager
from ..planner import Plan
from ..telemetry import (
    copy_telemetry_context,
    get_telemetry,
    run_in_telemetry_context,
)
from ..tools.base import ToolContext, ToolRegistry
from ..tools.files import FIND_FILES_TOOL, LIST_DIR_TOOL, READ_FILE_TOOL, SEARCH_FILES_TOOL
from ..tui.ui import NullUI


@dataclass(frozen=True)
class SubagentTask:
    """One independent, read-only exploration assignment."""

    id: str
    title: str
    prompt: str
    max_steps: int = 8
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SubagentResult:
    """Structured outcome of one temporary exploration agent."""

    task_id: str
    ok: bool
    content: str = ""
    error: str = ""
    cancelled: bool = False
    steps: int = 0
    tool_calls: int = 0
    files_read: tuple[str, ...] = ()
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "taskId": self.task_id,
            "ok": self.ok,
            "content": self.content,
            "error": self.error,
            "cancelled": self.cancelled,
            "steps": self.steps,
            "toolCalls": self.tool_calls,
            "filesRead": list(self.files_read),
            "promptTokens": self.prompt_tokens,
            "completionTokens": self.completion_tokens,
            "elapsedSeconds": self.elapsed_seconds,
        }


def build_readonly_registry() -> ToolRegistry:
    """Filesystem inspection tools only; no write, edit, shell, or web tools."""
    return ToolRegistry(
        [READ_FILE_TOOL, LIST_DIR_TOOL, SEARCH_FILES_TOOL, FIND_FILES_TOOL]
    )


class SubagentManager:
    """Runs short-lived exploration agents with shared provider/tools.

    Each task gets its own ContextManager, Plan, permissions, and tool context,
    so agents do not share conversation state. The provider is reused directly
    and is never closed here. Completed agents leave no registrations behind.
    """

    def __init__(
        self,
        *,
        workspace: Path,
        config: Config,
        provider: LLMProvider,
        max_concurrency: int | None = None,
        max_steps: int = 8,
        max_output_tokens: int = 2048,
        tools: ToolRegistry | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.config = config
        self.provider = provider
        self.max_concurrency = max(
            1,
            int(max_concurrency if max_concurrency is not None else config.repository_intelligence_max_agents),
        )
        self.max_steps = max(1, int(max_steps))
        self.max_output_tokens = max(256, int(max_output_tokens))
        self.tools = tools or build_readonly_registry()
        self._lock = threading.Lock()
        self._cancel_event: threading.Event | None = None
        self._active = 0

    @property
    def active_agents(self) -> int:
        with self._lock:
            return self._active

    def cancel_all(self) -> None:
        """Request cancellation of the current batch."""
        with self._lock:
            event = self._cancel_event
        if event is not None:
            event.set()

    def _agent_config(self, task: SubagentTask) -> Config:
        return replace(
            self.config,
            max_steps=min(self.max_steps, max(1, int(task.max_steps))),
            max_tokens=min(self.config.max_tokens, self.max_output_tokens),
            send_reasoning=False,
            show_reasoning=False,
        )

    def _run_one(self, task: SubagentTask, cancel_event: threading.Event) -> SubagentResult:
        telemetry = get_telemetry()
        if not getattr(telemetry, "active", False):
            return self._run_one_inner(task, cancel_event)
        metadata = {
            "task_id": task.id,
            "title": task.title,
            "max_steps": task.max_steps,
            "provider": getattr(self.config, "provider", None),
            "model": getattr(self.config, "model", None),
            "tool_catalog": self.tools.names(),
            "tools": list(self.tools.names()),
        }
        for key, value in task.metadata.items():
            if isinstance(key, str):
                metadata[f"task_{key}"] = value
        with telemetry.observation(
            "discovery.subagent",
            as_type="agent",
            input={"task_id": task.id, "title": task.title, "prompt": task.prompt},
            metadata=metadata,
        ) as observation:
            result = self._run_one_inner(task, cancel_event)
            output = result.to_dict()
            level = "WARNING" if result.cancelled else ("ERROR" if not result.ok else None)
            observation.update(
                output=output,
                metadata={
                    "ok": result.ok,
                    "error": result.error,
                    "cancelled": result.cancelled,
                    "steps": result.steps,
                    "tool_calls": result.tool_calls,
                    "files_read": len(result.files_read),
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                    "elapsed_ms": round(result.elapsed_seconds * 1000, 2),
                },
                level=level,
                status_message=(result.error or None) if not result.ok else None,
                usage_details={
                    "input": result.prompt_tokens,
                    "output": result.completion_tokens,
                    "total": result.prompt_tokens + result.completion_tokens,
                },
            )
            return result

    def _run_one_inner(self, task: SubagentTask, cancel_event: threading.Event) -> SubagentResult:
        started = time.monotonic()
        if cancel_event.is_set():
            return SubagentResult(task_id=task.id, ok=False, error="cancelled", cancelled=True)
        with self._lock:
            self._active += 1

        tool_calls = 0
        files_read: set[str] = set()
        try:
            agent_config = self._agent_config(task)
            plan = Plan()
            context = ContextManager(
                workspace=self.workspace,
                config=agent_config,
                codebase=CodebaseInfo(
                    root=self.workspace,
                    files=[],
                    truncated=False,
                    pico_md=None,
                    pico_md_path=None,
                ),
                plan=plan,
                plan_mode=False,
                tools=self.tools,
            )
            permissions = PermissionManager("ask", DenyApprover())
            tool_ctx = ToolContext(
                workspace=self.workspace,
                config=agent_config,
                permissions=permissions,
                plan=plan,
                ui=NullUI(),
                emit_update=None,
            )

            def before_turn(_turn: int, _step: int) -> BeforeTurnResult:
                if cancel_event.is_set():
                    return BeforeTurnResult(block_reason="cancelled")
                return BeforeTurnResult()

            def before_tool_call(tool_call: Any, arguments: dict[str, Any]) -> BeforeToolCallResult:
                nonlocal tool_calls
                tool_calls += 1
                if cancel_event.is_set():
                    return BeforeToolCallResult(block_reason="cancelled")
                return BeforeToolCallResult(arguments=arguments)

            def after_tool_call(tool_call: Any, result: Any, _duration: float) -> Any:
                if (
                    result.ok
                    and getattr(tool_call, "name", "") == "read_file"
                    and isinstance(getattr(tool_call, "arguments", None), dict)
                ):
                    raw_path = tool_call.arguments.get("path")
                    if isinstance(raw_path, str) and raw_path.strip():
                        files_read.add(raw_path.strip())
                return result

            callbacks = AgentLoopCallbacks(
                before_turn=before_turn,
                before_tool_call=before_tool_call,
                after_tool_call=after_tool_call,
            )
            loop = AgentLoop(
                config=agent_config,
                context=context,
                tools=self.tools,
                tool_ctx=tool_ctx,
                plan_mode=False,
                callbacks=callbacks,
            )
            outcome = loop.run(task.prompt, self.provider)
            cancelled = cancel_event.is_set() or outcome.stop_reason == "cancelled"
            ok = bool(outcome.stop_reason == "complete" and not cancelled)
            error = ""
            if cancelled:
                error = "cancelled"
            elif outcome.stop_reason != "complete":
                error = f"stopped with {outcome.stop_reason}"
            return SubagentResult(
                task_id=task.id,
                ok=ok,
                content="" if cancelled else outcome.content,
                error=error,
                cancelled=cancelled,
                steps=outcome.steps,
                tool_calls=tool_calls,
                files_read=tuple(sorted(files_read)),
                prompt_tokens=outcome.prompt_tokens,
                completion_tokens=outcome.completion_tokens,
                elapsed_seconds=time.monotonic() - started,
            )
        except KeyboardInterrupt:
            return SubagentResult(
                task_id=task.id,
                ok=False,
                error="cancelled",
                cancelled=True,
                tool_calls=tool_calls,
                files_read=tuple(sorted(files_read)),
                elapsed_seconds=time.monotonic() - started,
            )
        except Exception as exc:  # one failed exploration must not abort the batch
            return SubagentResult(
                task_id=task.id,
                ok=False,
                error=f"{exc.__class__.__name__}: {exc}",
                tool_calls=tool_calls,
                files_read=tuple(sorted(files_read)),
                elapsed_seconds=time.monotonic() - started,
            )
        finally:
            with self._lock:
                self._active -= 1

    def run(self, task: SubagentTask) -> SubagentResult:
        return self.run_many([task])[0]

    def run_many(
        self,
        tasks: Sequence[SubagentTask],
        *,
        max_concurrency: int | None = None,
    ) -> list[SubagentResult]:
        """Run tasks concurrently with a hard worker cap and stable ordering."""
        task_list = list(tasks)
        if not task_list:
            return []
        configured = max_concurrency if max_concurrency is not None else self.max_concurrency
        workers = max(1, min(int(configured), self.max_concurrency, len(task_list)))
        cancel_event = threading.Event()
        with self._lock:
            self._cancel_event = cancel_event

        results: dict[str, SubagentResult] = {}
        futures: dict[Future[SubagentResult], SubagentTask] = {}
        executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pico-subagent")
        try:
            contexts = [copy_telemetry_context() for _ in task_list]
            for task, context in zip(task_list, contexts):
                futures[
                    executor.submit(
                        run_in_telemetry_context,
                        context,
                        self._run_one,
                        task,
                        cancel_event,
                    )
                ] = task
            for future in as_completed(futures):
                task = futures[future]
                try:
                    results[task.id] = future.result()
                except Exception as exc:
                    results[task.id] = SubagentResult(
                        task_id=task.id,
                        ok=False,
                        error=f"{exc.__class__.__name__}: {exc}",
                    )
        except KeyboardInterrupt:
            cancel_event.set()
            for future in futures:
                future.cancel()
            for future, task in futures.items():
                if task.id in results:
                    continue
                try:
                    results[task.id] = future.result()
                except BaseException:
                    results[task.id] = SubagentResult(
                        task_id=task.id, ok=False, error="cancelled", cancelled=True
                    )
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
            with self._lock:
                self._cancel_event = None

        ordered: list[SubagentResult] = []
        for task in task_list:
            result = results.get(task.id)
            if result is None:
                result = SubagentResult(
                    task_id=task.id,
                    ok=False,
                    error="cancelled",
                    cancelled=cancel_event.is_set(),
                )
            ordered.append(result)
        return ordered


__all__ = [
    "SubagentManager",
    "SubagentResult",
    "SubagentTask",
    "build_readonly_registry",
]
