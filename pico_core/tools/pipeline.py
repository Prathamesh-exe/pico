"""Centralized tool execution pipeline: validation, lifecycle, hooks, and concurrency."""

from __future__ import annotations

import copy
import json
import threading
import time
import uuid
from concurrent.futures import (
    FIRST_COMPLETED,
    CancelledError,
    Future,
    ThreadPoolExecutor,
    wait,
)
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Sequence

from ..core.events import (
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
)
from ..errors import ToolError
from ..providers.llm import ToolCall
from ..telemetry import (
    copy_telemetry_context,
    get_telemetry,
    run_in_telemetry_context,
)
from .base import ToolContext, ToolRegistry, ToolResult
from .validation import ToolValidationError, validate_tool_arguments

MAX_NESTED_DEPTH = 8
MAX_PARALLEL_WORKERS = 8


def _safe_copy(value: Any) -> Any:
    """Copy metadata defensively without failing on non-deepcopyable values."""
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


# --------------------------------------------------------------------------- callbacks/results


def _noop_publish(_event: Any) -> None:
    return None


@dataclass(frozen=True)
class _DefaultBeforeToolDecision:
    arguments: dict[str, Any] | None = None
    block_reason: str | None = None


def _default_before_tool_call(
    _tool_call: ToolCall, arguments: dict[str, Any]
) -> _DefaultBeforeToolDecision:
    return _DefaultBeforeToolDecision(arguments=arguments)


def _default_after_tool_call(
    _tool_call: ToolCall, result: ToolResult, _duration: float
) -> ToolResult:
    return result


@dataclass
class ToolPipelineCallbacks:
    """Optional callbacks/hooks supplied by the runtime or tests."""

    publish: Callable[[Any], None] = _noop_publish
    before_tool_call: Callable[[ToolCall, dict[str, Any]], Any] = _default_before_tool_call
    after_tool_call: Callable[[ToolCall, ToolResult, float], Any] = _default_after_tool_call


def _copy_result(result: ToolResult) -> ToolResult:
    return ToolResult(
        content=result.content,
        ok=result.ok,
        summary=result.summary,
        is_error=result.is_error,
        details=_safe_copy(result.details),
        structured=_safe_copy(result.structured),
        usage=_safe_copy(result.usage),
        duration=result.duration,
        progress=_safe_copy(result.progress),
        parent_call_id=result.parent_call_id,
        depth=result.depth,
    )


def _coerce_tool_result(raw: Any) -> ToolResult:
    if isinstance(raw, ToolResult):
        return _copy_result(raw)
    if raw is None:
        return ToolResult(content="")
    if isinstance(raw, str):
        return ToolResult(content=raw)
    if isinstance(raw, Mapping):
        data = dict(raw)
        content = data.get("content", "")
        result = ToolResult(
            content=content if isinstance(content, str) else str(content),
            ok=bool(data.get("ok", True)),
            summary=str(data.get("summary", "")),
            is_error=bool(data.get("is_error", False)),
            details=_safe_copy(dict(data["details"])) if isinstance(data.get("details"), Mapping) else {},
            structured=_safe_copy(data.get("structured")),
            usage=_safe_copy(dict(data["usage"])) if isinstance(data.get("usage"), Mapping) else {},
            duration=float(data.get("duration", 0.0) or 0.0),
            progress=_safe_copy(list(data["progress"])) if isinstance(data.get("progress"), list) else [],
            parent_call_id=data.get("parent_call_id") if isinstance(data.get("parent_call_id"), str) else None,
            depth=int(data.get("depth", 0) or 0),
        )
        return result
    raise ValueError(f"Unsupported tool result type: {type(raw).__name__}")


def _error_result(
    message: str,
    *,
    summary: str,
    error_type: str,
    details: Mapping[str, Any] | None = None,
) -> ToolResult:
    content = message if message.startswith("Error:") else f"Error: {message}"
    data: dict[str, Any] = {"error_type": error_type}
    if details:
        data.update(_safe_copy(dict(details)))
    return ToolResult(content=content, ok=False, summary=summary, is_error=True, details=data)


def _cancelled_result(*, skipped: bool = False) -> ToolResult:
    details: dict[str, Any] = {"error_type": "cancelled", "cancelled": True}
    if skipped:
        details["skipped"] = True
    return ToolResult(
        content="Cancelled by user before this tool finished.",
        ok=False,
        summary="cancelled",
        is_error=True,
        details=details,
    )


def _tool_call_arguments(tool_call: ToolCall) -> dict[str, Any]:
    arguments = getattr(tool_call, "arguments", None)
    return dict(arguments) if isinstance(arguments, Mapping) else {}


# --------------------------------------------------------------------------- pipeline


class ToolPipeline:
    """Single execution path for every model or nested tool call.

    The pipeline owns resolution, exposure/Plan-mode checks, argument validation,
    pre/post hook invocation, progress and lifecycle events, handler error
    normalization, sequential/parallel batch scheduling, and nested calls. The
    agent loop only asks for an ordered list of results and persists one tool
    message per top-level call.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        tool_ctx: ToolContext,
        *,
        callbacks: ToolPipelineCallbacks | None = None,
        active_tools: set[str] | None = None,
    ) -> None:
        self.registry = registry
        self.tool_ctx = tool_ctx
        self.callbacks = callbacks or ToolPipelineCallbacks()
        self.active_tools = active_tools
        self._publish_lock = threading.Lock()

    # ------------------------------------------------------------------ publish
    def _publish(self, event: Any) -> None:
        with self._publish_lock:
            self.callbacks.publish(event)

    @staticmethod
    def _tool_name(tool_call: ToolCall) -> str:
        name = getattr(tool_call, "name", "")
        return name if isinstance(name, str) else str(name or "")

    @staticmethod
    def _call_id(tool_call: ToolCall) -> str:
        call_id = getattr(tool_call, "id", "")
        return call_id if isinstance(call_id, str) and call_id else "call"

    def _execution_mode(self, tool_name: str) -> str:
        tool = self.registry.get(tool_name)
        return tool.effective_execution_mode if tool is not None else "sequential"

    def _emit_start(
        self,
        tool_call: ToolCall,
        *,
        step: int,
        parent_call_id: str | None,
        depth: int,
        execution_mode: str,
    ) -> None:
        self._publish(
            ToolExecutionStartEvent(
                tool_call_id=self._call_id(tool_call),
                tool_name=self._tool_name(tool_call),
                arguments=_tool_call_arguments(tool_call),
                step=step,
                parent_call_id=parent_call_id,
                depth=depth,
                execution_mode=execution_mode,
            )
        )

    def _emit_end(
        self,
        tool_call: ToolCall,
        result: ToolResult,
        *,
        step: int,
        parent_call_id: str | None,
        depth: int,
    ) -> None:
        self._publish(
            ToolExecutionEndEvent(
                tool_call_id=self._call_id(tool_call),
                tool_name=self._tool_name(tool_call),
                content=result.content,
                ok=result.ok,
                summary=result.summary,
                duration=result.duration,
                step=step,
                is_error=result.is_error,
                details=_safe_copy(result.details),
                structured=_safe_copy(result.structured),
                usage=_safe_copy(result.usage),
                progress=tuple(_safe_copy(result.progress)),
                parent_call_id=parent_call_id if parent_call_id is not None else result.parent_call_id,
                depth=depth if depth else result.depth,
            )
        )

    # ------------------------------------------------------------------ public API
    def execute(
        self,
        tool_call: ToolCall,
        *,
        step: int = 0,
        plan_mode: bool = False,
        parent_call_id: str | None = None,
        depth: int = 0,
        internal: bool = False,
    ) -> ToolResult:
        """Execute one tool call through the complete lifecycle."""
        started_at = time.monotonic()
        execution_mode = self._execution_mode(self._tool_name(tool_call))
        self._emit_start(
            tool_call,
            step=step,
            parent_call_id=parent_call_id,
            depth=depth,
            execution_mode=execution_mode,
        )
        return self._run_started_call(
            tool_call,
            step=step,
            plan_mode=plan_mode,
            parent_call_id=parent_call_id,
            depth=depth,
            internal=internal,
            started_at=started_at,
        )

    def execute_many(
        self,
        tool_calls: Sequence[ToolCall],
        *,
        step: int = 0,
        plan_mode: bool = False,
    ) -> list[ToolResult]:
        """Execute a batch preserving input order and safe scheduling."""
        telemetry = get_telemetry()
        if not getattr(telemetry, "active", False):
            return self._execute_many_inner(tool_calls, step=step, plan_mode=plan_mode)
        calls = list(tool_calls)
        with telemetry.observation(
            "tool.batch",
            as_type="span",
            input={
                "calls": [
                    {
                        "id": self._call_id(call),
                        "name": self._tool_name(call),
                        "arguments": _tool_call_arguments(call),
                    }
                    for call in calls
                ]
            },
            metadata={
                "step": step,
                "plan_mode": bool(plan_mode),
                "call_count": len(calls),
            },
        ) as observation:
            results = self._execute_many_inner(calls, step=step, plan_mode=plan_mode)
            observation.update(
                output={
                    "results": [
                        {
                            "id": self._call_id(call),
                            "name": self._tool_name(call),
                            "ok": result.ok,
                            "is_error": result.is_error,
                            "cancelled": result.cancelled,
                            "summary": result.summary[:200],
                        }
                        for call, result in zip(calls, results)
                    ]
                },
                metadata={
                    "tool_calls": len(calls),
                    "error_count": sum(1 for result in results if result.is_error),
                    "cancelled": any(result.cancelled for result in results),
                },
            )
            return results

    def _execute_many_inner(
        self,
        tool_calls: Sequence[ToolCall],
        *,
        step: int,
        plan_mode: bool,
    ) -> list[ToolResult]:
        """Execute a batch preserving input order and safe scheduling."""
        calls = list(tool_calls)
        if not calls:
            return []
        results: list[ToolResult | None] = [None] * len(calls)
        index = 0
        cancelled = False
        while index < len(calls):
            if cancelled:
                for remaining in range(index, len(calls)):
                    results[remaining] = self._execute_cancelled_skipped(
                        calls[remaining], step=step
                    )
                break
            mode = self._execution_mode(self._tool_name(calls[index]))
            if mode == "parallel":
                end = index + 1
                while (
                    end < len(calls)
                    and self._execution_mode(self._tool_name(calls[end])) == "parallel"
                ):
                    end += 1
                batch = calls[index:end]
                batch_results = self._execute_parallel_batch(
                    batch, step=step, plan_mode=plan_mode
                )
                results[index:end] = batch_results
                cancelled = any(result.cancelled for result in batch_results)
                index = end
            else:
                tool_call = calls[index]
                result = self.execute(tool_call, step=step, plan_mode=plan_mode)
                results[index] = result
                if result.cancelled:
                    cancelled = True
                index += 1
        return [result if result is not None else _cancelled_result() for result in results]

    # ------------------------------------------------------------------ lifecycle
    def _tool_category(self, tool_name: str, *, depth: int) -> str:
        tool = self.registry.get(tool_name)
        if depth > 0 or (tool is not None and tool.exposure == "internal"):
            return "internal"
        if tool is None:
            return "unknown"
        if tool.exposure == "direct":
            return "direct"
        return "discovered"

    def _finish_tool_observation(
        self,
        observation: Any,
        tool_call: ToolCall,
        result: ToolResult,
        *,
        skipped: bool = False,
    ) -> None:
        if not getattr(observation, "active", False):
            return
        name = self._tool_name(tool_call)
        content = result.content if isinstance(result.content, str) else str(result.content or "")
        details = result.details if isinstance(result.details, Mapping) else {}
        error_type = details.get("error_type")
        permission_denied = content.startswith("Permission denied") or bool(
            details.get("permission_denied")
        )
        exit_code: int | None = None
        for key in ("exit_code", "exitCode", "returncode"):
            value = details.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                exit_code = value
                break
        metadata: dict[str, Any] = {
            "tool_name": name,
            "tool_call_id": self._call_id(tool_call),
            "ok": result.ok,
            "is_error": result.is_error,
            "cancelled": result.cancelled,
            "skipped": skipped,
            "summary": result.summary[:300],
            "duration_ms": round(float(result.duration) * 1000, 2),
            "validation_error": bool(details.get("validation_error")) or error_type == "invalid_arguments",
            "permission_denied": permission_denied,
            "progress_updates": len(result.progress),
        }
        if error_type is not None:
            metadata["error_type"] = str(error_type)
        if exit_code is not None:
            metadata["exit_code"] = exit_code
        if isinstance(result.structured, Mapping):
            for key in ("exit_code", "exitCode", "returncode"):
                value = result.structured.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    metadata.setdefault("exit_code", value)
        if isinstance(details.get("nested_calls"), list):
            metadata["nested_calls"] = len(details["nested_calls"])
        output = {
            "content": content,
            "summary": result.summary,
            "structured": result.structured,
            "details": details,
        }
        level: str | None = None
        status_message: str | None = None
        if result.cancelled:
            level = "WARNING"
            status_message = result.summary or "cancelled"
        elif result.is_error:
            level = "ERROR"
            status_message = (content or result.summary or "tool error")[:1200]
        try:
            observation.update(
                output=output,
                metadata=metadata,
                level=level,
                status_message=status_message,
            )
        except Exception:
            pass

    def _run_started_call(
        self,
        tool_call: ToolCall,
        *,
        step: int,
        plan_mode: bool,
        parent_call_id: str | None,
        depth: int,
        internal: bool,
        started_at: float,
    ) -> ToolResult:
        telemetry = get_telemetry()
        if not getattr(telemetry, "active", False):
            return self._run_started_call_inner(
                tool_call,
                step=step,
                plan_mode=plan_mode,
                parent_call_id=parent_call_id,
                depth=depth,
                internal=internal,
                started_at=started_at,
            )
        name = self._tool_name(tool_call)
        tool = self.registry.get(name)
        metadata = {
            "tool_call_id": self._call_id(tool_call),
            "tool_name": name,
            "category": self._tool_category(name, depth=depth),
            "exposure": tool.exposure if tool is not None else None,
            "execution_mode": self._execution_mode(name),
            "step": step,
            "depth": depth,
            "parent_call_id": parent_call_id,
            "internal": bool(internal),
        }
        with telemetry.observation(
            "tool.call",
            as_type="tool",
            input={
                "tool_name": name,
                "tool_call_id": self._call_id(tool_call),
                "arguments": _tool_call_arguments(tool_call),
            },
            metadata=metadata,
        ) as observation:
            result = self._run_started_call_inner(
                tool_call,
                step=step,
                plan_mode=plan_mode,
                parent_call_id=parent_call_id,
                depth=depth,
                internal=internal,
                started_at=started_at,
            )
            self._finish_tool_observation(observation, tool_call, result)
            return result

    def _run_started_call_inner(
        self,
        tool_call: ToolCall,
        *,
        step: int,
        plan_mode: bool,
        parent_call_id: str | None,
        depth: int,
        internal: bool,
        started_at: float,
    ) -> ToolResult:
        progress: list[dict[str, Any]] = []
        nested_records: list[dict[str, Any]] = []
        try:
            result = self._execute_stages(
                tool_call,
                step=step,
                plan_mode=plan_mode,
                parent_call_id=parent_call_id,
                depth=depth,
                internal=internal,
                started_at=started_at,
                progress=progress,
                nested_records=nested_records,
            )
        except KeyboardInterrupt:
            result = _cancelled_result()
        except Exception as exc:  # defensive boundary: never crash the loop
            result = _error_result(
                f"{exc.__class__.__name__}: {exc}",
                summary="tool failed",
                error_type="pipeline_error",
            )
        result = self._attach_nested_records(result, nested_records)
        duration = time.monotonic() - started_at
        result = self._finalize_result(
            result,
            duration=duration,
            parent_call_id=parent_call_id,
            depth=depth,
            progress=progress,
        )
        self._emit_end(
            tool_call,
            result,
            step=step,
            parent_call_id=parent_call_id,
            depth=depth,
        )
        return result

    def _execute_stages(
        self,
        tool_call: ToolCall,
        *,
        step: int,
        plan_mode: bool,
        parent_call_id: str | None,
        depth: int,
        internal: bool,
        started_at: float,
        progress: list[dict[str, Any]],
        nested_records: list[dict[str, Any]],
    ) -> ToolResult:
        name = self._tool_name(tool_call)
        call_id = self._call_id(tool_call)
        outer_call_id = call_id
        if depth > MAX_NESTED_DEPTH:
            return _error_result(
                f"nested tool depth limit reached ({MAX_NESTED_DEPTH}).",
                summary="nested depth limit",
                error_type="nested_depth_limit",
                details={
                    "tool_name": name,
                    "call_id": call_id,
                    "parent_call_id": parent_call_id,
                    "depth": depth,
                },
            )
        tool = self.registry.get(name)

        if tool is None:
            allowed = ", ".join(
                self.registry.names(plan_mode=plan_mode, active_tools=self.active_tools)
            )
            return _error_result(
                f"unknown tool '{name}'. Available tools: {allowed}.",
                summary="unknown tool",
                error_type="unknown_tool",
                details={"tool_name": name, "call_id": call_id},
            )
        # Unknown tools remain "unknown" even for nested internal calls; hidden
        # and unactivated deferred tools report "tool not exposed" below.
        if plan_mode and not tool.plan_allowed:
            allowed = ", ".join(
                self.registry.names(plan_mode=True, active_tools=self.active_tools)
            )
            return _error_result(
                f"tool '{name}' is disabled in Plan mode. Available tools: {allowed}. "
                "Switch to Act mode (/act) before modifying files or running commands.",
                summary="blocked in plan mode",
                error_type="plan_mode_blocked",
                details={"tool_name": name, "call_id": call_id},
            )
        if not self.registry.invocable(
            name,
            plan_mode=plan_mode,
            internal=internal,
            active_tools=self.active_tools,
        ):
            allowed = ", ".join(
                self.registry.names(plan_mode=plan_mode, active_tools=self.active_tools)
            )
            if tool.exposure == "hidden":
                state = "hidden from the model" if not internal else "hidden and unavailable for invocation"
            elif tool.exposure == "internal":
                state = "internal and not directly callable by the model"
            else:
                state = "deferred and not activated"
            return _error_result(
                f"tool '{name}' is {state}. Available tools: {allowed}.",
                summary="tool not exposed",
                error_type="tool_not_exposed",
                details={"tool_name": name, "call_id": call_id, "exposure": tool.exposure},
            )
        if getattr(tool_call, "parse_error", None) is not None:
            return _error_result(
                f"could not parse arguments for {name}: {tool_call.parse_error}. "
                "Pass a valid JSON object that matches the tool schema.",
                summary="invalid arguments",
                error_type="invalid_arguments",
                details={"tool_name": name, "call_id": call_id, "parse_error": str(tool_call.parse_error)},
            )

        raw_arguments = getattr(tool_call, "arguments", None)
        try:
            arguments = validate_tool_arguments(tool, raw_arguments)
        except ToolValidationError as exc:
            return self._validation_error_result(name, call_id, exc)

        # Pre-execution hooks/chains run after resolution and initial validation.
        try:
            decision = self.callbacks.before_tool_call(tool_call, dict(arguments))
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            return _error_result(
                f"before_tool_call hook failed for '{name}': {exc.__class__.__name__}: {exc}",
                summary="hook failed",
                error_type="hook_error",
                details={"tool_name": name, "call_id": call_id, "stage": "before_tool_call"},
            )
        block_reason = getattr(decision, "block_reason", None) if decision is not None else None
        if block_reason is not None:
            return _error_result(
                f"tool '{name}' was blocked by a hook: {block_reason}",
                summary="blocked by hook",
                error_type="blocked_by_hook",
                details={"tool_name": name, "call_id": call_id, "block_reason": str(block_reason)},
            )
        hook_arguments = getattr(decision, "arguments", None) if decision is not None else None
        if hook_arguments is not None:
            if not isinstance(hook_arguments, Mapping):
                return self._validation_error_result(
                    name,
                    call_id,
                    ToolValidationError("Arguments must be a JSON object."),
                )
            try:
                arguments = validate_tool_arguments(tool, dict(hook_arguments))
            except ToolValidationError as exc:
                return self._validation_error_result(name, call_id, exc)

        def emit_update(update: Any) -> None:
            if isinstance(update, Mapping):
                payload = _safe_copy(dict(update))
            else:
                payload = {"value": _safe_copy(update)}
            progress.append(payload)
            self._publish(
                ToolExecutionUpdateEvent(
                    tool_call_id=call_id,
                    tool_name=name,
                    update=payload,
                    step=step,
                    parent_call_id=parent_call_id,
                    depth=depth,
                )
            )

        def call_nested(
            nested_name: str,
            nested_arguments: Mapping[str, Any] | str | None = None,
            *,
            call_id: str | None = None,
        ) -> ToolResult:
            nested_id = call_id or f"nested_{uuid.uuid4().hex[:12]}"
            parse_error: str | None = None
            if isinstance(nested_arguments, Mapping):
                nested_args = dict(nested_arguments)
                raw = json.dumps(nested_args, ensure_ascii=False)
            elif isinstance(nested_arguments, str):
                raw = nested_arguments
                try:
                    parsed = json.loads(raw)
                except ValueError as exc:
                    parsed = None
                    parse_error = str(exc)
                if isinstance(parsed, dict):
                    nested_args = parsed
                else:
                    nested_args = {}
                    if parse_error is None:
                        parse_error = "arguments must decode to a JSON object"
            elif nested_arguments is None:
                nested_args = {}
                raw = "{}"
            else:
                nested_args = {}
                raw = str(nested_arguments)
                parse_error = "arguments must be a JSON object"
            nested_call = ToolCall(
                id=nested_id,
                name=str(nested_name),
                arguments=nested_args,
                raw_arguments=raw,
                parse_error=parse_error,
            )
            nested_result = self.execute(
                nested_call,
                step=step,
                plan_mode=plan_mode,
                parent_call_id=outer_call_id,
                depth=depth + 1,
                internal=True,
            )
            nested_records.append(
                {
                    "tool_call_id": nested_id,
                    "tool_name": str(nested_name),
                    "parent_call_id": outer_call_id,
                    "ok": nested_result.ok,
                    "is_error": nested_result.is_error,
                    "cancelled": nested_result.cancelled,
                    "summary": nested_result.summary,
                    "duration": nested_result.duration,
                    "depth": nested_result.depth,
                }
            )
            if nested_result.cancelled:
                raise KeyboardInterrupt
            return nested_result

        per_call_ctx = replace(
            self.tool_ctx,
            emit_update=emit_update,
            call_tool=call_nested,
            parent_call_id=parent_call_id,
            depth=depth,
        )

        try:
            raw_result = tool.handler(arguments, per_call_ctx)
        except KeyboardInterrupt:
            raise
        except ToolError as exc:
            message = str(exc)
            result = _error_result(
                message,
                summary=message[:90],
                error_type="tool_error",
                details={"tool_name": name, "call_id": call_id},
            )
        except Exception as exc:
            result = _error_result(
                f"{exc.__class__.__name__}: {exc}",
                summary="tool failed",
                error_type="tool_failed",
                details={
                    "tool_name": name,
                    "call_id": call_id,
                    "exception_type": exc.__class__.__name__,
                },
            )
        else:
            try:
                result = _coerce_tool_result(raw_result)
            except Exception as exc:
                result = _error_result(
                    f"invalid result from tool '{name}': {exc}",
                    summary="tool failed",
                    error_type="invalid_result",
                    details={"tool_name": name, "call_id": call_id},
                )

        hook_input = _copy_result(result)
        if hook_input.is_error:
            hook_input.ok = False
        elif not hook_input.ok:
            hook_input.is_error = True
        try:
            transformed = self.callbacks.after_tool_call(
                tool_call, hook_input, time.monotonic() - started_at
            )
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            return _error_result(
                f"after_tool_call hook failed for '{name}': {exc.__class__.__name__}: {exc}",
                summary="hook failed",
                error_type="hook_error",
                details={"tool_name": name, "call_id": call_id, "stage": "after_tool_call"},
            )
        if transformed is None:
            return result
        if isinstance(transformed, ToolResult):
            return transformed
        try:
            return _coerce_tool_result(transformed)
        except Exception as exc:
            return _error_result(
                f"after_tool_call hook returned an invalid result for '{name}': {exc}",
                summary="hook failed",
                error_type="hook_error",
                details={"tool_name": name, "call_id": call_id, "stage": "after_tool_call"},
            )

    @staticmethod
    def _attach_nested_records(
        result: ToolResult, nested_records: list[dict[str, Any]]
    ) -> ToolResult:
        if not nested_records:
            return result
        details = _safe_copy(result.details)
        if not isinstance(details, dict):
            details = {}
        existing = details.get("nested_calls")
        records = list(existing) if isinstance(existing, list) else []
        records.extend(nested_records)
        details["nested_calls"] = records
        result = copy.copy(result)
        result.details = details
        return result

    @staticmethod
    def _validation_error_result(
        name: str, call_id: str, exc: ToolValidationError
    ) -> ToolResult:
        message = str(exc)
        return _error_result(
            message,
            summary=message[:90],
            error_type="invalid_arguments",
            details={"tool_name": name, "call_id": call_id, "validation_error": message},
        )

    def _finalize_result(
        self,
        result: ToolResult,
        *,
        duration: float,
        parent_call_id: str | None,
        depth: int,
        progress: list[dict[str, Any]],
    ) -> ToolResult:
        content = result.content if isinstance(result.content, str) else str(result.content or "")
        ok = bool(result.ok)
        is_error = bool(result.is_error)
        if is_error:
            ok = False
        elif not ok:
            is_error = True
        details = (
            _safe_copy(dict(result.details))
            if isinstance(result.details, Mapping)
            else {}
        )
        usage = (
            _safe_copy(dict(result.usage))
            if isinstance(result.usage, Mapping)
            else {}
        )
        combined_progress = (
            _safe_copy(list(result.progress))
            if isinstance(result.progress, list)
            else []
        )
        if progress:
            combined_progress = [*combined_progress, *_safe_copy(progress)]
        return ToolResult(
            content=content,
            ok=ok,
            summary=str(result.summary or ""),
            is_error=is_error,
            details=details,
            structured=_safe_copy(result.structured),
            usage=usage,
            duration=float(duration),
            progress=combined_progress,
            parent_call_id=parent_call_id,
            depth=depth,
        )

    # ------------------------------------------------------------------ parallel/cancel
    def _execute_cancelled_skipped(self, tool_call: ToolCall, *, step: int) -> ToolResult:
        telemetry = get_telemetry()
        with telemetry.observation(
            "tool.call",
            as_type="tool",
            input={
                "tool_name": self._tool_name(tool_call),
                "tool_call_id": self._call_id(tool_call),
                "arguments": _tool_call_arguments(tool_call),
            },
            metadata={
                "tool_name": self._tool_name(tool_call),
                "tool_call_id": self._call_id(tool_call),
                "category": self._tool_category(self._tool_name(tool_call), depth=0),
                "step": step,
                "skipped": True,
            },
        ) as observation:
            started_at = time.monotonic()
            execution_mode = self._execution_mode(self._tool_name(tool_call))
            self._emit_start(
                tool_call,
                step=step,
                parent_call_id=None,
                depth=0,
                execution_mode=execution_mode,
            )
            result = self._finalize_result(
                _cancelled_result(skipped=True),
                duration=time.monotonic() - started_at,
                parent_call_id=None,
                depth=0,
                progress=[],
            )
            self._emit_end(tool_call, result, step=step, parent_call_id=None, depth=0)
            self._finish_tool_observation(observation, tool_call, result, skipped=True)
            return result

    def _emit_cancelled_end(
        self, tool_call: ToolCall, *, step: int, skipped: bool = True
    ) -> ToolResult:
        telemetry = get_telemetry()
        with telemetry.observation(
            "tool.call",
            as_type="tool",
            input={
                "tool_name": self._tool_name(tool_call),
                "tool_call_id": self._call_id(tool_call),
                "arguments": _tool_call_arguments(tool_call),
            },
            metadata={
                "tool_name": self._tool_name(tool_call),
                "tool_call_id": self._call_id(tool_call),
                "category": self._tool_category(self._tool_name(tool_call), depth=0),
                "step": step,
                "skipped": skipped,
            },
        ) as observation:
            result = self._finalize_result(
                _cancelled_result(skipped=skipped),
                duration=0.0,
                parent_call_id=None,
                depth=0,
                progress=[],
            )
            self._emit_end(tool_call, result, step=step, parent_call_id=None, depth=0)
            self._finish_tool_observation(observation, tool_call, result, skipped=skipped)
            return result

    def _future_result(
        self, future: Future[ToolResult], tool_call: ToolCall, *, step: int
    ) -> ToolResult:
        try:
            return future.result()
        except CancelledError:
            return self._emit_cancelled_end(tool_call, step=step)
        except KeyboardInterrupt:
            raise
        except BaseException as exc:
            result = self._finalize_result(
                _error_result(
                    f"{exc.__class__.__name__}: {exc}",
                    summary="tool failed",
                    error_type="tool_failed",
                ),
                duration=0.0,
                parent_call_id=None,
                depth=0,
                progress=[],
            )
            self._emit_end(tool_call, result, step=step, parent_call_id=None, depth=0)
            return result

    def _execute_parallel_batch(
        self,
        batch: Sequence[ToolCall],
        *,
        step: int,
        plan_mode: bool,
    ) -> list[ToolResult]:
        for tool_call in batch:
            self._emit_start(
                tool_call,
                step=step,
                parent_call_id=None,
                depth=0,
                execution_mode="parallel",
            )
        results: list[ToolResult | None] = [None] * len(batch)
        workers = max(1, min(len(batch), MAX_PARALLEL_WORKERS))
        executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pico-tool")
        futures: dict[Future[ToolResult], int] = {}
        interrupted: KeyboardInterrupt | None = None
        try:
            for index, tool_call in enumerate(batch):
                context = copy_telemetry_context()
                futures[
                    executor.submit(
                        run_in_telemetry_context,
                        context,
                        self._run_started_call,
                        tool_call,
                        step=step,
                        plan_mode=plan_mode,
                        parent_call_id=None,
                        depth=0,
                        internal=False,
                        started_at=time.monotonic(),
                    )
                ] = index
            pending = set(futures)
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    index = futures[future]
                    result = self._future_result(future, batch[index], step=step)
                    results[index] = result
                    if result.cancelled:
                        for other in futures:
                            if other is not future and not other.done():
                                other.cancel()
        except KeyboardInterrupt as exc:
            interrupted = exc
            for future in futures:
                if not future.done():
                    future.cancel()
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
        for index, tool_call in enumerate(batch):
            if results[index] is not None:
                continue
            future = next(
                (candidate for candidate, idx in futures.items() if idx == index), None
            )
            if future is None or future.cancelled():
                # Skipped/cancelled futures never ran; emit their end event once.
                results[index] = self._emit_cancelled_end(tool_call, step=step)
            else:
                results[index] = self._future_result(future, tool_call, step=step)
        completed = [
            result if result is not None else _cancelled_result() for result in results
        ]
        if interrupted is not None and not any(result.cancelled for result in completed):
            # Interrupt arrived after every worker had already completed
            # successfully; propagate it so the loop's cancellation path wins.
            raise interrupted
        return completed


__all__ = [
    "MAX_NESTED_DEPTH",
    "ToolPipeline",
    "ToolPipelineCallbacks",
    "ToolValidationError",
    "validate_tool_arguments",
]
