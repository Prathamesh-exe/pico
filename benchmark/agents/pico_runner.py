#!/usr/bin/env python3
"""Headless Pico benchmark runner executed inside a Harbor task container.

Uses Pico's normal Agent, ContextManager, tools, permissions, and provider directly.
Writes a JSONL trace and a JSON summary so Harbor can capture tokens, tool usage,
errors, and the final answer without parsing Rich terminal output.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from pico_core.agent import Agent
from pico_core.workspace.codebase import scan_workspace
from pico_core.config import Config, validate_config
from pico_core.errors import LLMError
from pico_core.providers.llm import create_provider
from pico_core.permissions import ApprovalDecision, ApprovalRequest, AutoApprover, PermissionManager
from pico_core.planner import Plan
from pico_core.tools import build_default_registry

EXPECTED_MODEL = "deepseek-v4.1-flash"
DEFAULT_BASE_URL = "https://opencode.ai/inference/go/openai/v1"


def _clip_value(value: Any, limit: int = 2000) -> Any:
    if isinstance(value, str):
        if len(value) <= limit:
            return value
        return value[:limit] + f"... [{len(value) - limit} chars omitted]"
    if isinstance(value, list):
        clipped = [_clip_value(item, limit) for item in value[:50]]
        if len(value) > 50:
            clipped.append(f"... [{len(value) - 50} more items]")
        return clipped
    if isinstance(value, dict):
        items = list(value.items())[:50]
        clipped_dict = {str(key): _clip_value(item, limit) for key, item in items}
        if len(value) > 50:
            clipped_dict["..."] = f"[{len(value) - 50} more keys]"
        return clipped_dict
    return value


class TraceWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("w", encoding="utf-8", buffering=1)

    def emit(self, event: str, **fields: Any) -> None:
        record = {"ts": round(time.time(), 6), "event": event, **fields}
        self._handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._handle.flush()

    def close(self) -> None:
        try:
            self._handle.close()
        except Exception:
            pass


class BenchmarkUI:
    """Minimal UI recorder implementing the same callbacks RichUI receives."""

    show_reasoning = False

    def __init__(self, trace: TraceWriter) -> None:
        self.trace = trace
        self.tool_calls = 0
        self.failed_tool_calls = 0
        self.tool_calls_by_name: dict[str, int] = {}
        self.failed_tool_calls_by_name: dict[str, int] = {}
        self.reasoning_chars = 0
        self._stream_text: list[str] = []
        self._stream_reasoning: list[str] = []

    def on_stream_start(self, step: int) -> None:
        self._stream_text = []
        self._stream_reasoning = []
        self.trace.emit("stream_start", step=step)

    def on_reasoning_delta(self, text: str) -> None:
        self.reasoning_chars += len(text)
        self._stream_reasoning.append(text)

    def on_text_delta(self, text: str) -> None:
        self._stream_text.append(text)

    def on_stream_end(self) -> None:
        text = "".join(self._stream_text)
        reasoning = "".join(self._stream_reasoning)
        self.trace.emit(
            "stream_end",
            text=text,
            reasoning_chars=len(reasoning),
        )

    def on_retry(self, attempt: int, retries_total: int, delay: float, reason: str) -> None:
        self.trace.emit(
            "retry",
            attempt=attempt,
            retries_total=retries_total,
            delay=round(delay, 3),
            reason=reason,
        )

    def on_tool_start(self, name: str, args: dict[str, Any]) -> None:
        self.tool_calls += 1
        self.tool_calls_by_name[name] = self.tool_calls_by_name.get(name, 0) + 1
        self.trace.emit("tool_start", tool=name, args=_clip_value(args))

    def on_tool_end(self, name: str, ok: bool, summary: str, duration: float) -> None:
        if not ok:
            self.failed_tool_calls += 1
            self.failed_tool_calls_by_name[name] = self.failed_tool_calls_by_name.get(name, 0) + 1
        self.trace.emit(
            "tool_end",
            tool=name,
            ok=ok,
            summary=_clip_value(summary, 500),
            duration_seconds=round(duration, 3),
        )

    def on_todos_updated(self, plan: Plan) -> None:
        self.trace.emit(
            "todos_updated",
            todos=[{"content": item.content, "status": item.status} for item in plan.items],
        )

    def info(self, text: str) -> None:
        self.trace.emit("info", text=text)

    def warn(self, text: str) -> None:
        self.trace.emit("warn", text=text)

    def error(self, message: str, hint: str | None = None) -> None:
        self.trace.emit("ui_error", message=message, hint=hint)

    def render_approval(self, request: ApprovalRequest) -> None:
        self.trace.emit("approval_requested", action=request.action, target=request.target)

    def prompt_approval(self) -> ApprovalDecision:
        # The benchmark runs with approval="auto"; this is a defensive fallback.
        return ApprovalDecision.DENY

    def render_todos(self, plan: Plan) -> None:
        self.on_todos_updated(plan)

    def turn_summary(
        self,
        *,
        steps: int,
        elapsed: float,
        prompt_tokens: int,
        completion_tokens: int,
        stop_reason: str,
    ) -> None:
        self.trace.emit(
            "turn_summary",
            steps=steps,
            elapsed_seconds=round(elapsed, 3),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            stop_reason=stop_reason,
        )


def _usage_int(usage: Any, *keys: str) -> int:
    if not isinstance(usage, dict):
        return 0
    for key in keys:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0


class RecordingProvider:
    """Transparent provider wrapper recording requests, response model, and usage."""

    def __init__(self, inner: Any, trace: TraceWriter, model_id: str) -> None:
        self.inner = inner
        self.trace = trace
        self.model_id = model_id
        self.requests = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.response_models: set[str] = set()

    def stream_chat(
        self,
        messages: Any,
        tools: Any,
        *,
        on_text: Any = None,
        on_reasoning: Any = None,
    ) -> Any:
        self.requests += 1
        index = self.requests
        self.trace.emit("model_request", request=index, model=self.model_id)
        response = self.inner.stream_chat(
            messages, tools, on_text=on_text, on_reasoning=on_reasoning
        )
        prompt_tokens = _usage_int(response.usage, "prompt_tokens", "input_tokens")
        completion_tokens = _usage_int(response.usage, "completion_tokens", "output_tokens")
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        if isinstance(response.model, str) and response.model:
            self.response_models.add(response.model)
        self.trace.emit(
            "model_response",
            request=index,
            response_model=response.model,
            finish_reason=response.finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            tool_calls=len(response.tool_calls),
            content_chars=len(response.content or ""),
            reasoning_chars=len(response.reasoning or ""),
        )
        return response

    def new_session(self) -> None:
        self.inner.new_session()

    def close(self) -> None:
        self.inner.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one Pico benchmark task headlessly.")
    parser.add_argument("--instruction-file", required=True)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args(argv)

    trace = TraceWriter(Path(args.trace))
    summary_path = Path(args.summary)
    summary: dict[str, Any] = {"status": "running", "tool_calls": 0, "failed_tool_calls": 0}
    ui: BenchmarkUI | None = None
    provider: RecordingProvider | None = None
    exit_code = 0
    started = time.monotonic()

    try:
        instruction = Path(args.instruction_file).read_text(encoding="utf-8")
        model_id = os.environ.get("PICO_BENCH_MODEL", EXPECTED_MODEL).strip()
        if model_id != EXPECTED_MODEL:
            raise ValueError(
                f"Pico benchmark runner is restricted to {EXPECTED_MODEL}; got {model_id!r}"
            )
        base_url = os.environ.get("PICO_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/")
        max_steps = int(os.environ.get("PICO_MAX_STEPS", "100"))
        config = validate_config(
            Config(
                provider="opencode-go",
                model=model_id,
                base_url=base_url,
                api_key_env="OPENCODE_API_KEY",
                reasoning_effort=None,
                approval="auto",
                show_reasoning=False,
                send_reasoning=True,
                max_steps=max_steps,
            )
        )
        if config.resolved_api_key() is None:
            raise RuntimeError("OPENCODE_API_KEY is not set in the benchmark environment")

        workspace = Path.cwd().resolve()
        summary.update(
            {
                "workspace": str(workspace),
                "model": model_id,
                "provider": "opencode-go",
                "base_url": base_url,
                "max_steps": max_steps,
                "reasoning_effort": config.reasoning_effort,
            }
        )
        codebase = scan_workspace(workspace, ignore_dirs=config.extra_ignore_dirs)
        ui = BenchmarkUI(trace)
        raw_provider = create_provider(config, on_retry=ui.on_retry)
        provider = RecordingProvider(raw_provider, trace, model_id)
        permissions = PermissionManager("auto", AutoApprover())
        agent = Agent(
            config=config,
            workspace=workspace,
            provider=provider,
            tools=build_default_registry(),
            permissions=permissions,
            ui=ui,
            codebase=codebase,
            plan_mode=False,
        )
        trace.emit(
            "run_start",
            workspace=str(workspace),
            model=model_id,
            provider="opencode-go",
            base_url=base_url,
            max_steps=max_steps,
            reasoning_effort=config.reasoning_effort,
            instruction_chars=len(instruction),
        )

        result = agent.run_turn(instruction)
        summary.update(
            {
                "status": result.stop_reason,
                "stop_reason": result.stop_reason,
                "steps": result.steps,
                "elapsed_seconds": round(result.elapsed, 3),
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "provider_prompt_tokens": provider.prompt_tokens,
                "provider_completion_tokens": provider.completion_tokens,
                "tool_calls": ui.tool_calls,
                "failed_tool_calls": ui.failed_tool_calls,
                "tool_calls_by_name": dict(sorted(ui.tool_calls_by_name.items())),
                "failed_tool_calls_by_name": dict(sorted(ui.failed_tool_calls_by_name.items())),
                "response_models": sorted(provider.response_models),
                "reasoning_chars": ui.reasoning_chars,
                "final_text": result.content,
            }
        )
        if result.stop_reason == "complete":
            print(result.content, flush=True)
        else:
            print(
                f"[pico] turn stopped: {result.stop_reason} after {result.steps} step(s)",
                flush=True,
            )
    except LLMError as exc:
        summary.update(
            {
                "status": "error",
                "stop_reason": "error",
                "error_type": "LLMError",
                "error": str(exc),
                "hint": exc.hint,
                "steps": provider.requests if provider is not None else 0,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "prompt_tokens": provider.prompt_tokens if provider is not None else 0,
                "completion_tokens": provider.completion_tokens if provider is not None else 0,
                "tool_calls": ui.tool_calls if ui is not None else 0,
                "failed_tool_calls": ui.failed_tool_calls if ui is not None else 0,
                "tool_calls_by_name": dict(sorted(ui.tool_calls_by_name.items())) if ui else {},
                "failed_tool_calls_by_name": dict(sorted(ui.failed_tool_calls_by_name.items())) if ui else {},
                "response_models": sorted(provider.response_models) if provider is not None else [],
                "final_text": "",
            }
        )
        trace.emit("run_error", error_type="LLMError", message=str(exc), hint=exc.hint)
        print(f"Pico LLM error: {exc}", file=sys.stderr, flush=True)
        # Handled agent failure: exit 0 so Harbor still grades the filesystem and records the trial.
        exit_code = 0
    except Exception as exc:
        summary.update(
            {
                "status": "runner_error",
                "stop_reason": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "tool_calls": ui.tool_calls if ui is not None else 0,
                "failed_tool_calls": ui.failed_tool_calls if ui is not None else 0,
                "final_text": "",
            }
        )
        trace.emit("runner_error", error_type=type(exc).__name__, message=str(exc))
        traceback.print_exc(file=sys.stderr)
        exit_code = 1
    finally:
        if provider is not None:
            try:
                provider.close()
            except Exception:
                pass
        summary["total_elapsed_seconds"] = round(time.monotonic() - started, 3)
        try:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as exc:
            print(f"Failed to write Pico summary: {exc}", file=sys.stderr, flush=True)
        trace.emit(
            "run_end",
            **{
                key: summary.get(key)
                for key in (
                    "status",
                    "stop_reason",
                    "steps",
                    "elapsed_seconds",
                    "prompt_tokens",
                    "completion_tokens",
                    "tool_calls",
                    "failed_tool_calls",
                )
            },
        )
        trace.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
