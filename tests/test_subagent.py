from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from pico_core.config import Config
from pico_core.providers.llm import LLMProvider, LLMResponse
from pico_core.core.subagent import SubagentManager, SubagentTask
from tests.helpers import FakeProvider, make_call, make_response


def test_subagent_reuses_readonly_tools_and_reports_structured_metrics(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "a.txt").write_text("hello world\n", encoding="utf-8")
    (workspace / "b.txt").write_text("original\n", encoding="utf-8")
    provider = FakeProvider(
        [
            make_response(
                "",
                tool_calls=[make_call("read_file", {"path": "a.txt"}, call_id="read_1")],
            ),
            make_response('{"summary": "read ok"}'),
            make_response(
                "",
                tool_calls=[
                    make_call(
                        "write_file",
                        {"path": "b.txt", "content": "changed"},
                        call_id="write_1",
                    )
                ],
            ),
            make_response("Write was blocked"),
        ]
    )
    manager = SubagentManager(
        workspace=workspace,
        config=Config(max_steps=6),
        provider=provider,
        max_concurrency=1,
    )

    result = manager.run(SubagentTask("t1", "Read file", "Read a.txt and answer."))
    assert result.ok is True and result.cancelled is False
    assert result.content == '{"summary": "read ok"}'
    assert result.steps == 2 and result.tool_calls == 1
    assert result.files_read == ("a.txt",)
    assert manager.active_agents == 0
    assert [tool["function"]["name"] for tool in provider.calls[0]["tools"]] == [
        "read_file",
        "list_dir",
        "search_files",
        "find_files",
    ]
    tool_result_message = provider.calls[1]["messages"][-1]
    assert tool_result_message["role"] == "tool" and tool_result_message["tool_call_id"] == "read_1"
    assert "hello world" in tool_result_message["content"]

    blocked = manager.run(SubagentTask("t2", "Try write", "Try to write b.txt."))
    assert blocked.ok is True
    assert blocked.content == "Write was blocked"
    assert blocked.files_read == ()
    blocked_tool_message = provider.calls[3]["messages"][-1]
    assert "unknown tool 'write_file'" in blocked_tool_message["content"]
    assert (workspace / "b.txt").read_text(encoding="utf-8") == "original\n"
    assert manager.active_agents == 0


class TrackingProvider(LLMProvider):
    def __init__(self, *, delay: float = 0.0, fail_ids: set[str] | None = None) -> None:
        self.delay = delay
        self.fail_ids = set(fail_ids or ())
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.calls = 0

    def stream_chat(self, messages, tools, *, on_text=None, on_reasoning=None):
        prompt = str(messages[-1].get("content", ""))
        task_id = prompt.split("TASK_ID:", 1)[1].splitlines()[0].strip() if "TASK_ID:" in prompt else "unknown"
        with self.lock:
            self.calls += 1
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                time.sleep(self.delay)
            if task_id in self.fail_ids:
                raise RuntimeError(f"failed {task_id}")
            return LLMResponse(content=f"result:{task_id}", finish_reason="stop")
        finally:
            with self.lock:
                self.active -= 1


def test_subagent_bounded_parallelism_ordering_and_failure_isolation(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    provider = TrackingProvider(delay=0.08)
    manager = SubagentManager(
        workspace=workspace,
        config=Config(repository_intelligence_max_agents=2),
        provider=provider,
        max_concurrency=2,
    )
    tasks = [
        SubagentTask(f"t{index}", f"Task {index}", f"TASK_ID: t{index}\nDo work.")
        for index in range(1, 5)
    ]
    results = manager.run_many(tasks, max_concurrency=10)  # clamped to manager max_concurrency
    assert [result.task_id for result in results] == ["t1", "t2", "t3", "t4"]
    assert all(result.ok and result.content == f"result:{result.task_id}" for result in results)
    assert provider.calls == 4
    assert provider.max_active == 2  # bounded and actually parallel
    assert manager.active_agents == 0

    failing_provider = TrackingProvider(delay=0.02, fail_ids={"t2"})
    failing_manager = SubagentManager(
        workspace=workspace,
        config=Config(repository_intelligence_max_agents=2),
        provider=failing_provider,
        max_concurrency=2,
    )
    mixed = failing_manager.run_many(tasks)
    by_id = {result.task_id: result for result in mixed}
    assert by_id["t1"].ok and by_id["t3"].ok and by_id["t4"].ok
    assert by_id["t2"].ok is False
    assert "RuntimeError: failed t2" in by_id["t2"].error
    assert len(mixed) == 4
    assert failing_manager.active_agents == 0


def test_subagent_cancellation_stops_running_and_queued_tasks(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    calls: list[str] = []

    class CancellingProvider(LLMProvider):
        def __init__(self) -> None:
            self.manager: SubagentManager | None = None

        def stream_chat(self, messages, tools, *, on_text=None, on_reasoning=None):
            prompt = str(messages[-1].get("content", ""))
            task_id = prompt.split("TASK_ID:", 1)[1].splitlines()[0].strip()
            calls.append(task_id)
            if self.manager is not None:
                self.manager.cancel_all()
            return LLMResponse(content="should be discarded", finish_reason="stop")

    provider = CancellingProvider()
    manager = SubagentManager(
        workspace=workspace,
        config=Config(repository_intelligence_max_agents=1),
        provider=provider,
        max_concurrency=1,
    )
    provider.manager = manager
    tasks = [
        SubagentTask("t1", "One", "TASK_ID: t1\nGo."),
        SubagentTask("t2", "Two", "TASK_ID: t2\nGo."),
        SubagentTask("t3", "Three", "TASK_ID: t3\nGo."),
    ]
    results = manager.run_many(tasks)
    assert calls == ["t1"]
    assert [result.task_id for result in results] == ["t1", "t2", "t3"]
    assert all(result.cancelled and not result.ok and result.error == "cancelled" for result in results)
    assert all(result.content == "" for result in results)
    assert manager.active_agents == 0
    assert manager._cancel_event is None
