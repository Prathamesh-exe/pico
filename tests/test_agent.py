from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pytest

from pico_core.agent import Agent
from pico_core.errors import LLMError
from pico_core.providers.llm import LLMProvider, LLMResponse
from pico_core.permissions import (
    ApprovalDecision,
    AutoApprover,
    PermissionManager,
)
from pico_core.tools import Tool, ToolRegistry, build_default_registry
from pico_core.tools.web_search import SearchResult
from tests.helpers import (
    FakeProvider,
    FakeUI,
    ScriptedApprover,
    RecordingApprover,
    make_call,
    make_config,
    make_response,
)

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


def make_agent(
    tmp_path: Path,
    responses: list[Any],
    *,
    config: Any = None,
    approver: Any = None,
    policy: str = "ask",
    ui: FakeUI | None = None,
    plan_mode: bool = False,
    setup: Callable[[Path], None] | None = None,
    search_provider: Any = None,
) -> tuple[Agent, FakeProvider, FakeUI, PermissionManager]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    if setup is not None:
        setup(workspace)
    provider = FakeProvider(responses)
    fake_ui = ui or FakeUI()
    permissions = PermissionManager(policy, approver or AutoApprover())
    agent = Agent(
        config=config or make_config(),
        workspace=workspace,
        provider=provider,
        tools=build_default_registry(search_provider=search_provider),
        permissions=permissions,
        ui=fake_ui,
        plan_mode=plan_mode,
    )
    return agent, provider, fake_ui, permissions


def tool_names(request: dict[str, Any]) -> set[str]:
    return {spec["function"]["name"] for spec in request["tools"]}


def test_plain_answer_streams_and_finishes(tmp_path: Path) -> None:
    agent, provider, ui, _ = make_agent(
        tmp_path,
        [
            make_response(
                "Hello there",
                reasoning="Thinking hard",
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            )
        ],
    )
    result = agent.run_turn("Hi")

    assert result.stop_reason == "complete"
    assert result.steps == 1
    assert result.content == "Hello there"
    assert result.prompt_tokens == 10
    assert result.completion_tokens == 5
    assert result.elapsed >= 0

    assert "".join(ui.text_parts) == "Hello there"
    assert "".join(ui.reasoning_parts) == "Thinking hard"
    assert ui.events[0] == ("stream_start", 1)
    assert ("reasoning", "Thinking hard") in ui.events
    assert ("text", "Hello there") in ui.events
    assert ui.events[-2:] == [("stream_end",), ("turn_summary", "complete")]
    assert ui.summaries == [
        {
            "steps": 1,
            "elapsed": result.elapsed,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "stop_reason": "complete",
        }
    ]

    assert len(provider.calls) == 1
    request = provider.calls[0]
    assert tool_names(request) == ALL_TOOL_NAMES
    assert [m["role"] for m in request["messages"]] == ["system", "user"]
    assert request["messages"][1]["content"] == "Hi"

    assert agent.context.history == [
        {"role": "user", "content": "Hi"},
        {
            "role": "assistant",
            "content": "Hello there",
            "reasoning_content": "Thinking hard",
        },
    ]


def test_tool_calling_loop_reads_file_and_returns_final_answer(tmp_path: Path) -> None:
    def setup(workspace: Path) -> None:
        (workspace / "notes.txt").write_text("alpha\nbeta\n", encoding="utf-8")

    agent, provider, ui, _ = make_agent(
        tmp_path,
        [
            make_response(
                "",
                reasoning="checking",
                tool_calls=[make_call("read_file", {"path": "notes.txt"}, call_id="call_read")],
                usage={"prompt_tokens": 20, "completion_tokens": 3},
            ),
            make_response(
                "The file has alpha and beta.",
                usage={"prompt_tokens": 30, "completion_tokens": 8},
            ),
        ],
        setup=setup,
    )
    result = agent.run_turn("Read notes.txt")

    assert result.stop_reason == "complete"
    assert result.steps == 2
    assert result.content == "The file has alpha and beta."
    assert result.prompt_tokens == 50
    assert result.completion_tokens == 11

    assert len(provider.calls) == 2
    second_messages = provider.calls[1]["messages"]
    assert [m["role"] for m in second_messages] == ["system", "user", "assistant", "tool"]
    assistant = second_messages[2]
    assert assistant["content"] == ""
    assert assistant["reasoning_content"] == "checking"
    assert assistant["tool_calls"] == [
        {
            "id": "call_read",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "notes.txt"}'},
        }
    ]
    tool_message = second_messages[3]
    assert tool_message["tool_call_id"] == "call_read"
    assert "notes.txt (lines 1-2 of 2):" in tool_message["content"]
    assert "1 | alpha" in tool_message["content"]
    assert "2 | beta" in tool_message["content"]

    assert ui.tool_starts == [("read_file", {"path": "notes.txt"})]
    assert len(ui.tool_ends) == 1
    name, ok, summary, duration = ui.tool_ends[0]
    assert (name, ok) == ("read_file", True)
    assert summary == "notes.txt · lines 1-2"
    assert duration >= 0
    assert ui.summaries[0]["steps"] == 2
    assert "".join(ui.text_parts) == "The file has alpha and beta."

    assert [m["role"] for m in agent.context.history] == ["user", "assistant", "tool", "assistant"]
    assert agent.context.history[-1]["content"] == "The file has alpha and beta."


def test_multiple_tool_calls_execute_in_order_and_all_results_are_returned(tmp_path: Path) -> None:
    def setup(workspace: Path) -> None:
        (workspace / "a.txt").write_text("A\n", encoding="utf-8")
        (workspace / "b.txt").write_text("BB\n", encoding="utf-8")

    agent, provider, ui, _ = make_agent(
        tmp_path,
        [
            make_response(
                "",
                tool_calls=[
                    make_call("read_file", {"path": "a.txt"}, call_id="call_a"),
                    make_call("read_file", {"path": "b.txt"}, call_id="call_b"),
                ],
            ),
            make_response("Done"),
        ],
        setup=setup,
    )
    result = agent.run_turn("Read both")
    assert result.stop_reason == "complete"
    assert [m["role"] for m in agent.context.history] == ["user", "assistant", "tool", "tool", "assistant"]
    assert [m["tool_call_id"] for m in agent.context.history[2:4]] == ["call_a", "call_b"]
    assert "1 | A" in agent.context.history[2]["content"]
    assert "1 | BB" in agent.context.history[3]["content"]
    assert [m["role"] for m in provider.calls[1]["messages"]] == ["system", "user", "assistant", "tool", "tool"]
    assert [name for name, _args in ui.tool_starts] == ["read_file", "read_file"]


def test_write_requires_approval_and_denial_is_fed_back(tmp_path: Path) -> None:
    approver = ScriptedApprover([ApprovalDecision.DENY])
    agent, provider, ui, _ = make_agent(
        tmp_path,
        [
            make_response("", tool_calls=[make_call("write_file", {"path": "x.txt", "content": "new\n"}, call_id="call_w")]),
            make_response("Understood, I will not write it."),
        ],
        approver=approver,
    )
    result = agent.run_turn("Create x.txt")
    assert result.stop_reason == "complete"
    assert not (agent.workspace / "x.txt").exists()
    assert len(approver.requests) == 1
    assert approver.requests[0].tool == "write_file"
    tool_message = agent.context.history[2]
    assert tool_message["role"] == "tool"
    assert "Permission denied" in tool_message["content"]
    assert ui.tool_ends[0][1] is False
    assert ui.tool_ends[0][2] == "denied"
    assert "Permission denied" in provider.calls[1]["messages"][-1]["content"]


def test_write_allowed_by_user_creates_file(tmp_path: Path) -> None:
    approver = RecordingApprover(ApprovalDecision.ALLOW)
    agent, provider, ui, _ = make_agent(
        tmp_path,
        [
            make_response("", tool_calls=[make_call("write_file", {"path": "x.txt", "content": "new\n"}, call_id="call_w")]),
            make_response("Created x.txt."),
        ],
        approver=approver,
    )
    result = agent.run_turn("Create x.txt")
    assert result.stop_reason == "complete"
    assert (agent.workspace / "x.txt").read_text(encoding="utf-8") == "new\n"
    assert len(approver.requests) == 1
    assert approver.requests[0].action == "Create x.txt"
    assert "Wrote x.txt" in agent.context.history[2]["content"]
    assert ui.tool_ends[0][1] is True


def test_allow_for_session_reuses_grant_for_same_tool(tmp_path: Path) -> None:
    approver = ScriptedApprover([ApprovalDecision.ALLOW_SESSION])
    agent, _provider, _ui, permissions = make_agent(
        tmp_path,
        [
            make_response(
                "",
                tool_calls=[
                    make_call("write_file", {"path": "a.txt", "content": "a\n"}, call_id="call_a"),
                    make_call("write_file", {"path": "b.txt", "content": "b\n"}, call_id="call_b"),
                ],
            ),
            make_response("Both written."),
        ],
        approver=approver,
    )
    result = agent.run_turn("Write two files")
    assert result.stop_reason == "complete"
    assert len(approver.requests) == 1
    assert permissions.session_allowed == {"write_file"}
    assert (agent.workspace / "a.txt").exists() and (agent.workspace / "b.txt").exists()


def test_auto_policy_skips_approver(tmp_path: Path) -> None:
    approver = RecordingApprover(ApprovalDecision.DENY)
    agent, _provider, _ui, permissions = make_agent(
        tmp_path,
        [
            make_response("", tool_calls=[make_call("write_file", {"path": "auto.txt", "content": "ok\n"}, call_id="call_w")]),
            make_response("Done"),
        ],
        approver=approver,
        policy="auto",
    )
    result = agent.run_turn("Write it")
    assert result.stop_reason == "complete"
    assert (agent.workspace / "auto.txt").read_text(encoding="utf-8") == "ok\n"
    assert approver.requests == []
    assert permissions.approved_count == 1


def test_plan_mode_filters_tools_and_blocks_mutations(tmp_path: Path) -> None:
    def setup(workspace: Path) -> None:
        (workspace / "app.py").write_text("x = 1\n", encoding="utf-8")

    agent, provider, ui, _ = make_agent(
        tmp_path,
        [
            make_response("", tool_calls=[make_call("write_file", {"path": "app.py", "content": "HACKED\n"}, call_id="call_w")]),
            make_response("Plan complete."),
        ],
        plan_mode=True,
        setup=setup,
    )
    result = agent.run_turn("Change app.py")
    assert result.stop_reason == "complete"
    assert (agent.workspace / "app.py").read_text(encoding="utf-8") == "x = 1\n"
    assert tool_names(provider.calls[0]) == PLAN_TOOL_NAMES
    assert tool_names(provider.calls[1]) == PLAN_TOOL_NAMES
    tool_message = agent.context.history[2]
    assert "disabled in Plan mode" in tool_message["content"]
    assert "write_file" not in tool_message["content"].split("Available tools:")[1].split(".")[0]
    assert ui.tool_ends[0][1] is False
    assert ui.tool_ends[0][2] == "blocked in plan mode"
    assert "Plan mode (ACTIVE)" in provider.calls[0]["messages"][0]["content"]


def test_plan_mode_allows_update_plan_and_reflects_todos_in_prompt(tmp_path: Path) -> None:
    agent, provider, ui, _ = make_agent(
        tmp_path,
        [
            make_response(
                "",
                tool_calls=[
                    make_call(
                        "update_plan",
                        {
                            "todos": [
                                {"content": "Inspect the code", "status": "in_progress"},
                                {"content": "Write the plan", "status": "pending"},
                            ]
                        },
                        call_id="call_plan",
                    )
                ],
            ),
            make_response("Here is the plan."),
        ],
        plan_mode=True,
    )
    result = agent.run_turn("Plan a change")
    assert result.stop_reason == "complete"
    assert [(item.content, item.status) for item in agent.plan.items] == [
        ("Inspect the code", "in_progress"),
        ("Write the plan", "pending"),
    ]
    assert ui.todos == [[("Inspect the code", "in_progress"), ("Write the plan", "pending")]]
    second_system = provider.calls[1]["messages"][0]["content"]
    assert "Plan mode (ACTIVE)" in second_system
    assert "Current todo list" in second_system
    assert "[~] 1. Inspect the code" in second_system
    assert "[ ] 2. Write the plan" in second_system
    assert "Todo list updated (0/2 completed)" in agent.context.history[2]["content"]


def test_update_plan_progresses_to_all_completed(tmp_path: Path) -> None:
    agent, provider, ui, _ = make_agent(
        tmp_path,
        [
            make_response(
                "",
                tool_calls=[
                    make_call(
                        "update_plan",
                        {
                            "todos": [
                                {"content": "Step one", "status": "in_progress"},
                                {"content": "Step two", "status": "pending"},
                            ]
                        },
                        call_id="plan_1",
                    )
                ],
            ),
            make_response(
                "",
                tool_calls=[
                    make_call(
                        "update_plan",
                        {
                            "todos": [
                                {"content": "Step one", "status": "completed"},
                                {"content": "Step two", "status": "in_progress"},
                            ]
                        },
                        call_id="plan_2",
                    )
                ],
            ),
            make_response(
                "",
                tool_calls=[
                    make_call(
                        "update_plan",
                        {
                            "todos": [
                                {"content": "Step one", "status": "completed"},
                                {"content": "Step two", "status": "completed"},
                            ]
                        },
                        call_id="plan_3",
                    )
                ],
            ),
            make_response("All done."),
        ],
    )
    result = agent.run_turn("Do two steps")
    assert result.stop_reason == "complete"
    assert result.steps == 4
    assert agent.plan.progress == "2/2"
    assert ui.todos[-1] == [("Step one", "completed"), ("Step two", "completed")]
    assert "Todo list updated (1/2 completed)" in agent.context.history[4]["content"]
    assert "Todo list updated (2/2 completed)" in agent.context.history[6]["content"]


def test_unknown_tool_bad_arguments_and_tool_errors_are_reported_to_model(tmp_path: Path) -> None:
    def setup(workspace: Path) -> None:
        (workspace / "a.txt").write_text("A\n", encoding="utf-8")

    agent, provider, ui, _ = make_agent(
        tmp_path,
        [
            make_response(
                "",
                tool_calls=[
                    make_call("does_not_exist", {}, call_id="c1"),
                    make_call("read_file", {}, call_id="c2", raw="{bad", parse_error="Expecting value"),
                    make_call("read_file", {"path": "a.txt", "bogus": 1}, call_id="c3"),
                ],
            ),
            make_response("Recovered."),
        ],
        setup=setup,
    )
    result = agent.run_turn("Exercise errors")
    assert result.stop_reason == "complete"
    assert result.steps == 2
    assert len(provider.calls) == 2

    tool_messages = [m for m in agent.context.history if m["role"] == "tool"]
    assert len(tool_messages) == 3
    assert "unknown tool 'does_not_exist'" in tool_messages[0]["content"]
    assert "could not parse arguments for read_file" in tool_messages[1]["content"]
    assert "Unknown argument" in tool_messages[2]["content"]
    assert [entry[1] for entry in ui.tool_ends] == [False, False, False]
    assert ui.tool_ends[0][2] == "unknown tool"
    assert ui.tool_ends[1][2] == "invalid arguments"
    assert ui.tool_ends[2][2].startswith("Unknown argument")


def test_unexpected_tool_exception_is_returned_to_model(tmp_path: Path) -> None:
    def explode(args: dict[str, Any], ctx: Any) -> Any:
        raise RuntimeError("kaboom")

    registry = ToolRegistry(
        [Tool(name="explode", description="Explodes.", parameters={"type": "object"}, handler=explode)]
    )
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = FakeProvider([make_response("", tool_calls=[make_call("explode", {}, call_id="c1")]), make_response("ok")])
    ui = FakeUI()
    agent = Agent(
        config=make_config(),
        workspace=workspace,
        provider=provider,
        tools=registry,
        permissions=PermissionManager("auto", AutoApprover()),
        ui=ui,
    )
    result = agent.run_turn("go")
    assert result.stop_reason == "complete"
    assert "Error: RuntimeError: kaboom" in agent.context.history[2]["content"]
    assert ui.tool_ends[0][1] is False
    assert ui.tool_ends[0][2] == "tool failed"


def test_max_steps_terminates_loop(tmp_path: Path) -> None:
    def setup(workspace: Path) -> None:
        (workspace / "a.txt").write_text("A\n", encoding="utf-8")

    agent, provider, ui, _ = make_agent(
        tmp_path,
        [
            make_response("", tool_calls=[make_call("read_file", {"path": "a.txt"}, call_id="c1")]),
            make_response("", tool_calls=[make_call("read_file", {"path": "a.txt"}, call_id="c2")]),
            make_response("never reached"),
        ],
        config=make_config(max_steps=2),
        setup=setup,
    )
    result = agent.run_turn("Loop forever")
    assert result.stop_reason == "max_steps"
    assert result.steps == 2
    assert len(provider.calls) == 2
    assert agent.context.history[-1]["role"] == "tool"
    assert any("Stopped after 2 step(s) (max_steps)" in warning for warning in ui.warnings)
    assert ui.summaries[-1]["stop_reason"] == "max_steps"
    assert ui.summaries[-1]["steps"] == 2


def test_length_finish_reason_warns_about_truncation(tmp_path: Path) -> None:
    agent, _provider, ui, _ = make_agent(
        tmp_path,
        [make_response("partial answer", finish_reason="length")],
    )
    result = agent.run_turn("Explain everything")
    assert result.stop_reason == "complete"
    assert result.content == "partial answer"
    assert any("output limit (max_tokens)" in warning for warning in ui.warnings)


def test_cancel_during_tool_keeps_transcript_valid_for_next_turn(tmp_path: Path) -> None:
    approver = ScriptedApprover([KeyboardInterrupt()])
    agent, provider, ui, _ = make_agent(
        tmp_path,
        [
            make_response(
                "",
                tool_calls=[
                    make_call("write_file", {"path": "a.txt", "content": "a\n"}, call_id="call_a"),
                    make_call("write_file", {"path": "b.txt", "content": "b\n"}, call_id="call_b"),
                ],
            ),
            make_response("Recovered after cancel."),
        ],
        approver=approver,
    )
    result = agent.run_turn("Write two files")
    assert result.stop_reason == "cancelled"
    assert result.steps == 1
    assert not (agent.workspace / "a.txt").exists()
    assert not (agent.workspace / "b.txt").exists()
    assert [m["role"] for m in agent.context.history] == ["user", "assistant", "tool", "tool"]
    assert [m["tool_call_id"] for m in agent.context.history[2:]] == ["call_a", "call_b"]
    assert all("Cancelled by user" in m["content"] for m in agent.context.history[2:])
    assert ui.tool_ends[0][1] is False
    assert ui.tool_ends[0][2] == "cancelled"
    assert ui.summaries[-1]["stop_reason"] == "cancelled"

    # The conversation can continue and now has a valid tool-result pairing.
    second = agent.run_turn("Try something else")
    assert second.stop_reason == "complete"
    roles = [m["role"] for m in provider.calls[1]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "tool", "user"]
    assert agent.context.history[-1]["content"] == "Recovered after cancel."


class InterruptingProvider(LLMProvider):
    def __init__(self) -> None:
        self.calls = 0

    def stream_chat(self, messages, tools, *, on_text=None, on_reasoning=None) -> LLMResponse:
        self.calls += 1
        if on_reasoning is not None:
            on_reasoning("about to stop")
        if on_text is not None:
            on_text("partial")
        raise KeyboardInterrupt


def test_cancel_during_stream_discards_partial_assistant_message(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ui = FakeUI()
    provider = InterruptingProvider()
    agent = Agent(
        config=make_config(),
        workspace=workspace,
        provider=provider,
        tools=build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=ui,
    )
    result = agent.run_turn("Hi")
    assert result.stop_reason == "cancelled"
    assert agent.context.history == [{"role": "user", "content": "Hi"}]
    assert "".join(ui.text_parts) == "partial"
    assert "".join(ui.reasoning_parts) == "about to stop"
    assert ("stream_end",) in ui.events
    assert ui.summaries[-1]["stop_reason"] == "cancelled"


def test_llm_error_propagates_and_closes_stream_ui(tmp_path: Path) -> None:
    error = LLMError("Model request failed (HTTP 401)", status_code=401, hint="Check the key.")
    agent, provider, ui, _ = make_agent(tmp_path, [error])
    with pytest.raises(LLMError) as exc_info:
        agent.run_turn("Hi")
    assert exc_info.value is error
    assert agent.context.history == [{"role": "user", "content": "Hi"}]
    assert ui.events == [("stream_start", 1), ("stream_end",)]
    assert ui.summaries == []


def test_reset_and_set_plan_mode(tmp_path: Path) -> None:
    agent, provider, ui, permissions = make_agent(
        tmp_path,
        [make_response("hi")],
        policy="ask",
    )
    agent.run_turn("hello")
    agent.plan.set_items([{"content": "task", "status": "in_progress"}])
    permissions.session_allowed.add("write_file")
    assert agent.plan_mode is False

    agent.set_plan_mode(True)
    assert agent.plan_mode is True and agent.context.plan_mode is True
    agent.reset()
    assert agent.context.history == []
    assert agent.plan.total == 0
    assert permissions.session_allowed == set()
    assert provider.new_sessions == 1
    assert agent.plan_mode is True  # mode is not reset by /clear
    assert ui.rendered_todos == []


class RecordingSearchProvider:
    name = "fake-ddgs"

    def __init__(self, error: BaseException | None = None) -> None:
        self.calls: list[tuple[str, int]] = []
        self.error = error

    def search(self, query: str, *, max_results: int) -> list[SearchResult]:
        self.calls.append((query, max_results))
        if self.error is not None:
            raise self.error
        slot = len(self.calls)
        return [
            SearchResult(
                title=f"{query} result {index + 1}",
                url=f"https://example.com/{slot}/{index + 1}",
                snippet=f"snippet {index + 1}",
                source="",
            )
            for index in range(max_results)
        ]


def test_agent_runs_multiple_web_search_calls_across_loop(tmp_path: Path) -> None:
    search = RecordingSearchProvider()
    approver = RecordingApprover(ApprovalDecision.DENY)
    agent, provider, ui, _ = make_agent(
        tmp_path,
        [
            make_response(
                "",
                tool_calls=[
                    make_call("web_search", {"query": "first query", "max_results": 2}, call_id="call_web1"),
                    make_call("web_search", {"query": "second query"}, call_id="call_web2"),
                ],
            ),
            make_response(
                "",
                tool_calls=[
                    make_call("web_search", {"query": "third query", "max_results": 1}, call_id="call_web3")
                ],
            ),
            make_response("Research complete."),
        ],
        approver=approver,
        search_provider=search,
    )
    result = agent.run_turn("Research the topic")

    assert result.stop_reason == "complete"
    assert result.steps == 3
    assert result.content == "Research complete."
    assert search.calls == [("first query", 2), ("second query", 5), ("third query", 1)]
    assert approver.requests == []

    history = agent.context.history
    assert [message["role"] for message in history] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    payloads = [json.loads(message["content"]) for message in history if message["role"] == "tool"]
    assert [len(payload["results"]) for payload in payloads] == [2, 5, 1]
    assert all(payload["provider"] == "fake-ddgs" for payload in payloads)
    assert all(payload["untrusted"] is True for payload in payloads)
    assert all("untrusted external content" in payload["notice"] for payload in payloads)
    assert payloads[0]["query"] == "first query"
    assert payloads[0]["results"][0] == {
        "title": "first query result 1",
        "url": "https://example.com/1/1",
        "snippet": "snippet 1",
        "source": "example.com",
    }

    assert tool_names(provider.calls[-1]) == ALL_TOOL_NAMES
    assert [message["role"] for message in provider.calls[-1]["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
        "tool",
    ]
    assert [name for name, _args in ui.tool_starts] == ["web_search", "web_search", "web_search"]
    assert all(entry[1] is True for entry in ui.tool_ends)
    assert [entry[2] for entry in ui.tool_ends] == ["2 results", "5 results", "1 result"]


def test_agent_continues_when_web_search_fails(tmp_path: Path) -> None:
    search = RecordingSearchProvider(error=TimeoutError("search backend slow"))
    agent, provider, ui, _ = make_agent(
        tmp_path,
        [
            make_response("", tool_calls=[make_call("web_search", {"query": "latest docs"}, call_id="call_web")]),
            make_response("Search failed; continuing without it."),
        ],
        search_provider=search,
    )
    result = agent.run_turn("Research the topic")

    assert result.stop_reason == "complete"
    assert result.steps == 2
    assert result.content == "Search failed; continuing without it."
    assert search.calls == [("latest docs", 5)]
    tool_message = agent.context.history[2]
    assert tool_message["role"] == "tool"
    assert "Error: Web search timed out after 10s" in tool_message["content"]
    assert "Traceback" not in tool_message["content"]
    assert len(provider.calls) == 2
    assert ui.tool_ends[0][1] is False
    assert "timed out" in ui.tool_ends[0][2]


def test_plan_mode_allows_web_search(tmp_path: Path) -> None:
    search = RecordingSearchProvider()
    agent, provider, ui, _ = make_agent(
        tmp_path,
        [
            make_response(
                "",
                tool_calls=[make_call("web_search", {"query": "python docs", "max_results": 1}, call_id="call_web")],
            ),
            make_response("Plan ready."),
        ],
        plan_mode=True,
        search_provider=search,
    )
    result = agent.run_turn("Research the docs")
    assert result.stop_reason == "complete"
    assert search.calls == [("python docs", 1)]
    assert tool_names(provider.calls[0]) == PLAN_TOOL_NAMES
    payload = json.loads(agent.context.history[2]["content"])
    assert payload["results"][0]["title"] == "python docs result 1"
    assert ui.tool_ends[0][1] is True
