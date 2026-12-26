from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from pico_core.agent import Agent
from pico_core.sessions.compaction import (
    CompactionError,
    CompactionManager,
    CompactionPersistenceError,
    CompactionPolicy,
    CompactionSummaryError,
    ContextEstimator,
    MAX_ACTIVE_TOOL_OUTPUT_CHARS,
    REQUIRED_SUMMARY_HEADINGS,
    build_summary_request,
    is_context_overflow_error,
    project_tool_outputs,
    select_cut_point,
    validate_compaction_summary,
)
from pico_core.config import Config
from pico_core.errors import LLMError, ToolError
from pico_core.providers.llm import LLMResponse, ToolCall
from pico_core.permissions import AutoApprover, PermissionManager
from pico_core.tui.repl import _handle_command
from pico_core.sessions.manager import SessionEntry, SessionManager
from pico_core.tools import Tool, ToolRegistry, ToolResult, build_default_registry
from tests.helpers import (
    FakeProvider,
    FakeUI,
    make_call,
    make_compaction_summary,
    make_config,
    make_response,
)


def _entry(index: int, message: dict[str, Any] | None = None, **fields: Any) -> SessionEntry:
    payload: dict[str, Any] = {}
    if message is not None:
        payload["message"] = message
    payload.update(fields)
    return SessionEntry(
        id=f"e{index}",
        parent_id=f"e{index - 1}" if index > 0 else None,
        type="message" if message is not None else "custom",
        timestamp="2026-01-01T00:00:00.000Z",
        fields=payload,
    )


def _tool_echo() -> Tool:
    def handler(args: dict[str, Any], _ctx: Any) -> ToolResult:
        return ToolResult(content=str(args.get("value", "")))

    return Tool(
        name="echo",
        description="Echo a value",
        parameters={"type": "object", "properties": {"value": {"type": "string"}}},
        handler=handler,
    )


def make_session_agent(
    workspace: Path,
    session: SessionManager,
    provider: FakeProvider,
    *,
    config: Config | None = None,
    tools: ToolRegistry | None = None,
) -> tuple[Agent, FakeUI]:
    ui = FakeUI()
    agent = Agent(
        config=config or make_config(),
        workspace=workspace,
        provider=provider,
        tools=tools or build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=ui,
        session_manager=session,
    )
    return agent, ui


def test_compaction_policy_derives_budgets_from_context_window() -> None:
    default = CompactionPolicy.from_config(Config())
    assert default.enabled is True
    assert default.window_tokens == 128_000
    assert default.reserve_tokens == 8_192
    assert default.usable_tokens == 128_000 - 8_192
    assert default.trigger_threshold == 0.80
    assert default.trigger_tokens == int((128_000 - 8_192) * 0.80)
    assert default.keep_recent_tokens == 16_000
    assert default.should_compact(default.trigger_tokens) is False
    assert default.should_compact(default.trigger_tokens + 1) is True

    # Small windows cannot reserve more than the window; reserve is clamped to 25%.
    small = CompactionPolicy.from_config(Config(max_context_tokens=1000))
    assert small.reserve_tokens == 250
    assert small.usable_tokens == 750
    assert small.trigger_tokens == 600
    assert small.keep_recent_tokens == 375
    assert small.active_tool_output_limit() == 1000

    custom = CompactionPolicy.from_config(
        Config(
            max_context_tokens=20_000,
            compaction_trigger_threshold=0.70,
            compaction_reserve_tokens=2_000,
            compaction_keep_recent_tokens=5_000,
        )
    )
    assert custom.usable_tokens == 18_000
    assert custom.trigger_tokens == 12_600
    assert custom.keep_recent_tokens == 5_000

    disabled = CompactionPolicy.from_config(Config(compaction_enabled=False))
    assert disabled.enabled is False
    assert disabled.should_compact(1_000_000) is False


def test_context_estimator_uses_heuristic_and_calibrates_with_provider_usage() -> None:
    estimator = ContextEstimator()
    messages = [
        {"role": "system", "content": "s" * 400},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"a.txt"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "x" * 80},
        {"role": "user", "content": "hello"},
    ]
    tools = [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]
    raw = ContextEstimator.raw_tokens(messages, tools)
    assert raw > 100 + 20 + 4
    assert estimator.estimate(messages, tools) == raw
    assert estimator.estimate([], []) == 0

    # Actual provider token usage calibrates future estimates.
    factor = estimator.record_usage(500, raw_estimate=raw)
    assert 0.25 <= factor <= 4.0
    assert estimator.last_prompt_tokens == 500
    assert estimator.last_raw_estimate == raw
    calibrated = estimator.estimate(messages, tools)
    assert abs(calibrated - 500) <= 1

    # Invalid usage never corrupts calibration.
    previous_factor = estimator.factor
    estimator.record_usage(0, raw_estimate=raw)
    estimator.record_usage(None, raw_estimate=raw)
    estimator.record_usage(True, raw_estimate=raw)  # type: ignore[arg-type]
    assert estimator.factor == previous_factor
    estimator.record_usage(500)
    assert estimator.last_prompt_tokens == 500
    assert estimator.factor == previous_factor

    # Extreme readings are clamped instead of exploding estimates.
    estimator.record_usage(1, raw_estimate=100_000)
    assert estimator.factor == 0.25
    estimator.record_usage(1_000_000, raw_estimate=1)
    assert estimator.factor == 4.0
    estimator.reset()
    assert estimator.factor == 1.0 and estimator.last_prompt_tokens is None


def test_cut_point_selection_respects_token_budget_turns_and_tool_pairs() -> None:
    user1 = _entry(0, {"role": "user", "content": "a" * 400})
    assistant_call = _entry(
        1,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
    )
    tool1 = _entry(2, {"role": "tool", "tool_call_id": "call_1", "content": "r" * 400})
    assistant1 = _entry(3, {"role": "assistant", "content": "b" * 400})
    user2 = _entry(4, {"role": "user", "content": "c" * 400})
    assistant2 = _entry(5, {"role": "assistant", "content": "d" * 400})
    user3 = _entry(6, {"role": "user", "content": "e" * 40})
    assistant3 = _entry(7, {"role": "assistant", "content": "f" * 40})
    entries = [user1, assistant_call, tool1, assistant1, user2, assistant2, user3, assistant3]

    # Plenty of recent budget -> cut at the earliest safe later user turn (user2).
    assert select_cut_point(entries, keep_recent_tokens=10_000) == 4
    # Tight budget only fits the latest turn -> keep user3 + assistant3.
    assert select_cut_point(entries, keep_recent_tokens=1) == 6
    # Legacy message-count mode remains deterministic.
    assert select_cut_point(entries, keep_recent_messages=2) == 6
    assert select_cut_point(entries, keep_recent_messages=4) == 4
    assert select_cut_point(entries, keep_recent_messages=10) == 4

    # A split that would orphan a tool result after a user boundary is rejected.
    broken = [user1, assistant_call, user2, tool1, assistant2]
    assert select_cut_point(broken, keep_recent_tokens=10_000) is None

    # Covered tool calls without results are equally unsafe to split.
    broken_covered = [
        user1,
        assistant_call,
        user2,
        assistant2,
    ]
    assert select_cut_point(broken_covered, keep_recent_tokens=10_000) is None

    # A complete tool pair before the cut is preserved together.
    balanced = [user1, assistant_call, tool1, assistant1, user2, assistant2]
    assert select_cut_point(balanced, keep_recent_tokens=10_000) == 4


def test_summary_prompt_structure_validation_and_truncation() -> None:
    previous = make_compaction_summary("Old goal marker")
    messages = [
        {"role": "user", "content": "UNIQUE_USER_MARKER " + ("u" * 20_000)},
        {
            "role": "assistant",
            "content": "Working on it",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"src/app.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "z" * 12_000},
    ]
    request = build_summary_request(previous, messages)
    assert [message["role"] for message in request] == ["system", "user"]
    assert "Do NOT continue the original task" in request[0]["content"]
    assert "Do NOT call tools" in request[0]["content"]
    for heading in REQUIRED_SUMMARY_HEADINGS:
        assert heading in request[0]["content"]
    user_prompt = request[1]["content"]
    assert "summarization request" in user_prompt
    assert "## Previous Compaction Summary" in user_prompt
    assert "Old goal marker" in user_prompt
    assert "Do not start from scratch" in user_prompt
    assert "UNIQUE_USER_MARKER" in user_prompt
    assert "name=read_file" in user_prompt
    assert "src/app.py" in user_prompt
    assert "[truncated in summarization input only]" in user_prompt

    summaries = [
        make_compaction_summary("Goal A"),
        "```markdown\n" + make_compaction_summary("Goal Fenced") + "\n```",
        "\r\n" + make_compaction_summary("Goal CRLF").replace("\n", "\r\n") + "\r\n",
    ]
    normalized = [validate_compaction_summary(summary) for summary in summaries]
    assert all(item.startswith("# Compaction Summary") for item in normalized)
    assert "\r" not in normalized[-1]

    for invalid in (
        "",
        "   ",
        "Here is a summary: everything is done.",
        "# Other Heading\n## Current Goal\n...",
        make_compaction_summary("Goal").replace("## Critical Context", "## Missing"),
        make_compaction_summary("Goal").replace("## Next Steps", "## Later"),
    ):
        with pytest.raises(CompactionSummaryError):
            validate_compaction_summary(invalid)


def test_tool_output_projection_clips_only_the_active_copy() -> None:
    huge = "H" * (MAX_ACTIVE_TOOL_OUTPUT_CHARS + 500)
    messages = [
        {"role": "user", "content": "run"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "echo", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": huge},
        {"role": "assistant", "content": "done"},
    ]
    projected = project_tool_outputs(messages, max_chars=2000)
    assert [message["role"] for message in projected] == ["user", "assistant", "tool", "assistant"]
    assert projected[2]["tool_call_id"] == "call_1"
    assert len(projected[2]["content"]) < len(huge)
    assert projected[2]["content"].startswith("H" * 2000)
    assert "tool output clipped for active context" in projected[2]["content"]
    assert projected[2]["content"].endswith("full result remains in session history]")
    assert messages[2]["content"] == huge  # original list untouched
    assert projected[1]["tool_calls"][0]["id"] == "call_1"


def test_compaction_manager_iterative_records_preserve_raw_history(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    session = SessionManager.create(
        workspace, base_dir=tmp_path / "sessions", metadata={"model": "m"}
    )
    u1 = session.append_message({"role": "user", "content": "First question"})
    a1 = session.append_message({"role": "assistant", "content": "First answer"})
    u2 = session.append_message({"role": "user", "content": "Second question"})
    a2 = session.append_message({"role": "assistant", "content": "Second answer"})
    first_summary = make_compaction_summary(
        "Goal one marker", completed=["First answer delivered"]
    )
    second_summary = make_compaction_summary(
        "Goal two marker", technical=["Preserved first decision marker"]
    )
    provider = FakeProvider(
        [
            make_response(first_summary, usage={"prompt_tokens": 500, "completion_tokens": 90}),
            make_response(second_summary, usage={"prompt_tokens": 600, "completion_tokens": 95}),
        ]
    )
    compactor = CompactionManager(workspace, make_config(), session, provider=provider)
    raw_line_count = len(session.session_file.read_text(encoding="utf-8").splitlines())

    first = compactor.compact(trigger="manual")
    assert first is not None and first.type == "compaction"
    assert first.summary == first_summary.strip()
    assert first.get("firstKeptEntryId") == u2.id
    assert first.get("coveredEntryIds") == [u1.id, a1.id]
    assert first.get("messageCount") == 2
    assert first.get("summaryVersion") == 1
    assert first.get("trigger") == "manual"
    assert first.get("tokensBefore") > 0 and first.get("tokensAfter") > 0
    assert first.get("usage") == {"prompt_tokens": 500, "completion_tokens": 90}
    assert first.get("previousCompactionId") is None
    assert session.leaf_id == first.id
    assert all(entry.id in session.index.entries for entry in (u1, a1, u2, a2))
    assert len(session.session_file.read_text(encoding="utf-8").splitlines()) == raw_line_count + 1
    context = session.build_conversation_context()
    assert context[0]["role"] == "user"
    assert "<conversation_summary>" in context[0]["content"]
    assert "Goal one marker" in context[0]["content"]
    assert [message["content"] for message in context[1:]] == [
        "Second question",
        "Second answer",
    ]
    # Summarization used a dedicated system+user request and no tools.
    assert len(provider.calls) == 1
    assert provider.calls[0]["tools"] == []
    assert provider.calls[0]["messages"][0]["role"] == "system"
    assert "Do NOT continue the original task" in provider.calls[0]["messages"][0]["content"]
    assert "First question" in provider.calls[0]["messages"][1]["content"]
    assert "Second question" not in provider.calls[0]["messages"][1]["content"]

    # Add more turns after the first compaction; compact iteratively.
    u3 = session.append_message({"role": "user", "content": "Third question"})
    a3 = session.append_message({"role": "assistant", "content": "Third answer"})
    u4 = session.append_message({"role": "user", "content": "Fourth question"})
    a4 = session.append_message({"role": "assistant", "content": "Fourth answer"})
    second = compactor.compact(trigger="auto")
    assert second is not None and second.type == "compaction"
    assert second.summary == second_summary.strip()
    assert second.get("previousCompactionId") == first.id
    assert second.get("firstKeptEntryId") == u3.id
    assert second.get("coveredEntryIds") == [u2.id, a2.id]
    assert second.get("trigger") == "auto"
    assert second.get("usage") == {"prompt_tokens": 600, "completion_tokens": 95}
    second_prompt = provider.calls[1]["messages"][1]["content"]
    assert "## Previous Compaction Summary" in second_prompt
    assert "Goal one marker" in second_prompt
    assert "Second question" in second_prompt
    assert "Third question" not in second_prompt
    final_context = session.build_conversation_context()
    assert "Goal two marker" in final_context[0]["content"]
    assert "Goal one marker" not in final_context[0]["content"]
    assert [message["content"] for message in final_context[1:]] == [
        "Third question",
        "Third answer",
        "Fourth question",
        "Fourth answer",
    ]
    # Every original message entry still exists in raw history/file.
    all_ids = set(session.index.entries)
    assert {u1.id, a1.id, u2.id, a2.id, u3.id, a3.id, u4.id, a4.id} <= all_ids
    reloaded = SessionManager.load(session.session_id, workspace=workspace, base_dir=tmp_path / "sessions")
    assert reloaded.build_conversation_context() == final_context
    assert len([entry for entry in reloaded.get_branch() if entry.type == "compaction"]) == 2
    assert [entry.summary for entry in reloaded.get_branch() if entry.type == "compaction"] == [
        first_summary.strip(),
        second_summary.strip(),
    ]


def test_compaction_failures_preserve_original_history_and_raise_clear_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    session = SessionManager.create(workspace, base_dir=tmp_path / "sessions")
    for index in range(2):
        session.append_message({"role": "user", "content": f"Question {index}"})
        session.append_message({"role": "assistant", "content": f"Answer {index}"})
    before_bytes = session.session_file.read_bytes()
    before_count = session.entry_count
    before_context = session.build_conversation_context()

    invalid_provider = FakeProvider([make_response("I will just continue the task.")])
    compactor = CompactionManager(workspace, make_config(), session, provider=invalid_provider)
    with pytest.raises(CompactionSummaryError, match="Compaction Summary"):
        compactor.compact()
    assert session.session_file.read_bytes() == before_bytes
    assert session.entry_count == before_count
    assert session.build_conversation_context() == before_context

    failing_provider = FakeProvider([RuntimeError("network down")])
    compactor.set_provider(failing_provider)
    with pytest.raises(CompactionError, match="network down"):
        compactor.compact()
    assert session.session_file.read_bytes() == before_bytes

    cancelled_provider = FakeProvider([KeyboardInterrupt()])
    compactor.set_provider(cancelled_provider)
    with pytest.raises(KeyboardInterrupt):
        compactor.compact()
    assert session.session_file.read_bytes() == before_bytes

    # Empty summary from an injected summarizer is rejected.
    with pytest.raises(CompactionSummaryError, match="empty"):
        compactor.compact(summarizer=lambda _messages: "   ")
    assert session.session_file.read_bytes() == before_bytes

    # Persistence failure is wrapped; history/file remain unchanged.
    valid_provider = FakeProvider([make_response(make_compaction_summary("Persistence test"))])
    compactor.set_provider(valid_provider)

    def fail_append(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("disk full")

    monkeypatch.setattr(session, "append_compaction", fail_append)
    with pytest.raises(CompactionPersistenceError, match="disk full"):
        compactor.compact()
    assert session.session_file.read_bytes() == before_bytes
    assert session.entry_count == before_count


def test_agent_auto_compaction_failure_continues_with_original_context(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    session = SessionManager.create(workspace, base_dir=tmp_path / "sessions")
    long_user = "U" * 12_000
    long_assistant = "A" * 12_000
    provider = FakeProvider(
        [
            make_response(long_assistant),
            make_response("This is not a structured checkpoint."),
            make_response("Fallback reply"),
        ]
    )
    config = make_config(max_context_tokens=8000)
    agent, _ui = make_session_agent(workspace, session, provider, config=config)
    assert agent.run_turn(long_user).content == long_assistant
    second = agent.run_turn("Second question")
    assert second.content == "Fallback reply"
    assert len(provider.calls) == 3
    assert provider.calls[1]["tools"] == []
    assert "Do NOT continue the original task" in provider.calls[1]["messages"][0]["content"]
    assert provider.calls[2]["messages"][0]["role"] == "system"
    # No compaction record was appended; the original long context is still used.
    assert not any(entry.type == "compaction" for entry in session.order_entries())
    assert long_user in str(provider.calls[2]["messages"])
    assert "<conversation_summary>" not in str(provider.calls[2]["messages"])
    assert agent.last_compaction_error and "Compaction Summary" in agent.last_compaction_error
    assert session.build_conversation_context()[0]["content"] == long_user


def test_automatic_compaction_can_be_disabled(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    session = SessionManager.create(workspace, base_dir=tmp_path / "sessions")
    provider = FakeProvider(
        [
            make_response("A" * 12_000),
            make_response("Second reply"),
        ]
    )
    config = make_config(max_context_tokens=1000, compaction_enabled=False)
    agent, _ui = make_session_agent(workspace, session, provider, config=config)
    assert agent.run_turn("U" * 12_000).content == "A" * 12_000
    assert agent.run_turn("Second question").content == "Second reply"
    assert len(provider.calls) == 2  # no summarization call
    assert not any(entry.type == "compaction" for entry in session.order_entries())
    assert agent.compactor is not None and agent.compactor.policy().enabled is False


def test_agent_records_provider_usage_for_estimator_calibration(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    session = SessionManager.create(workspace, base_dir=tmp_path / "sessions")
    provider = FakeProvider(
        [
            make_response("First", usage={"prompt_tokens": 1800, "completion_tokens": 12, "total_tokens": 1812}),
            make_response("Second", usage={"input_tokens": 2400, "output_tokens": 10}),
        ]
    )
    agent, _ui = make_session_agent(workspace, session, provider)
    assert agent.compactor is not None
    agent.run_turn("Hello")
    estimator = agent.compactor.estimator
    assert estimator.last_prompt_tokens == 1800
    assert estimator.last_completion_tokens == 12
    assert estimator.last_raw_estimate and estimator.factor != 1.0
    first_factor = estimator.factor
    agent.run_turn("Again")
    assert estimator.last_prompt_tokens == 2400
    assert estimator.last_completion_tokens == 10
    assert estimator.factor != first_factor


def test_overlong_tool_result_triggers_compaction_without_invalid_tool_sequences(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    session = SessionManager.create(workspace, base_dir=tmp_path / "sessions")
    # Seed enough older turns to sit just below the compaction threshold, while the
    # projected latest tool result is what pushes the next request over it.
    for index in range(4):
        session.append_message({"role": "user", "content": f"Old question {index} " + "o" * 3000})
        session.append_message({"role": "assistant", "content": f"Old answer {index} " + "p" * 3000})
    provider = FakeProvider(
        [
            make_response(
                "",
                tool_calls=[
                    make_call("echo", {"value": "H" * 60_000}, call_id="huge_call")
                ],
            ),
            make_response(make_compaction_summary("Huge tool result test", technical=["Huge tool output happened"])),
            make_response("Final after huge tool"),
        ]
    )
    config = make_config(max_context_tokens=24000)
    agent, _ui = make_session_agent(
        workspace,
        session,
        provider,
        config=config,
        tools=ToolRegistry([_tool_echo()]),
    )
    result = agent.run_turn("Run the huge echo tool")
    assert result.content == "Final after huge tool"
    assert len(provider.calls) == 3
    # The first main request stays below the trigger; the summary is not called yet.
    first_main_roles = [message["role"] for message in provider.calls[0]["messages"]]
    assert first_main_roles[-1] == "user"
    summary_call = provider.calls[1]
    assert "Do NOT continue the original task" in summary_call["messages"][0]["content"]
    # Older turns were summarized; the current turn with the huge tool result is retained.
    assert "Old question 0" in summary_call["messages"][1]["content"]
    assert "huge_call" not in summary_call["messages"][1]["content"]
    final_messages = provider.calls[2]["messages"]
    assert final_messages[0]["role"] == "system"
    assert "<conversation_summary>" in final_messages[1]["content"]
    # The active projection keeps a valid assistant tool_call -> tool result pair.
    roles = [message["role"] for message in final_messages]
    tool_index = roles.index("tool")
    assert roles[tool_index - 1] == "assistant"
    assert final_messages[tool_index]["tool_call_id"] == "huge_call"
    assert final_messages[tool_index - 1]["tool_calls"][0]["id"] == "huge_call"
    projected_tool = final_messages[tool_index]["content"]
    assert "tool output clipped for active context" in projected_tool
    assert len(projected_tool) < 10_000
    # Raw session history still contains the complete huge tool result.
    raw_tool_entries = [
        entry
        for entry in session.order_entries()
        if entry.type == "message" and entry.message and entry.message.get("role") == "tool"
    ]
    assert len(raw_tool_entries) == 1
    assert raw_tool_entries[0].message["content"] == "H" * 60_000
    compactions = [entry for entry in session.get_branch() if entry.type == "compaction"]
    assert len(compactions) == 1
    assert compactions[0].get("trigger") == "auto"
    assert compactions[0].get("firstKeptEntryId") is not None
    assert "Huge tool result test" in compactions[0].summary


def test_provider_overflow_triggers_bounded_compaction_recovery(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    session = SessionManager.create(workspace, base_dir=tmp_path / "sessions")
    session.append_message({"role": "user", "content": "Earlier question"})
    session.append_message({"role": "assistant", "content": "Earlier answer"})
    overflow = LLMError(
        "Model request failed (HTTP 400): maximum context length exceeded",
        status_code=400,
    )
    provider = FakeProvider(
        [
            overflow,
            make_response(
                make_compaction_summary("Overflow recovery goal", technical=["Earlier question was answered"]),
                usage={"prompt_tokens": 400, "completion_tokens": 70},
            ),
            make_response("Recovered after overflow"),
        ]
    )
    agent, _ui = make_session_agent(workspace, session, provider)
    result = agent.run_turn("New question after overflow")
    assert result.content == "Recovered after overflow"
    assert len(provider.calls) == 3
    # Call 1: failed main request. Call 2: separate summary request. Call 3: retried main.
    assert "New question after overflow" in str(provider.calls[0]["messages"])
    summary_call = provider.calls[1]
    assert summary_call["tools"] == []
    assert "Do NOT continue" in summary_call["messages"][0]["content"]
    assert "Earlier question" in summary_call["messages"][1]["content"]
    retried = provider.calls[2]["messages"]
    assert retried[0]["role"] == "system"
    assert "<conversation_summary>" in retried[1]["content"]
    assert "Overflow recovery goal" in retried[1]["content"]
    assert retried[-1] == {"role": "user", "content": "New question after overflow"}
    compactions = [entry for entry in session.get_branch() if entry.type == "compaction"]
    assert len(compactions) == 1
    assert compactions[0].get("trigger") == "overflow"
    # Original entries remain in raw history.
    assert any(
        entry.type == "message" and entry.message and entry.message.get("content") == "Earlier answer"
        for entry in session.order_entries()
    )
    assert agent.last_compaction_error is None


def test_overflow_recovery_failure_and_retry_bound_report_compaction_error(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    session = SessionManager.create(workspace, base_dir=tmp_path / "sessions")
    session.append_message({"role": "user", "content": "Earlier question"})
    session.append_message({"role": "assistant", "content": "Earlier answer"})
    before_entries = session.entry_count
    overflow = LLMError("HTTP 413: input is too long for context window", status_code=413)

    # Summarizer returns invalid output -> original overflow is raised with a useful hint.
    provider = FakeProvider([overflow, make_response("not a checkpoint")])
    agent, ui = make_session_agent(workspace, session, provider)
    before_entries = session.entry_count
    with pytest.raises(LLMError) as excinfo:
        agent.run_turn("Another question")
    hint = (excinfo.value.hint or "").lower()
    assert "compaction" in hint and "compaction summary" in hint
    assert len(provider.calls) == 2
    assert session.entry_count == before_entries + 1  # user message persisted, no compaction
    assert not any(entry.type == "compaction" for entry in session.order_entries())
    # Existing history remains intact even though recovery failed.
    assert any(
        entry.type == "message" and entry.message and entry.message.get("content") == "Earlier answer"
        for entry in session.order_entries()
    )

    # Always-overflowing provider: recovery attempts remain bounded.
    session2 = SessionManager.create(
        workspace, base_dir=tmp_path / "sessions2"
    )
    session2.append_message({"role": "user", "content": "Old question"})
    session2.append_message({"role": "assistant", "content": "Old answer"})
    always_overflow = FakeProvider(
        [
            overflow,
            make_response(make_compaction_summary("First recovery attempt")),
            overflow,
        ]
    )
    agent2, _ui2 = make_session_agent(workspace, session2, always_overflow)
    with pytest.raises(LLMError) as excinfo2:
        agent2.run_turn("Fresh question")
    hint2 = (excinfo2.value.hint or "").lower()
    assert "automatic context compaction could not recover" in hint2
    assert len(always_overflow.calls) == 3
    assert len([entry for entry in session2.get_branch() if entry.type == "compaction"]) == 1


def test_manual_compact_command_reports_success_invalid_output_and_cancellation(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    session = SessionManager.create(workspace, base_dir=tmp_path / "sessions")
    for index in range(2):
        session.append_message({"role": "user", "content": f"Question {index}"})
        session.append_message({"role": "assistant", "content": f"Answer {index}"})
    before = session.entry_count
    provider = FakeProvider(
        [
            make_response("bad summary"),
            KeyboardInterrupt(),
            make_response(make_compaction_summary("Manual command goal")),
        ]
    )
    agent, ui = make_session_agent(workspace, session, provider)
    before = session.entry_count  # includes the new session's initial system entry

    assert _handle_command(agent, ui, "/compact") == ("handled", None)
    assert "Compaction Summary" in ui.warnings[-1]
    assert session.entry_count == before
    assert not any(entry.type == "compaction" for entry in session.order_entries())

    assert _handle_command(agent, ui, "/compact") == ("handled", None)
    assert "cancelled" in ui.warnings[-1].lower()
    assert session.entry_count == before
    assert not any(entry.type == "compaction" for entry in session.order_entries())

    assert _handle_command(agent, ui, "/compact") == ("handled", None)
    assert "Conversation compacted into a summary" in ui.infos[-1]
    compactions = [entry for entry in session.order_entries() if entry.type == "compaction"]
    assert len(compactions) == 1
    assert compactions[0].get("trigger") == "manual"
    assert "Manual command goal" in compactions[0].summary
    assert session.entry_count == before + 1
    assert session.build_conversation_context()[0]["content"].startswith(
        "<conversation_summary>"
    )


def test_overflow_error_classification() -> None:
    assert is_context_overflow_error(
        LLMError("Model request failed (HTTP 400): context_length_exceeded", status_code=400)
    )
    assert is_context_overflow_error(
        LLMError("prompt is too long: 210000 tokens", status_code=400)
    )
    assert is_context_overflow_error(
        LLMError("Request failed (HTTP 413): reduce the length of the messages", status_code=413)
    )
    assert not is_context_overflow_error(LLMError("Invalid API key", status_code=401))
    assert not is_context_overflow_error(LLMError("rate limit", status_code=429))
    assert not is_context_overflow_error(RuntimeError("context length"))
