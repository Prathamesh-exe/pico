from __future__ import annotations

import pytest

from pico_core.errors import PlanError
from pico_core.planner import MAX_TODOS, Plan


def test_plan_update_render_and_progress() -> None:
    plan = Plan()
    assert plan.total == 0
    assert plan.current is None
    assert plan.render_lines() == []

    plan.set_items(
        [
            {"content": "  Inspect   the project ", "status": "completed"},
            {"content": "Implement the change", "status": "in_progress"},
            {"content": "Run tests", "status": "pending"},
        ]
    )
    assert plan.total == 3
    assert plan.completed == 1
    assert plan.remaining == 2
    assert plan.progress == "1/3"
    assert plan.current is not None and plan.current.content == "Implement the change"
    assert plan.render_lines() == [
        "[x] 1. Inspect the project",
        "[~] 2. Implement the change",
        "[ ] 3. Run tests",
    ]
    feedback = plan.feedback()
    assert "1/3 completed" in feedback
    assert "Implement the change" in feedback


def test_plan_defaults_missing_status_and_limits_in_progress_to_one() -> None:
    plan = Plan()
    plan.set_items(
        [
            {"content": "first", "status": "in_progress"},
            {"content": "second", "status": "in_progress"},
            {"content": "third"},
        ]
    )
    assert [item.status for item in plan.items] == ["in_progress", "pending", "pending"]


def test_plan_current_falls_back_to_pending_then_none() -> None:
    plan = Plan()
    plan.set_items([{"content": "a", "status": "completed"}, {"content": "b", "status": "pending"}])
    assert plan.current is not None and plan.current.content == "b"
    plan.set_items([{"content": "a", "status": "completed"}])
    assert plan.current is None


def test_plan_clear_and_empty_feedback() -> None:
    plan = Plan()
    plan.set_items([{"content": "a", "status": "pending"}])
    plan.set_items([])
    assert plan.total == 0
    assert plan.feedback() == "Todo list cleared."


@pytest.mark.parametrize(
    ("raw", "fragment"),
    [
        ("not a list", "must be a list"),
        ({"content": "x"}, "must be a list"),
        (["plain string"], "must be an object"),
        ([{"status": "pending"}], "non-empty `content`"),
        ([{"content": "   ", "status": "pending"}], "non-empty `content`"),
        ([{"content": 123, "status": "pending"}], "non-empty `content`"),
        ([{"content": "x", "status": "done"}], "invalid status"),
        ([{"content": "x" * 241, "status": "pending"}], "too long"),
        ([{"content": f"task {i}", "status": "pending"} for i in range(MAX_TODOS + 1)], "Too many todos"),
    ],
)
def test_plan_rejects_invalid_updates_atomically(raw: object, fragment: str) -> None:
    plan = Plan()
    plan.set_items([{"content": "keep me", "status": "in_progress"}])
    with pytest.raises(PlanError, match=fragment):
        plan.set_items(raw)
    assert plan.total == 1
    assert plan.items[0].content == "keep me"
    assert plan.items[0].status == "in_progress"
