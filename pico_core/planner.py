"""Planner state: a small, validated todo list shared by the agent and tools."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .errors import PlanError

TODO_STATUSES = ("pending", "in_progress", "completed")
MAX_TODOS = 30
MAX_TODO_LENGTH = 240

_PROMPT_MARKERS = {
    "completed": "[x]",
    "in_progress": "[~]",
    "pending": "[ ]",
}


@dataclass
class TodoItem:
    content: str
    status: str = "pending"


@dataclass
class Plan:
    """The current task breakdown.

    ``set_items`` validates the whole list before replacing state, so a failed
    update never leaves the plan half-written.
    """

    items: list[TodoItem] = field(default_factory=list)

    def set_items(self, raw_items: Any) -> None:
        if not isinstance(raw_items, list):
            raise PlanError("`todos` must be a list of objects with `content` and `status`.")
        if len(raw_items) > MAX_TODOS:
            raise PlanError(f"Too many todos ({len(raw_items)}); keep the list to {MAX_TODOS} items or fewer.")

        normalized: list[TodoItem] = []
        seen_in_progress = False
        for index, raw in enumerate(raw_items, start=1):
            if not isinstance(raw, dict):
                raise PlanError(f"Todo {index} must be an object with `content` and `status`.")
            content = raw.get("content")
            if not isinstance(content, str) or not content.strip():
                raise PlanError(f"Todo {index} needs non-empty `content`.")
            content = " ".join(content.split())
            if len(content) > MAX_TODO_LENGTH:
                raise PlanError(f"Todo {index} is too long (max {MAX_TODO_LENGTH} characters).")

            status = raw.get("status", "pending")
            if status not in TODO_STATUSES:
                raise PlanError(
                    f"Todo {index} has invalid status {status!r}; use pending, in_progress, or completed."
                )
            if status == "in_progress":
                if seen_in_progress:
                    status = "pending"
                else:
                    seen_in_progress = True
            normalized.append(TodoItem(content=content, status=status))

        self.items = normalized

    def clear(self) -> None:
        self.items.clear()

    @property
    def total(self) -> int:
        return len(self.items)

    @property
    def completed(self) -> int:
        return sum(1 for item in self.items if item.status == "completed")

    @property
    def remaining(self) -> int:
        return self.total - self.completed

    @property
    def progress(self) -> str:
        return f"{self.completed}/{self.total}"

    @property
    def current(self) -> TodoItem | None:
        for item in self.items:
            if item.status == "in_progress":
                return item
        for item in self.items:
            if item.status == "pending":
                return item
        return None

    def render_lines(self) -> list[str]:
        """Compact text form, used inside the system prompt."""
        return [
            f"{_PROMPT_MARKERS[item.status]} {index}. {item.content}"
            for index, item in enumerate(self.items, start=1)
        ]

    def feedback(self) -> str:
        """Human/model-readable status returned by the update_plan tool."""
        if not self.items:
            return "Todo list cleared."
        lines = [f"Todo list updated ({self.completed}/{self.total} completed):"]
        lines.extend(self.render_lines())
        return "\n".join(lines)
