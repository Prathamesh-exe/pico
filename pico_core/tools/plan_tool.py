"""The update_plan tool: lets the model maintain a visible todo list."""

from __future__ import annotations

from typing import Any

from ..errors import PlanError, ToolError
from .base import Tool, ToolContext, ToolResult, check_keys, optional_str


def update_plan(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    check_keys(args, {"todos", "explanation"})
    if "todos" not in args:
        raise ToolError("`todos` is required: pass the full list of todo objects.")
    optional_str(args, "explanation", None, allow_empty=True)
    try:
        ctx.plan.set_items(args["todos"])
    except PlanError as exc:
        raise ToolError(str(exc)) from exc

    if ctx.emit_update is not None:
        ctx.emit_update({"type": "todos_updated", "plan": ctx.plan})
    else:
        ctx.ui.on_todos_updated(ctx.plan)
    return ToolResult(content=ctx.plan.feedback(), ok=True, summary=f"todos {ctx.plan.progress}")


UPDATE_PLAN_TOOL = Tool(
    name="update_plan",
    description=(
        "Create or update the visible todo list for the current task. Use it for any multi-step task: break the "
        "work into 3-7 concrete, verifiable todos, keep exactly one todo in_progress at a time, and mark each todo "
        "completed as soon as it is done. Always send the full list (not just changed items), in order. In Plan "
        "mode, record the implementation plan here."
    ),
    parameters={
        "type": "object",
        "properties": {
            "explanation": {"type": "string", "description": "Optional short note about this update."},
            "todos": {
                "type": "array",
                "description": "The full todo list, in order.",
                "items": {
                    "type": "object",
                    "properties": {
                        "content": {"type": "string", "description": "Short, concrete, verifiable task."},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "completed"],
                            "description": "Current state of this todo.",
                        },
                    },
                    "required": ["content", "status"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["todos"],
        "additionalProperties": False,
    },
    handler=update_plan,
    mutating=False,
    plan_allowed=True,
    execution_mode="sequential",
)
