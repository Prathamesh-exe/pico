"""Tool registry, shared types, and argument/path validation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from ..config import Config
from ..errors import ToolError
from ..permissions import PermissionManager
from ..planner import Plan


@dataclass
class ToolResult:
    """What a tool hands back to the model."""

    content: str
    ok: bool = True
    summary: str = ""


@dataclass
class ToolContext:
    """Workspace and session services available to every tool handler."""

    workspace: Path
    config: Config
    permissions: PermissionManager
    plan: Plan
    ui: Any
    emit_update: Callable[[dict[str, Any]], None] | None = None


ToolHandler = Callable[[dict[str, Any], ToolContext], ToolResult]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    mutating: bool = False
    plan_allowed: bool = True

    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Ordered collection of tools, filtered by mode when exposing schemas."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def available(self, name: str, *, plan_mode: bool = False) -> bool:
        tool = self._tools.get(name)
        return tool is not None and (not plan_mode or tool.plan_allowed)

    def names(self, *, plan_mode: bool = False) -> list[str]:
        return [name for name, tool in self._tools.items() if not plan_mode or tool.plan_allowed]

    def specs(self, *, plan_mode: bool = False) -> list[dict[str, Any]]:
        return [tool.spec() for tool in self._tools.values() if not plan_mode or tool.plan_allowed]


def check_keys(args: Any, allowed: Iterable[str]) -> dict[str, Any]:
    if not isinstance(args, dict):
        raise ToolError("Arguments must be a JSON object.")
    allowed_set = set(allowed)
    unknown = sorted(set(args) - allowed_set)
    if unknown:
        raise ToolError(
            f"Unknown argument(s): {', '.join(unknown)}. Allowed: {', '.join(sorted(allowed_set))}."
        )
    return args


def require_str(args: dict[str, Any], key: str, *, allow_empty: bool = False) -> str:
    value = args.get(key)
    if not isinstance(value, str):
        raise ToolError(f"`{key}` is required and must be a string.")
    if not allow_empty and not value.strip():
        raise ToolError(f"`{key}` cannot be empty.")
    return value


def optional_str(
    args: dict[str, Any], key: str, default: str | None = None, *, allow_empty: bool = False
) -> str | None:
    if key not in args or args[key] is None:
        return default
    value = args[key]
    if not isinstance(value, str):
        raise ToolError(f"`{key}` must be a string.")
    if not allow_empty and not value.strip():
        raise ToolError(f"`{key}` cannot be empty.")
    return value


def optional_int(
    args: dict[str, Any],
    key: str,
    default: int | None = None,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int | None:
    if key not in args or args[key] is None:
        return default
    value = args[key]
    if not isinstance(value, int) or isinstance(value, bool):
        raise ToolError(f"`{key}` must be an integer.")
    if minimum is not None and value < minimum:
        raise ToolError(f"`{key}` must be >= {minimum}.")
    if maximum is not None and value > maximum:
        raise ToolError(f"`{key}` must be <= {maximum}.")
    return value


def optional_number(
    args: dict[str, Any],
    key: str,
    default: float | None = None,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    if key not in args or args[key] is None:
        return default
    value = args[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ToolError(f"`{key}` must be a number.")
    if minimum is not None and value < minimum:
        raise ToolError(f"`{key}` must be >= {minimum}.")
    if maximum is not None and value > maximum:
        raise ToolError(f"`{key}` must be <= {maximum}.")
    return float(value)


def optional_bool(args: dict[str, Any], key: str, default: bool = False) -> bool:
    if key not in args or args[key] is None:
        return default
    value = args[key]
    if not isinstance(value, bool):
        raise ToolError(f"`{key}` must be a boolean.")
    return value


def resolve_workspace_path(
    ctx: ToolContext,
    raw_path: str,
    *,
    must_exist: bool = False,
    allow_root: bool = True,
) -> Path:
    """Resolve a path and guarantee it stays inside the workspace."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ToolError("`path` must be a non-empty string.")
    workspace = ctx.workspace.resolve()
    candidate = Path(raw_path.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = workspace / candidate
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise ToolError(f"Could not resolve path {raw_path!r}: {exc}") from exc
    try:
        resolved.relative_to(workspace)
    except ValueError as exc:
        raise ToolError(f"Path {raw_path!r} is outside the workspace ({workspace}).") from exc
    if not allow_root and resolved == workspace:
        raise ToolError("`path` must point to a file inside the workspace, not the workspace root.")
    if must_exist and not resolved.exists():
        raise ToolError(f"Path does not exist: {raw_path}")
    return resolved


def relative_display(ctx: ToolContext, path: Path) -> str:
    try:
        rel = path.resolve().relative_to(ctx.workspace.resolve())
    except ValueError:
        return str(path)
    return rel.as_posix() or "."


def human_size(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"
