"""Tool registry, shared types, and argument/path validation helpers."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from ..config import Config
from ..errors import ToolError
from ..permissions import PermissionManager
from ..planner import Plan

TOOL_EXPOSURE_LEVELS = ("direct", "deferred", "internal", "hidden")
TOOL_EXECUTION_MODES = ("auto", "parallel", "sequential")
_EXPOSURE_ALIASES = {"discovered": "deferred"}


@dataclass(frozen=True)
class ToolDeclaration:
    """Model-facing tool declaration; never contains executable code."""

    name: str
    description: str
    parameters: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": copy.deepcopy(self.parameters),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolDeclaration":
        if not isinstance(data, dict):
            raise ValueError("Tool declaration must be an object.")
        name = data.get("name")
        description = data.get("description", "")
        parameters = data.get("parameters")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Tool declaration requires a non-empty name.")
        if not isinstance(description, str):
            raise ValueError("Tool declaration description must be a string.")
        if not isinstance(parameters, dict):
            raise ValueError("Tool declaration parameters must be an object.")
        return cls(
            name=name.strip(),
            description=description,
            parameters=copy.deepcopy(parameters),
        )

    def to_openai_spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": copy.deepcopy(self.parameters),
            },
        }


@dataclass(frozen=True)
class ToolStateChange:
    """Incremental change to the effective model-facing tool set."""

    tools_added: tuple[ToolDeclaration, ...] = ()
    tools_removed: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.tools_added and not self.tools_removed

    def to_entry_fields(self) -> dict[str, Any]:
        fields: dict[str, Any] = {}
        if self.tools_added:
            fields["toolsAdded"] = [tool.to_dict() for tool in self.tools_added]
        if self.tools_removed:
            fields["toolsRemoved"] = list(self.tools_removed)
        return fields

    @classmethod
    def from_entry_fields(cls, fields: dict[str, Any]) -> "ToolStateChange":
        added_raw = fields.get("toolsAdded") or []
        removed_raw = fields.get("toolsRemoved") or []
        added: list[ToolDeclaration] = []
        if isinstance(added_raw, list):
            for item in added_raw:
                if isinstance(item, dict):
                    try:
                        added.append(ToolDeclaration.from_dict(item))
                    except ValueError:
                        continue
        removed: list[str] = []
        if isinstance(removed_raw, list):
            for item in removed_raw:
                if isinstance(item, str) and item.strip():
                    removed.append(item.strip())
        return cls(tools_added=tuple(added), tools_removed=tuple(removed))


@dataclass
class ToolResult:
    """Normalized outcome of one tool call.

    ``content`` is the model-facing text. ``summary``, ``details``, ``is_error``,
    ``duration``, and ``progress`` are execution metadata for the TUI/logging;
    ``structured`` is optional programmatic output; ``usage`` carries token or
    nested-model usage information. Existing handlers may continue to return
    ``ToolResult(content, ok, summary)``; the centralized pipeline fills and
    normalizes the remaining fields.
    """

    content: str
    ok: bool = True
    summary: str = ""
    is_error: bool = False
    details: dict[str, Any] = field(default_factory=dict)
    structured: Any = None
    usage: dict[str, Any] = field(default_factory=dict)
    duration: float = 0.0
    progress: list[dict[str, Any]] = field(default_factory=list)
    parent_call_id: str | None = None
    depth: int = 0

    @property
    def error(self) -> bool:
        """Explicit execution-error status (mirrors ``is_error``)."""
        return self.is_error

    @property
    def structured_output(self) -> Any:
        """Alias for optional structured output."""
        return self.structured

    @property
    def cancelled(self) -> bool:
        return isinstance(self.details, Mapping) and bool(self.details.get("cancelled"))


@dataclass
class ToolContext:
    """Workspace and session services available to every tool handler."""

    workspace: Path
    config: Config
    permissions: PermissionManager
    plan: Plan
    ui: Any
    emit_update: Callable[[dict[str, Any]], None] | None = None
    # Read-only roots outside the workspace, such as user-level skill directories.
    extra_read_roots: tuple[Path, ...] = ()
    # Set per call by the centralized pipeline so tools can invoke nested tools
    # through the same validation/hooks/events path without touching the loop.
    call_tool: Callable[..., ToolResult] | None = None
    parent_call_id: str | None = None
    depth: int = 0
    # Session-scoped progressive tool discovery manager (optional).
    tool_discovery: Any | None = None

    def report_progress(self, update: Mapping[str, Any] | Any) -> None:
        """Publish a progress update through the active pipeline, if any."""
        if self.emit_update is None:
            return
        self.emit_update(dict(update) if isinstance(update, Mapping) else {"value": update})


ToolHandler = Callable[[dict[str, Any], ToolContext], ToolResult]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    mutating: bool = False
    plan_allowed: bool = True
    exposure: str = "direct"
    execution_mode: str = "auto"
    category: str = ""

    def __post_init__(self) -> None:
        exposure = _EXPOSURE_ALIASES.get(self.exposure, self.exposure)
        if exposure not in TOOL_EXPOSURE_LEVELS:
            raise ValueError(
                f"Unknown tool exposure {self.exposure!r}; expected one of {TOOL_EXPOSURE_LEVELS}."
            )
        object.__setattr__(self, "exposure", exposure)
        if self.execution_mode not in TOOL_EXECUTION_MODES:
            raise ValueError(
                f"Unknown tool execution_mode {self.execution_mode!r}; expected one of {TOOL_EXECUTION_MODES}."
            )

    @property
    def effective_execution_mode(self) -> str:
        """Resolve auto mode: mutating tools are sequential, others parallel."""
        if self.execution_mode == "auto":
            return "sequential" if self.mutating else "parallel"
        return self.execution_mode

    def declaration(self) -> ToolDeclaration:
        return ToolDeclaration(
            name=self.name,
            description=self.description,
            parameters=copy.deepcopy(self.parameters),
        )

    def spec(self) -> dict[str, Any]:
        return self.declaration().to_openai_spec()


class ToolRegistry:
    """Ordered executable tools plus their model-facing declarations.

    Exposure levels:
    - ``direct``: always exposed to the model (subject to Plan mode rules).
    - ``deferred``: declared/executable for the model only after activation.
    - ``internal``: callable through internal/nested orchestration only; never
      declared directly to the model.
    - ``hidden``: registered but unavailable for model or internal invocation.
    """

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        self._active_deferred: set[str] = set()
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> Tool | None:
        self._active_deferred.discard(name)
        return self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def all_names(self) -> list[str]:
        return list(self._tools)

    def activate_deferred(self, name: str) -> bool:
        tool = self._tools.get(name)
        if tool is None or tool.exposure != "deferred":
            return False
        self._active_deferred.add(name)
        return True

    def deactivate_deferred(self, name: str) -> None:
        self._active_deferred.discard(name)

    def set_exposure(self, name: str, exposure: str) -> Tool:
        """Change a registered tool's exposure without rebuilding the registry."""
        exposure = _EXPOSURE_ALIASES.get(exposure, exposure)
        if exposure not in TOOL_EXPOSURE_LEVELS:
            raise ValueError(
                f"Unknown tool exposure {exposure!r}; expected one of {TOOL_EXPOSURE_LEVELS}."
            )
        tool = self._tools.get(name)
        if tool is None:
            raise KeyError(f"Unknown tool: {name!r}")
        tool.exposure = exposure
        if exposure != "deferred":
            self._active_deferred.discard(name)
        return tool

    def _deferred_is_active(
        self, name: str, active_tools: Iterable[str] | None = None
    ) -> bool:
        if name in self._active_deferred:
            return True
        return active_tools is not None and name in active_tools

    def is_exposed(
        self,
        name: str,
        *,
        plan_mode: bool = False,
        active_tools: Iterable[str] | None = None,
    ) -> bool:
        """Whether the tool is declared to / directly callable by the model."""
        tool = self._tools.get(name)
        if tool is None or (plan_mode and not tool.plan_allowed):
            return False
        if tool.exposure in {"internal", "hidden"}:
            return False
        if tool.exposure == "deferred" and not self._deferred_is_active(name, active_tools):
            return False
        return True

    def available(self, name: str, *, plan_mode: bool = False) -> bool:
        """Whether the tool is registered and allowed in the current mode.

        Kept for backwards compatibility: this reports registry/Plan-mode
        availability, not model exposure. Use ``invocable`` for execution.
        """
        tool = self._tools.get(name)
        return tool is not None and (not plan_mode or tool.plan_allowed)

    def invocable(
        self,
        name: str,
        *,
        plan_mode: bool = False,
        internal: bool = False,
        active_tools: Iterable[str] | None = None,
    ) -> bool:
        """Whether the centralized pipeline may execute this tool.

        Model calls require direct model exposure (direct, or activated deferred).
        Internal/nested calls may use direct, activated deferred, and internal
        tools; hidden tools are never invocable. Plan-mode safety applies to
        both paths. ``active_tools`` optionally supplies session-owned activation
        state separate from the registry (legacy registry activation still works).
        """
        tool = self._tools.get(name)
        if tool is None or (plan_mode and not tool.plan_allowed):
            return False
        if tool.exposure == "hidden":
            return False
        if internal:
            if tool.exposure == "internal":
                return True
            return self.is_exposed(name, plan_mode=plan_mode, active_tools=active_tools)
        return self.is_exposed(name, plan_mode=plan_mode, active_tools=active_tools)

    def names(
        self,
        *,
        plan_mode: bool = False,
        active_tools: Iterable[str] | None = None,
    ) -> list[str]:
        return [
            name
            for name in self._tools
            if self.is_exposed(name, plan_mode=plan_mode, active_tools=active_tools)
        ]

    def declarations(
        self,
        *,
        plan_mode: bool = False,
        active_tools: Iterable[str] | None = None,
    ) -> list[ToolDeclaration]:
        return [
            self._tools[name].declaration()
            for name in self._tools
            if self.is_exposed(name, plan_mode=plan_mode, active_tools=active_tools)
        ]

    def specs(
        self,
        *,
        plan_mode: bool = False,
        active_tools: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        return [
            declaration.to_openai_spec()
            for declaration in self.declarations(
                plan_mode=plan_mode, active_tools=active_tools
            )
        ]


def diff_tool_declarations(
    previous: Iterable[ToolDeclaration], current: Iterable[ToolDeclaration]
) -> ToolStateChange:
    """Compare effective model-facing tool sets and return added/removed changes."""
    previous_map = {tool.name: tool for tool in previous}
    current_map = {tool.name: tool for tool in current}
    added: list[ToolDeclaration] = []
    for name, declaration in current_map.items():
        old = previous_map.get(name)
        if old is None or old != declaration:
            added.append(declaration)
    removed = [name for name in previous_map if name not in current_map]
    return ToolStateChange(tools_added=tuple(added), tools_removed=tuple(removed))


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
    allow_extra_roots: bool = False,
) -> Path:
    """Resolve a path inside the workspace or an explicitly allowed read-only root."""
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
    inside_workspace = True
    try:
        resolved.relative_to(workspace)
    except ValueError:
        inside_workspace = False
    if inside_workspace:
        if not allow_root and resolved == workspace:
            raise ToolError("`path` must point to a file inside the workspace, not the workspace root.")
    elif allow_extra_roots:
        allowed = False
        for root in getattr(ctx, "extra_read_roots", ()):
            try:
                resolved.relative_to(Path(root).resolve())
            except (ValueError, OSError):
                continue
            allowed = True
            break
        if not allowed:
            raise ToolError(f"Path {raw_path!r} is outside the workspace ({workspace}).")
    else:
        raise ToolError(f"Path {raw_path!r} is outside the workspace ({workspace}).")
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
