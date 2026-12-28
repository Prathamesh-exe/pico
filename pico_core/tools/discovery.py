"""Lightweight progressive tool discovery and session-scoped activation."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..errors import ToolError
from .base import Tool, ToolContext, ToolRegistry, ToolResult

MAX_DISCOVERY_RESULTS = 5
DEFAULT_DISCOVERY_RESULTS = 3
DISCOVER_TOOLS_NAME = "discover_tools"

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "for",
        "from",
        "get",
        "i",
        "in",
        "into",
        "is",
        "it",
        "me",
        "my",
        "need",
        "needs",
        "of",
        "on",
        "or",
        "please",
        "some",
        "that",
        "the",
        "this",
        "to",
        "tool",
        "tools",
        "use",
        "using",
        "we",
        "with",
    }
)


@dataclass
class ToolActivationState:
    """Session-owned active discovered-tool names, separate from the registry."""

    active: set[str] = field(default_factory=set)

    def activate(self, name: str, registry: ToolRegistry) -> bool:
        """Activate a registered deferred tool; repeated activation is a no-op."""
        if not isinstance(name, str) or not name.strip():
            return False
        name = name.strip()
        if name in self.active:
            return False
        tool = registry.get(name)
        if tool is None or tool.exposure != "deferred":
            return False
        self.active.add(name)
        return True

    def deactivate(self, name: str) -> bool:
        if name in self.active:
            self.active.remove(name)
            return True
        return False

    def clear(self) -> None:
        self.active.clear()

    def is_active(self, name: str) -> bool:
        return name in self.active

    def replace(self, names: Sequence[str]) -> None:
        self.active.clear()
        self.active.update(str(name) for name in names if isinstance(name, str) and name)

    def snapshot(self) -> tuple[str, ...]:
        return tuple(sorted(self.active))


@dataclass(frozen=True)
class DiscoveredTool:
    """One selected tool definition returned to the main agent."""

    name: str
    description: str
    input_schema: dict[str, Any]
    reason: str = ""
    already_active: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "description": self.description,
            "inputSchema": copy.deepcopy(self.input_schema),
            "reason": self.reason,
        }
        if self.already_active:
            payload["alreadyActive"] = True
        return payload


@dataclass(frozen=True)
class ToolDiscoveryResult:
    """Compact discovery outcome for the main agent."""

    found: bool
    tools: tuple[DiscoveredTool, ...] = ()
    message: str = ""
    error: str | None = None

    @property
    def selected_names(self) -> tuple[str, ...]:
        return tuple(tool.name for tool in self.tools)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "found": bool(self.found),
            "tools": [tool.to_dict() for tool in self.tools],
        }
        if self.message:
            payload["message"] = self.message
        if self.error:
            payload["error"] = self.error
        return payload


def _schema_errors(schema: Any, path: str = "parameters", depth: int = 0) -> list[str]:
    if depth > 8:
        return [f"{path} exceeds maximum schema nesting depth."]
    if not isinstance(schema, Mapping):
        return [f"{path} must be a JSON schema object."]
    errors: list[str] = []
    if path == "parameters":
        declared = schema.get("type")
        if declared is not None and declared != "object":
            errors.append("parameters.type must be 'object'.")
        if "properties" not in schema and declared is None:
            errors.append("parameters must declare an object schema.")
    properties = schema.get("properties")
    if properties is not None:
        if not isinstance(properties, Mapping):
            errors.append(f"{path}.properties must be an object.")
        else:
            for key, child in properties.items():
                if not isinstance(key, str) or not key.strip():
                    errors.append(f"{path}.properties contains an invalid property name.")
                    continue
                errors.extend(_schema_errors(child, f"{path}.properties.{key}", depth + 1))
    required = schema.get("required")
    if required is not None:
        if not isinstance(required, (list, tuple)) or any(
            not isinstance(item, str) or not item.strip() for item in required
        ):
            errors.append(f"{path}.required must be a list of non-empty strings.")
        elif isinstance(properties, Mapping):
            missing = [item for item in required if item not in properties]
            if missing:
                errors.append(
                    f"{path}.required references undefined properties: {', '.join(missing)}."
                )
    items = schema.get("items")
    if items is not None:
        errors.extend(_schema_errors(items, f"{path}.items", depth + 1))
    enum = schema.get("enum")
    if enum is not None and not isinstance(enum, (list, tuple)):
        errors.append(f"{path}.enum must be a list.")
    return errors


def validate_discovered_tool_definition(tool: Any) -> list[str]:
    """Return definition/schema problems for a registered discovered tool."""
    if not isinstance(tool, Tool):
        return ["Registered entry is not a Tool definition."]
    errors: list[str] = []
    if not isinstance(tool.name, str) or not tool.name.strip():
        errors.append("Tool name must be a non-empty string.")
    if not isinstance(tool.description, str) or not tool.description.strip():
        errors.append("Tool description must be a non-empty string.")
    if not callable(getattr(tool, "handler", None)):
        errors.append("Tool handler must be callable.")
    errors.extend(_schema_errors(tool.parameters))
    return errors


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", str(text or "").lower())
    return {word for word in words if len(word) > 1 and word not in _STOPWORDS}


def _active_matches(
    capability: str, active_tools: Sequence[Tool], limit: int
) -> list[Tool]:
    """Find active/direct tools that already satisfy a focused capability request."""
    query_tokens = _tokens(capability)
    if not query_tokens:
        return []
    lowered = capability.lower()
    scored: list[tuple[int, int, Tool]] = []
    for index, tool in enumerate(active_tools):
        if tool.name == DISCOVER_TOOLS_NAME:
            continue
        name_tokens = _tokens(tool.name.replace("_", " "))
        description_tokens = _tokens(f"{tool.description} {tool.category}")
        name_overlap = query_tokens & name_tokens
        description_overlap = query_tokens & description_tokens
        covered = name_overlap | description_overlap
        coverage = len(covered) / max(1, len(query_tokens))
        if coverage < 0.5:
            continue
        score = 3 * len(name_overlap) + len(description_overlap)
        if tool.name.lower() in lowered or lowered in tool.name.lower():
            score += 2
        if score >= 3:
            scored.append((score, -index, tool))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if not scored:
        return []
    best_score = scored[0][0]
    best = [tool for score, _index, tool in scored if score == best_score]
    return best[:limit]


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return stripped


def _parse_selection_payload(text: str) -> tuple[list[tuple[str, str]], bool | None, str]:
    stripped = _strip_code_fence(str(text or ""))
    if not stripped:
        raise ValueError("empty subagent response")
    start_positions = [pos for pos in (stripped.find("{"), stripped.find("[")) if pos >= 0]
    if not start_positions:
        raise ValueError("response did not contain JSON")
    candidate = stripped[min(start_positions) :]
    try:
        data, _end = json.JSONDecoder().raw_decode(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc
    found_flag: bool | None = None
    message = ""
    if isinstance(data, Mapping):
        if isinstance(data.get("found"), bool):
            found_flag = data["found"]
        if isinstance(data.get("message"), str):
            message = data["message"].strip()
        raw_items: Any = None
        for key in ("selected", "tools", "matches", "results"):
            if key in data:
                raw_items = data.get(key)
                break
        if raw_items is None and isinstance(data.get("name"), str):
            raw_items = [data]
        if raw_items is None:
            raw_items = []
    elif isinstance(data, list):
        raw_items = data
    else:
        raise ValueError("response JSON must be an object or list")
    if not isinstance(raw_items, list):
        raise ValueError("selected tools must be a JSON list")
    selections: list[tuple[str, str]] = []
    seen: set[str] = set()
    for item in raw_items:
        if isinstance(item, str):
            name, reason = item.strip(), ""
        elif isinstance(item, Mapping):
            raw_name = item.get("name") or item.get("tool") or item.get("tool_name")
            name = raw_name.strip() if isinstance(raw_name, str) else ""
            raw_reason = item.get("reason") or item.get("explanation") or item.get("why") or ""
            reason = " ".join(str(raw_reason).split())
        else:
            continue
        if not name or name in seen:
            continue
        seen.add(name)
        selections.append((name, reason))
    return selections, found_flag, message


class ToolDiscoveryManager:
    """Run one lightweight discovery subagent and activate only selected tools."""

    def __init__(
        self,
        *,
        workspace: Path | str,
        config: Any,
        provider: Any | None,
        registry: ToolRegistry,
        activation: ToolActivationState | None = None,
        on_activation: Any | None = None,
        max_results: int = DEFAULT_DISCOVERY_RESULTS,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.config = config
        self.provider = provider
        self.registry = registry
        self.activation = activation or ToolActivationState()
        self.on_activation = on_activation
        self.max_results = max(1, min(int(max_results), MAX_DISCOVERY_RESULTS))

    def set_provider(self, provider: Any | None) -> None:
        self.provider = provider

    def catalog_metadata(self) -> list[dict[str, Any]]:
        """Compact metadata for registered deferred tools (no schemas)."""
        entries: list[dict[str, Any]] = []
        for name in self.registry.all_names():
            tool = self.registry.get(name)
            if tool is None or tool.exposure != "deferred":
                continue
            entries.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "category": tool.category or "general",
                    "active": self.activation.is_active(tool.name),
                }
            )
        return entries

    def _active_tools(self) -> list[Tool]:
        tools: list[Tool] = []
        for name in self.registry.all_names():
            tool = self.registry.get(name)
            if tool is None:
                continue
            if tool.exposure == "direct":
                tools.append(tool)
            elif tool.exposure == "deferred" and self.activation.is_active(name):
                tools.append(tool)
        return tools

    def _inactive_deferred_tools(self) -> list[Tool]:
        tools: list[Tool] = []
        for name in self.registry.all_names():
            tool = self.registry.get(name)
            if tool is None or tool.exposure != "deferred":
                continue
            if self.activation.is_active(name):
                continue
            tools.append(tool)
        return tools

    def _run_subagent(
        self, capability: str, catalog: Sequence[Tool], limit: int
    ) -> Any:
        from ..core.subagent import SubagentManager, SubagentTask

        if self.provider is None:
            raise RuntimeError("No model provider is available for discovery.")
        catalog_lines = []
        for tool in catalog:
            category = tool.category or "general"
            description = " ".join(str(tool.description or "").split())
            catalog_lines.append(f"- `{tool.name}` [{category}]: {description}")
        prompt = (
            "You are PICO's tool discovery subagent. You only select existing tools from the "
            "registered catalog below; you never execute tools and never perform the user's task.\n"
            f"Requested capability: {capability}\n"
            f"Return at most {limit} tool(s), preferring the smallest useful set. Only use exact "
            "catalog names; never invent tools or schemas.\n"
            "Respond with JSON only in this shape: "
            '{"found": true, "selected": [{"name": "<exact tool name>", "reason": "<brief relevance>"}]}. '
            'If nothing fits, return {"found": false, "selected": [], "message": "<brief reason>"}.\n\n'
            "Registered catalog (metadata only; input schemas are attached after selection):\n"
            + "\n".join(catalog_lines)
        )
        max_tokens = min(max(int(getattr(self.config, "max_tokens", 2048) or 2048), 256), 4096)
        manager = SubagentManager(
            workspace=self.workspace,
            config=self.config,
            provider=self.provider,
            max_concurrency=1,
            max_steps=1,
            max_output_tokens=max_tokens,
            tools=ToolRegistry(),
        )
        task = SubagentTask(
            id="tool_discovery",
            title="Discover tools",
            prompt=prompt,
            max_steps=1,
            metadata={"kind": "tool_discovery", "max_results": limit},
        )
        return manager.run(task)

    def discover(
        self, capability: str, *, max_results: int | None = None
    ) -> ToolDiscoveryResult:
        """Find, validate, and activate up to max_results relevant tools."""
        text = str(capability or "").strip()
        if not text:
            return ToolDiscoveryResult(
                found=False,
                message="A non-empty capability description is required for tool discovery.",
            )
        try:
            limit = int(max_results) if max_results is not None else self.max_results
        except (TypeError, ValueError):
            limit = self.max_results
        if isinstance(max_results, bool):
            limit = self.max_results
        limit = max(1, min(limit, MAX_DISCOVERY_RESULTS))

        active_matches = _active_matches(text, self._active_tools(), limit)
        if active_matches:
            selected = tuple(
                DiscoveredTool(
                    name=tool.name,
                    description=tool.description,
                    input_schema=copy.deepcopy(dict(tool.parameters)),
                    reason="Already available as an active tool; no discovery needed.",
                    already_active=True,
                )
                for tool in active_matches
            )
            return ToolDiscoveryResult(
                found=True,
                tools=selected,
                message="Requested capability is already available with active tools.",
            )

        catalog = self._inactive_deferred_tools()
        if not catalog:
            has_deferred = any(
                (tool := self.registry.get(name)) is not None and tool.exposure == "deferred"
                for name in self.registry.all_names()
            )
            message = (
                "No suitable inactive discovered tools remain; registered discovered tools are already active."
                if has_deferred
                else "No discovered tools are registered for activation."
            )
            return ToolDiscoveryResult(found=False, message=message)

        try:
            subagent_result = self._run_subagent(text, catalog, limit)
        except Exception as exc:
            error = f"{exc.__class__.__name__}: {exc}"
            return ToolDiscoveryResult(
                found=False,
                message=f"Tool discovery failed: {error}",
                error=error,
            )
        if getattr(subagent_result, "cancelled", False):
            return ToolDiscoveryResult(
                found=False,
                message="Tool discovery was cancelled.",
                error="cancelled",
            )
        if not getattr(subagent_result, "ok", False):
            error = str(getattr(subagent_result, "error", "") or "discovery subagent failed")
            return ToolDiscoveryResult(
                found=False,
                message=f"Tool discovery failed: {error}",
                error=error,
            )
        try:
            selections, _found_flag, subagent_message = _parse_selection_payload(
                str(getattr(subagent_result, "content", "") or "")
            )
        except Exception as exc:
            error = f"invalid discovery result: {exc}"
            return ToolDiscoveryResult(
                found=False,
                message=f"Tool discovery failed: {error}",
                error=error,
            )

        selected: list[DiscoveredTool] = []
        issues: list[str] = []
        newly_activated: list[str] = []
        for name, reason in selections:
            if len(selected) >= limit:
                break
            tool = self.registry.get(name)
            if tool is None:
                issues.append(f"unknown tool {name!r}")
                continue
            schema = copy.deepcopy(dict(tool.parameters)) if isinstance(tool.parameters, Mapping) else {}
            if tool.exposure == "direct":
                selected.append(
                    DiscoveredTool(
                        name=tool.name,
                        description=tool.description,
                        input_schema=schema,
                        reason=reason or "Already available as a direct tool.",
                        already_active=True,
                    )
                )
                continue
            if tool.exposure in {"internal", "hidden"}:
                issues.append(f"tool {name!r} is {tool.exposure} and cannot be discovered")
                continue
            if tool.exposure != "deferred":
                issues.append(f"tool {name!r} is not a discoverable tool")
                continue
            if self.activation.is_active(name):
                # Do not rediscover/duplicate active tools.
                selected.append(
                    DiscoveredTool(
                        name=tool.name,
                        description=tool.description,
                        input_schema=schema,
                        reason=reason or "Already active.",
                        already_active=True,
                    )
                )
                continue
            definition_errors = validate_discovered_tool_definition(tool)
            if definition_errors:
                issues.append(f"invalid tool definition for {name!r}: {definition_errors[0]}")
                continue
            if not self.activation.activate(name, self.registry):
                issues.append(f"could not activate tool {name!r}")
                continue
            newly_activated.append(name)
            selected.append(
                DiscoveredTool(
                    name=tool.name,
                    description=tool.description,
                    input_schema=schema,
                    reason=reason or "Selected as relevant to the requested capability.",
                )
            )

        if newly_activated and callable(self.on_activation):
            try:
                self.on_activation()
            except Exception:
                pass

        if not selected:
            message = subagent_message or "No suitable tool found for the requested capability."
            if issues:
                message = f"{message} Rejected: {'; '.join(issues[:3])}."
            return ToolDiscoveryResult(found=False, message=message)

        parts: list[str] = []
        if newly_activated:
            parts.append(f"Activated {len(newly_activated)} tool(s): {', '.join(newly_activated)}.")
        if any(tool.already_active for tool in selected):
            parts.append("Some selected tools were already active.")
        if issues:
            parts.append(f"Ignored: {'; '.join(issues[:3])}.")
        message = " ".join(parts) if parts else subagent_message
        return ToolDiscoveryResult(found=True, tools=tuple(selected), message=message)


def _discovery_tool_result(result: ToolDiscoveryResult) -> ToolResult:
    payload = result.to_dict()
    content = json.dumps(payload, ensure_ascii=False)
    names = [tool.name for tool in result.tools]
    if result.error:
        return ToolResult(
            content=content,
            ok=False,
            is_error=True,
            summary="tool discovery failed",
            details={"found": False, "tools": names, "error": result.error},
            structured=payload,
        )
    summary = (
        f"discovered {len(result.tools)} tool(s): {', '.join(names)}"
        if result.tools
        else "no matching tools"
    )
    return ToolResult(
        content=content,
        ok=True,
        summary=summary,
        details={"found": bool(result.found), "tools": names},
        structured=payload,
    )


def discover_tools(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    """Direct-tool entry point that delegates to the session discovery manager."""
    manager = getattr(ctx, "tool_discovery", None)
    if manager is None or not hasattr(manager, "discover"):
        result = ToolDiscoveryResult(
            found=False,
            message="Tool discovery is unavailable in this session.",
            error="discovery_unavailable",
        )
        return _discovery_tool_result(result)
    raw_capability = (
        args.get("capability")
        if isinstance(args.get("capability"), str)
        else args.get("query")
        if isinstance(args.get("query"), str)
        else args.get("task")
    )
    if not isinstance(raw_capability, str) or not raw_capability.strip():
        raise ToolError(
            "`capability` is required: describe the capability needed from an additional tool."
        )
    max_results = args.get("max_results")
    try:
        result = manager.discover(
            raw_capability.strip(),
            max_results=max_results if isinstance(max_results, int) and not isinstance(max_results, bool) else None,
        )
    except Exception as exc:
        result = ToolDiscoveryResult(
            found=False,
            message=f"Tool discovery failed: {exc.__class__.__name__}: {exc}",
            error=f"{exc.__class__.__name__}: {exc}",
        )
    return _discovery_tool_result(result)


DISCOVER_TOOLS_TOOL = Tool(
    name=DISCOVER_TOOLS_NAME,
    description=(
        "Discover and activate additional registered tools that are not currently available. "
        "Use only when the task needs a capability not covered by the active tools; describe the "
        "needed capability briefly. A lightweight discovery subagent selects the smallest relevant "
        "set from the tool catalog, activates only valid matches for this session, and returns their "
        "definitions. It does not execute tools. Already active tools are returned without "
        "rediscovery; if nothing fits, the result says so."
    ),
    parameters={
        "type": "object",
        "properties": {
            "capability": {
                "type": "string",
                "description": "Focused description of the missing capability or task.",
                "minLength": 1,
                "maxLength": 500,
            },
            "query": {
                "type": "string",
                "description": "Alias for capability (focused capability description).",
                "minLength": 1,
                "maxLength": 500,
            },
            "task": {
                "type": "string",
                "description": "Alias for capability (current task context).",
                "minLength": 1,
                "maxLength": 500,
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum tools to select (1-5, default 3).",
                "minimum": 1,
                "maximum": MAX_DISCOVERY_RESULTS,
            },
        },
        "required": [],
        "additionalProperties": False,
    },
    handler=discover_tools,
    mutating=False,
    plan_allowed=True,
    execution_mode="sequential",
    category="discovery",
)


__all__ = [
    "DEFAULT_DISCOVERY_RESULTS",
    "DISCOVER_TOOLS_NAME",
    "DISCOVER_TOOLS_TOOL",
    "DiscoveredTool",
    "MAX_DISCOVERY_RESULTS",
    "ToolActivationState",
    "ToolDiscoveryManager",
    "ToolDiscoveryResult",
    "discover_tools",
    "validate_discovered_tool_definition",
]
