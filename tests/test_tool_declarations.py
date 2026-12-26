from __future__ import annotations

from pathlib import Path

import pytest

from pico_core.sessions.manager import SessionManager
from pico_core.tools import (
    Tool,
    ToolDeclaration,
    ToolRegistry,
    ToolResult,
    ToolStateChange,
    diff_tool_declarations,
)


def _tool(name: str, *, exposure: str = "direct", plan_allowed: bool = True) -> Tool:
    def handler(args, _ctx):
        return ToolResult(content=f"{name}:{args.get('value', '')}")

    return Tool(
        name=name,
        description=f"{name} description",
        parameters={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "additionalProperties": False,
        },
        handler=handler,
        plan_allowed=plan_allowed,
        exposure=exposure,
    )


def test_tool_registry_separates_executable_tool_from_model_declarations() -> None:
    registry = ToolRegistry([_tool("alpha")])
    executable = registry.get("alpha")
    assert executable is not None
    assert callable(executable.handler)

    declarations = registry.declarations()
    assert declarations == [
        ToolDeclaration(
            name="alpha",
            description="alpha description",
            parameters={
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "additionalProperties": False,
            },
        )
    ]
    declaration = declarations[0]
    assert not hasattr(declaration, "handler")
    assert "handler" not in declaration.to_dict()
    assert "handler" not in str(declaration.to_openai_spec())

    specs = registry.specs()
    assert specs == [declaration.to_openai_spec()]
    assert specs[0]["type"] == "function"
    assert specs[0]["function"]["name"] == "alpha"

    # Declarations are copies: mutating them cannot corrupt the executable tool.
    declaration.parameters["properties"]["extra"] = {"type": "integer"}
    assert "extra" not in registry.get("alpha").parameters["properties"]
    assert ToolDeclaration.from_dict(declaration.to_dict()) == declaration

    with pytest.raises(ValueError):
        ToolDeclaration.from_dict({"name": ""})
    with pytest.raises(ValueError):
        ToolDeclaration.from_dict({"name": "x", "parameters": []})
    with pytest.raises(ValueError):
        _tool("bad", exposure="unknown")


def test_tool_exposure_levels_direct_deferred_hidden_and_plan_mode() -> None:
    registry = ToolRegistry(
        [
            _tool("direct_tool"),
            _tool("deferred_tool", exposure="deferred"),
            _tool("hidden_tool", exposure="hidden"),
            _tool("plan_blocked", plan_allowed=False),
        ]
    )
    assert [decl.name for decl in registry.declarations()] == ["direct_tool", "plan_blocked"]
    assert registry.names() == ["direct_tool", "plan_blocked"]
    assert [decl.name for decl in registry.declarations(plan_mode=True)] == ["direct_tool"]
    assert registry.names(plan_mode=True) == ["direct_tool"]
    assert registry.is_exposed("hidden_tool") is False
    assert registry.is_exposed("deferred_tool") is False
    assert registry.available("hidden_tool") is True  # internally available
    assert registry.get("hidden_tool") is not None

    assert registry.activate_deferred("hidden_tool") is False
    assert registry.activate_deferred("missing") is False
    assert registry.activate_deferred("deferred_tool") is True
    assert [decl.name for decl in registry.declarations()] == [
        "direct_tool",
        "deferred_tool",
        "plan_blocked",
    ]
    assert "deferred_tool" in registry.names()
    assert "hidden_tool" not in registry.names()
    registry.deactivate_deferred("deferred_tool")
    assert [decl.name for decl in registry.declarations()] == ["direct_tool", "plan_blocked"]
    assert registry.unregister("hidden_tool").name == "hidden_tool"
    assert registry.get("hidden_tool") is None


def test_tool_state_change_and_declaration_diff() -> None:
    read_v1 = ToolDeclaration("read", "Read v1", {"type": "object", "properties": {}})
    read_v2 = ToolDeclaration("read", "Read v2", {"type": "object", "properties": {}})
    bash = ToolDeclaration("bash", "Shell", {"type": "object", "properties": {}})
    web = ToolDeclaration("web", "Search", {"type": "object", "properties": {}})

    change = diff_tool_declarations([read_v1, bash], [read_v2, web])
    assert change.tools_removed == ("bash",)
    assert change.tools_added == (read_v2, web)
    assert change.empty is False

    no_change = diff_tool_declarations([read_v1], [read_v1])
    assert no_change.empty is True
    assert no_change.to_entry_fields() == {}

    fields = change.to_entry_fields()
    assert set(fields) == {"toolsAdded", "toolsRemoved"}
    assert [item["name"] for item in fields["toolsAdded"]] == ["read", "web"]
    assert fields["toolsRemoved"] == ["bash"]
    restored = ToolStateChange.from_entry_fields(fields)
    assert restored == change


def test_tool_state_persists_and_replays_per_branch(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    base_dir = tmp_path / "sessions"
    manager = SessionManager.create(workspace, base_dir=base_dir)
    read = ToolDeclaration("read", "Read", {"type": "object", "properties": {}})
    bash = ToolDeclaration("bash", "Shell", {"type": "object", "properties": {}})
    web = ToolDeclaration("web", "Search", {"type": "object", "properties": {}})
    manager.ensure_initial_system([("preamble", "Pico")], [read, bash])  # type: ignore[arg-type]
    manager.append_message({"role": "user", "content": "first"})
    assistant = manager.append_message({"role": "assistant", "content": "reply"})

    update = manager.sync_tool_declarations([read, web])
    assert update is not None
    assert [item["name"] for item in update.get("toolsAdded")] == ["web"]
    assert update.get("toolsRemoved") == ["bash"]
    assert [tool.name for tool in manager.effective_tools()] == ["read", "web"]
    assert manager.sync_tool_declarations([read, web]) is None
    assert manager.effective_prompt_dict() == {"preamble": "Pico"}

    # Branch before the tool update keeps the original tool set.
    manager.set_leaf(assistant.id)
    assert [tool.name for tool in manager.effective_tools()] == ["read", "bash"]
    manager.append_message({"role": "user", "content": "old tools"})

    reloaded = SessionManager.load(manager.session_id, workspace=workspace, base_dir=base_dir)
    assert reloaded.leaf_id == manager.leaf_id
    assert [tool.name for tool in reloaded.effective_tools()] == ["read", "bash"]
    reloaded.set_leaf(update.id)
    assert [tool.name for tool in reloaded.effective_tools()] == ["read", "web"]


def test_tool_exposure_activation_changes_declarations(monkeypatch) -> None:
    registry = ToolRegistry([_tool("deferred", exposure="deferred")])
    assert registry.declarations() == []
    registry.activate_deferred("deferred")
    assert [decl.name for decl in registry.declarations()] == ["deferred"]
    assert len(registry.specs()) == 1
