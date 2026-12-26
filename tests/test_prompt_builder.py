from __future__ import annotations

from pathlib import Path

import pytest

from pico_core.workspace.codebase import scan_workspace
from pico_core.planner import Plan
from pico_core.sessions.prompt_builder import (
    PromptBuilder,
    PromptSection,
    diff_system_prompt_sections,
    render_system_prompt,
)
from pico_core.sessions.prompts import build_system_prompt_sections
from pico_core.tools import Tool, ToolDeclaration, ToolRegistry
from tests.helpers import make_config


def test_prompt_builder_adds_updates_removes_and_renders_in_order() -> None:
    builder = PromptBuilder()
    builder.add_section("preamble", "You are Pico.")
    builder.add_section("rules", "Be careful.")
    builder.add_section("addendum", "")
    assert builder.section_names() == ["preamble", "rules", "addendum"]
    assert len(builder) == 3

    with pytest.raises(ValueError):
        builder.add_section("preamble", "duplicate")

    updated = builder.update_section("rules", "Be careful and verify.")
    assert updated == PromptSection("rules", "Be careful and verify.")
    assert builder.get_section("rules") == PromptSection("rules", "Be careful and verify.")
    assert builder.get_section("missing") is None

    rendered = builder.render_system_prompt()
    assert "<!-- section:preamble -->" in rendered
    assert "<!-- section:rules -->" in rendered
    assert "Be careful and verify." in rendered
    assert "section:addendum" not in rendered  # empty sections are skipped
    assert rendered.index("section:preamble") < rendered.index("section:rules")

    removed = builder.remove_section("rules")
    assert removed.name == "rules"
    assert builder.section_names() == ["preamble", "addendum"]
    with pytest.raises(KeyError):
        builder.remove_section("rules")
    with pytest.raises(KeyError):
        builder.update_section("rules", "missing")

    rebuilt = PromptBuilder({"preamble": "P", "cwd": "/tmp"})
    assert rebuilt.build_system_prompt_sections() == [
        PromptSection("preamble", "P"),
        PromptSection("cwd", "/tmp"),
    ]
    assert "<!-- section:cwd -->" in render_system_prompt(rebuilt)


def test_prompt_builder_rejects_invalid_sections() -> None:
    builder = PromptBuilder()
    with pytest.raises(ValueError):
        builder.add_section("", "x")
    with pytest.raises(TypeError):
        PromptBuilder(["not a section"])  # type: ignore[list-item]


def test_structured_build_system_prompt_sections_has_standard_sections(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "PICO.md").write_text("Always run tests.\n", encoding="utf-8")
    (workspace / "app.py").write_text("x = 1\n", encoding="utf-8")
    codebase = scan_workspace(workspace)
    config = make_config(model="demo-model")
    plan = Plan()
    plan.set_items([{"content": "Inspect app", "status": "in_progress"}])

    def handler(_args, _ctx):
        raise AssertionError("handler must not appear in prompt declarations")

    registry = ToolRegistry(
        [
            Tool(
                name="read_file",
                description="Read a file.",
                parameters={"type": "object", "properties": {}},
                handler=handler,
            ),
            Tool(
                name="secret_tool",
                description="Internal only.",
                parameters={"type": "object", "properties": {}},
                handler=handler,
                exposure="hidden",
            ),
        ]
    )
    declarations = registry.declarations()
    sections = build_system_prompt_sections(
        workspace=workspace,
        model=config.model,
        plan_mode=True,
        codebase=codebase,
        plan=plan,
        tools=declarations,
        skills=[{"name": "testing", "description": "Test workflow"}],
    )
    names = [section.name for section in sections]
    assert names == [
        "preamble",
        "tools",
        "rules",
        "project_context",
        "skills",
        "model",
        "cwd",
        "addendum",
    ]
    by_name = {section.name: section.content for section in sections}
    assert "You are Pico" in by_name["preamble"]
    assert "`read_file`: Read a file." in by_name["tools"]
    assert "secret_tool" not in by_name["tools"]
    assert "handler" not in by_name["tools"]
    assert "Operating rules" in by_name["rules"]
    assert "Planning with todos" in by_name["rules"]
    assert "Project instructions" in by_name["project_context"]
    assert "Always run tests." in by_name["project_context"]
    assert "## Project snapshot (startup)" in by_name["project_context"]
    assert "- app.py" in by_name["project_context"]
    assert "`testing`: Test workflow" in by_name["skills"]
    assert "- Model: demo-model" in by_name["model"]
    assert "- Mode: PLAN (read-only)" in by_name["model"]
    assert str(workspace) in by_name["cwd"]
    assert "Plan mode (ACTIVE)" in by_name["addendum"]
    assert "Current todo list" in by_name["addendum"]
    assert "[~] 1. Inspect app" in by_name["addendum"]

    rendered = render_system_prompt(sections)
    assert "<!-- section:preamble -->" in rendered
    assert "<!-- section:project_context -->" in rendered
    assert rendered.index("section:preamble") < rendered.index("section:tools") < rendered.index("section:rules")


def test_diff_system_prompt_sections_detects_explicit_changes() -> None:
    previous = [
        PromptSection("preamble", "You are Pico."),
        PromptSection("tools", "- read\n- bash"),
        PromptSection("rules", "Rules"),
        PromptSection("obsolete", "old"),
    ]
    current = [
        PromptSection("preamble", "You are Pico."),
        PromptSection("tools", "- read\n- bash\n- web_search"),
        PromptSection("rules", "Rules"),
        PromptSection("new_section", "fresh"),
    ]
    diff = diff_system_prompt_sections(previous, current)
    assert diff.has_changes is True
    assert diff.added == {"new_section": "fresh"}
    assert diff.removed == ["obsolete"]
    assert diff.modified == {"tools": ("- read\n- bash", "- read\n- bash\n- web_search")}
    assert set(diff.unchanged) == {"preamble", "rules"}
    assert diff.changed_sections() == {
        "new_section": "fresh",
        "tools": "- read\n- bash\n- web_search",
        "obsolete": None,
    }

    same = diff_system_prompt_sections(current, current)
    assert same.has_changes is False
    assert same.added == {}
    assert same.removed == []
    assert same.modified == {}
    assert same.changed_sections() == {}
    assert set(same.unchanged) == {"preamble", "tools", "rules", "new_section"}


def test_built_prompt_contains_tools_and_environment_without_hidden_tools(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    codebase = scan_workspace(workspace)
    registry = ToolRegistry(
        [
            Tool(
                name="visible",
                description="Visible declaration.",
                parameters={"type": "object", "properties": {}},
                handler=lambda _args, _ctx: None,
            ),
            Tool(
                name="hidden_tool",
                description="Hidden.",
                parameters={"type": "object", "properties": {}},
                handler=lambda _args, _ctx: None,
                exposure="hidden",
            ),
        ]
    )
    sections = build_system_prompt_sections(
        workspace=workspace,
        model="model-x",
        plan_mode=False,
        codebase=codebase,
        plan=Plan(),
        tools=registry.declarations(),
    )
    text = render_system_prompt(sections)
    assert "visible" in text
    assert "hidden_tool" not in text
    assert "Mode: ACT" in text
    assert "(no files discovered)" in text
