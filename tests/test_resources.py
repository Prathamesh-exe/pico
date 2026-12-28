"""Offline tests for skill discovery, prompt templates, AGENTS.md context, and /reload."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import pico_core.config as config_module
from pico_core.agent import Agent
from pico_core.errors import ConfigError
from pico_core.permissions import AutoApprover, PermissionManager
from pico_core.sessions.manager import SessionManager
from pico_core.tools import build_default_registry
from pico_core.tui.repl import HELP_ROWS, _handle_command
from pico_core.workspace.codebase import (
    discover_agents_files,
    scan_workspace,
)
from pico_core.workspace.resources import ResourceLoader
from pico_core.workspace.skills import SKILL_FILENAME, SkillRegistry
from pico_core.workspace.templates import (
    PromptTemplateRegistry,
    expand_prompt_template,
    parse_template_arguments,
)
from tests.helpers import FakeProvider, FakeUI, make_config, make_response
from tests.test_skills import write_skill


@pytest.fixture
def isolated_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    config_dir = home / ".config" / "pico"
    monkeypatch.setattr(config_module, "USER_CONFIG_PATH", config_dir / "config.json")
    monkeypatch.setattr(config_module, "USER_ENV_PATH", config_dir / ".env")
    return home


def write_template(
    root: Path,
    filename: str,
    *,
    body: str = "",
    description: str | None = None,
    argument_hint: str | None = None,
    raw: str | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / filename
    if raw is not None:
        path.write_text(raw, encoding="utf-8")
        return path
    lines = ["---"]
    if description is not None:
        lines.append(f"description: {description}")
    if argument_hint is not None:
        lines.append(f"argument-hint: {argument_hint}")
    lines.append("---")
    path.write_text("\n".join(lines) + "\n\n" + body, encoding="utf-8")
    return path


def make_agent(
    workspace: Path,
    *,
    session_manager: SessionManager | None = None,
    responses: list[Any] | None = None,
) -> tuple[Agent, FakeProvider, FakeUI]:
    provider = FakeProvider(responses or [])
    ui = FakeUI()
    agent = Agent(
        config=make_config(),
        workspace=workspace,
        provider=provider,
        tools=build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=ui,
        session_manager=session_manager,
    )
    return agent, provider, ui


def prompt_section(agent: Agent, name: str) -> str:
    for section in agent.context.current_prompt_sections():
        if section.name == name:
            return section.content
    raise AssertionError(f"missing prompt section {name}")


# ------------------------------------------------------------------ skills


def test_global_project_nested_skill_discovery_precedence_and_skips(
    tmp_path: Path, isolated_home: Path
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    project_skills = workspace / ".pico" / "skills"
    global_skills = isolated_home / ".config" / "pico" / "skills"

    write_skill(project_skills, "code-review", name="code-review", description="Project review.")
    write_skill(
        project_skills / "nested" / "group",
        "deep-skill",
        name="deep-skill",
        description="Nested project skill.",
    )
    write_skill(project_skills, "shared", name="shared", description="Project version wins.")
    write_skill(global_skills, "shared", name="shared", description="Global version loses.")
    write_skill(global_skills, "global-skill", name="global-skill", description="Global skill.")
    write_skill(project_skills / ".hidden", "hidden-skill", name="hidden-skill", description="Skips.")
    write_skill(
        project_skills / "node_modules" / "pkg",
        "ignored-skill",
        name="ignored-skill",
        description="Skips.",
    )

    registry = SkillRegistry(workspace)
    assert registry.refresh() is True
    by_name = {skill.name: skill for skill in registry.all_skills()}
    assert set(by_name) == {"code-review", "deep-skill", "shared", "global-skill"}
    assert by_name["shared"].description == "Project version wins."
    assert by_name["shared"].source == "project"
    assert by_name["deep-skill"].source == "project"
    assert by_name["deep-skill"].display_path == ".pico/skills/nested/group/deep-skill/SKILL.md"
    assert by_name["deep-skill"].directory == (
        workspace / ".pico" / "skills" / "nested" / "group" / "deep-skill"
    ).resolve()
    assert by_name["global-skill"].source == "user"
    assert by_name["global-skill"].display_path.startswith("~/.config/pico/skills/")
    assert "hidden-skill" not in by_name and "ignored-skill" not in by_name
    messages = [diagnostic.message for diagnostic in registry.diagnostics]
    assert any("Duplicate skill name 'shared'" in message for message in messages)
    assert not any("hidden-skill" in message or "ignored-skill" in message for message in messages)
    # Nested skills remain read-only accessible through the existing tool roots.
    assert by_name["deep-skill"].directory in registry.read_roots()


def test_nested_invalid_skill_metadata_and_malformed_templates_report_diagnostics(
    tmp_path: Path, isolated_home: Path
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    skills = workspace / ".pico" / "skills"
    write_skill(skills, "good", name="good", description="Good.")
    bad = skills / "nested" / "broken"
    bad.mkdir(parents=True)
    (bad / SKILL_FILENAME).write_text("---\nname: broken\n---\nBody\n", encoding="utf-8")
    unclosed = skills / "nested" / "unclosed"
    unclosed.mkdir(parents=True)
    (unclosed / SKILL_FILENAME).write_text("---\nname: x\ndescription: y\n", encoding="utf-8")

    registry = SkillRegistry(workspace)
    registry.refresh()
    assert [skill.name for skill in registry.all_skills()] == ["good"]
    messages = [d.message for d in registry.diagnostics]
    assert any("'description' is required" in msg for msg in messages)
    assert any("Missing closing '---'" in msg for msg in messages)

    prompts = workspace / ".pico" / "prompts"
    write_template(prompts, "ok.md", body="Do ${1:-work}.\n", description="Good template")
    write_template(prompts, "unclosed.md", raw="---\ndescription: Broken\n")
    write_template(prompts, "empty.md", raw="")
    write_template(prompts, "bad.md", raw="---\ndescription: Bad\nnot a field\n---\nBody\n")
    (prompts / "binary.md").write_bytes(b"\xff\xfe\x00")
    (prompts / ".hidden.md").write_text("Hidden\n", encoding="utf-8")
    (prompts / "ignored.txt").write_text("not markdown\n", encoding="utf-8")

    templates = PromptTemplateRegistry(workspace)
    assert templates.refresh() is True
    assert [t.name for t in templates.all_templates()] == ["ok"]
    prompt_messages = [d.message for d in templates.diagnostics]
    assert any("Missing closing '---'" in msg for msg in prompt_messages)
    assert any("no content" in msg for msg in prompt_messages)
    assert any("Malformed frontmatter line" in msg for msg in prompt_messages)
    assert any("Could not read prompt template" in msg for msg in prompt_messages)
    assert not any("hidden" in msg or "ignored.txt" in msg for msg in prompt_messages)

    # Missing resource directories are simply empty, not fatal.
    empty = tmp_path / "empty"
    empty.mkdir()
    assert PromptTemplateRegistry(empty).refresh() is True
    assert SkillRegistry(empty).refresh() is True


# --------------------------------------------------------- progressive disclosure


def test_progressive_disclosure_and_explicit_skill_invocation_with_nested_paths(
    tmp_path: Path, isolated_home: Path
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    skill_dir = workspace / ".pico" / "skills" / "nested" / "code-review"
    skill_file = write_skill(
        skill_dir.parent,
        "code-review",
        name="code-review",
        description="Review code for correctness and security.",
        body="# Review\n\nSKILL_INSTRUCTIONS_MARKER\n",
    )
    refs = skill_dir / "references"
    refs.mkdir()
    (refs / "checklist.md").write_text("CHECKLIST_RESOURCE_MARKER\n", encoding="utf-8")
    registry = SkillRegistry(workspace)
    session = SessionManager.create(
        workspace, base_dir=tmp_path / "sessions", metadata={"model": "gpt-4o-mini"}
    )
    agent, provider, ui = make_agent(
        workspace, session_manager=session, responses=[make_response("Reviewed.")]
    )
    agent.skills = registry
    agent.context.skills = registry
    agent.refresh_skills(force=True)

    system = prompt_section(agent, "skills")
    assert "`code-review`: Review code for correctness and security." in system
    assert "Read `.pico/skills/nested/code-review/SKILL.md` when relevant." in system
    assert "SKILL_INSTRUCTIONS_MARKER" not in system
    assert "CHECKLIST_RESOURCE_MARKER" not in system
    assert "CHECKLIST_RESOURCE_MARKER" not in agent.context.system_prompt()

    action, prompt = _handle_command(
        agent, ui, "/skill:code-review Focus on security issues"
    )
    assert action == "send" and prompt is not None
    assert "SKILL_INSTRUCTIONS_MARKER" in prompt
    assert prompt.rstrip().endswith("User request:\nFocus on security issues")
    assert "Resolve relative paths against the skill directory" in prompt
    assert ".pico/skills/nested/code-review/references/checklist.md" in prompt
    assert "CHECKLIST_RESOURCE_MARKER" not in prompt  # supporting files load only when needed
    assert registry.read_resource("code-review", "references/checklist.md") == "CHECKLIST_RESOURCE_MARKER\n"

    result = agent.run_turn(prompt)
    assert result.content == "Reviewed."
    assert "SKILL_INSTRUCTIONS_MARKER" not in provider.calls[-1]["messages"][0]["content"]
    skill = registry.resolve("code-review")
    assert skill.path == skill_file.resolve()


# ------------------------------------------------------------- prompt templates


def test_prompt_template_discovery_metadata_precedence_and_substitution(
    tmp_path: Path, isolated_home: Path
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    project_prompts = workspace / ".pico" / "prompts"
    global_prompts = isolated_home / ".config" / "pico" / "prompts"
    write_template(
        project_prompts,
        "review.md",
        description="Review staged Git changes",
        argument_hint="[focus]",
        body=(
            "Review the staged changes.\n\n"
            "Focus on ${1:-correctness, security and maintainability}.\n"
            "Second: $2; all: $@; raw: $ARGUMENTS"
        ),
    )
    write_template(global_prompts, "explain.md", description="Explain code", body="Explain ${1:-this}.")
    write_template(global_prompts, "review.md", description="Global review", body="GLOBAL REVIEW BODY")

    registry = PromptTemplateRegistry(workspace)
    registry.refresh()
    by_name = {template.name: template for template in registry.all_templates()}
    assert set(by_name) == {"review", "explain"}
    review = by_name["review"]
    assert review.description == "Review staged Git changes"
    assert review.argument_hint == "[focus]"
    assert review.source == "project"
    assert review.display_path == ".pico/prompts/review.md"
    assert by_name["explain"].source == "global"
    assert "Global review" not in review.body

    assert review.expand("") == (
        "Review the staged changes.\n\n"
        "Focus on correctness, security and maintainability.\n"
        "Second: ; all: ; raw: "
    )
    assert review.expand("security tests") == (
        "Review the staged changes.\n\n"
        "Focus on security.\n"
        "Second: tests; all: security tests; raw: security tests"
    )
    assert by_name["explain"].expand("") == "Explain this."
    assert by_name["explain"].expand("that") == "Explain that."
    assert expand_prompt_template("$1|${2:-fallback}|$@|$ARGUMENTS", '"two words" three') == (
        "two words|three|two words three|two words three"
    )
    assert expand_prompt_template("${@:-fallback}|$1", "") == "fallback|"
    assert parse_template_arguments('doesn\'t "the \\"fast\\" path" tail') == [
        "doesn't",
        'the "fast" path',
        "tail",
    ]
    assert parse_template_arguments('"a b" c') == ["a b", "c"]
    messages = [d.message for d in registry.diagnostics]
    assert any("Duplicate prompt template name 'review'" in msg for msg in messages)
    assert any(".pico/prompts/review.md" in msg for msg in messages)


# ------------------------------------------------------------------ AGENTS.md


def test_agents_md_discovery_ordering_and_system_prompt_section(
    tmp_path: Path, isolated_home: Path
) -> None:
    tree = tmp_path / "tree"
    project = tree / "project"
    workspace = project / "sub"
    workspace.mkdir(parents=True)
    global_agents = isolated_home / ".config" / "pico" / "AGENTS.md"
    global_agents.parent.mkdir(parents=True, exist_ok=True)
    global_agents.write_text("GLOBAL_AGENTS_MARKER\n", encoding="utf-8")
    (tree / "AGENTS.md").write_text("TREE_AGENTS_MARKER\n", encoding="utf-8")
    (project / "AGENTS.md").write_text("PROJECT_AGENTS_MARKER\n", encoding="utf-8")
    (workspace / "AGENTS.md").write_text("WORKSPACE_AGENTS_MARKER\n", encoding="utf-8")

    codebase = scan_workspace(workspace)
    contents = [item.content for item in codebase.agents_files]
    assert any("GLOBAL_AGENTS_MARKER" in item for item in contents)
    assert any("TREE_AGENTS_MARKER" in item for item in contents)
    assert any("PROJECT_AGENTS_MARKER" in item for item in contents)
    assert any("WORKSPACE_AGENTS_MARKER" in item for item in contents)
    ordered = "\n".join(contents)
    assert (
        ordered.index("GLOBAL_AGENTS_MARKER")
        < ordered.index("TREE_AGENTS_MARKER")
        < ordered.index("PROJECT_AGENTS_MARKER")
        < ordered.index("WORKSPACE_AGENTS_MARKER")
    )
    assert codebase.agents_diagnostics == []

    agent, _provider, _ui = make_agent(workspace)
    section = prompt_section(agent, "project_context")
    assert "## Project instructions (AGENTS.md)" in section
    assert section.index("GLOBAL_AGENTS_MARKER") < section.index("TREE_AGENTS_MARKER")
    assert section.index("TREE_AGENTS_MARKER") < section.index("PROJECT_AGENTS_MARKER")
    assert section.index("PROJECT_AGENTS_MARKER") < section.index("WORKSPACE_AGENTS_MARKER")
    assert 'path="AGENTS.md"' in section


def test_agents_md_deduplicates_same_file_and_handles_malformed_paths(
    tmp_path: Path, isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    agents = workspace / "AGENTS.md"
    agents.write_text("ONCE_ONLY_AGENTS_MARKER\n", encoding="utf-8")
    # Make the configured global config directory coincide with the workspace:
    # the same resolved AGENTS.md is both the global candidate and the cwd file.
    monkeypatch.setattr(config_module, "USER_CONFIG_PATH", workspace / "config.json")
    files, diagnostics = discover_agents_files(workspace)
    hits = [item for item in files if "ONCE_ONLY_AGENTS_MARKER" in item.content]
    assert len(hits) == 1
    assert hits[0].source == "global"
    assert diagnostics == []

    # A directory named AGENTS.md is reported safely instead of crashing discovery.
    bad = tmp_path / "bad"
    (bad / "AGENTS.md").mkdir(parents=True)
    monkeypatch.setattr(config_module, "USER_CONFIG_PATH", tmp_path / "none" / "config.json")
    files, diagnostics = discover_agents_files(bad)
    assert files == []
    assert any("not a regular file" in item.message for item in diagnostics)


def test_agents_md_symlink_and_pico_md_coexist(tmp_path: Path, isolated_home: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "PICO.md").write_text("PICO_RULES_MARKER\n", encoding="utf-8")
    (workspace / "AGENTS.md").write_text("AGENTS_RULES_MARKER\n", encoding="utf-8")
    codebase = scan_workspace(workspace)
    assert codebase.pico_md == "PICO_RULES_MARKER\n"
    assert any("AGENTS_RULES_MARKER" in item.content for item in codebase.agents_files)
    agent, _provider, _ui = make_agent(workspace)
    section = prompt_section(agent, "project_context")
    assert "PICO_RULES_MARKER" in section and "AGENTS_RULES_MARKER" in section
    assert "PICO.md" in section and "AGENTS.md" in section


# ------------------------------------------------------------ slash / reload


def test_slash_prompt_templates_help_unknown_commands_and_one_shot_expansion(
    tmp_path: Path, isolated_home: Path
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    write_template(
        workspace / ".pico" / "prompts",
        "review.md",
        description="Review changes",
        argument_hint="[focus]",
        body="Review the changes. Focus: ${1:-general}.",
    )
    agent, _provider, ui = make_agent(workspace)
    assert "/review [focus]" in dict(_help_rows(agent))
    assert _handle_command(agent, ui, "/help") == ("handled", None)
    assert "/review [focus]" in dict(ui.kv_tables[-1][1])

    assert _handle_command(agent, ui, "/review security") == (
        "send",
        "Review the changes. Focus: security.",
    )
    assert "Expanded prompt template `review` from .pico/prompts/review.md." in ui.infos[-1]

    assert _handle_command(agent, ui, "/review") == (
        "send",
        "Review the changes. Focus: general.",
    )
    assert _handle_command(agent, ui, "/unknown-command hi") == ("handled", None)
    assert "Unknown command" in ui.warnings[-1]
    assert agent.expand_prompt_template_command("/review tests") == "Review the changes. Focus: tests."
    assert agent.expand_prompt_template_command("plain text") is None
    assert agent.expand_prompt_template_command("/unknown") is None
    assert "/reload" in dict(HELP_ROWS)


def test_reload_updates_skills_templates_agents_and_session_prompt_with_warnings(
    tmp_path: Path, isolated_home: Path
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    write_skill(
        workspace / ".pico" / "skills",
        "initial",
        name="initial",
        description="Initial skill.",
    )
    (workspace / "AGENTS.md").write_text("INITIAL_AGENTS_MARKER\n", encoding="utf-8")
    session = SessionManager.create(
        workspace, base_dir=tmp_path / "sessions", metadata={"model": "gpt-4o-mini"}
    )
    agent, provider, ui = make_agent(
        workspace,
        session_manager=session,
        responses=[make_response("After reload")],
    )
    first_prompt = provider.calls  # no calls yet
    assert "Initial skill." in agent.context.system_prompt()
    assert "INITIAL_AGENTS_MARKER" in agent.context.system_prompt()

    # Add resources after startup and modify AGENTS.md; nothing changes until /reload.
    nested = workspace / ".pico" / "skills" / "nested" / "added"
    write_skill(nested.parent, "added", name="added", description="Added skill.")
    write_template(
        workspace / ".pico" / "prompts",
        "deploy.md",
        description="Deploy helper",
        body="Deploy ${1:-staging} carefully.",
    )
    (workspace / "AGENTS.md").write_text("UPDATED_AGENTS_MARKER\n", encoding="utf-8")
    # Add a broken prompt template so /reload must report a warning.
    write_template(workspace / ".pico" / "prompts", "broken.md", raw="---\ndescription: Broken\n")

    assert _handle_command(agent, ui, "/reload") == ("handled", None)
    assert "Reloaded resources: 2 skill(s), 1 prompt template(s), 1 AGENTS.md file(s)." in ui.infos[-1]
    warning_text = "\n".join(ui.warnings)
    assert "Resource warning:" in warning_text
    assert "Missing closing '---'" in warning_text

    system = agent.context.system_prompt()
    assert "`added`: Added skill." in system
    assert "UPDATED_AGENTS_MARKER" in system
    assert "INITIAL_AGENTS_MARKER" not in system

    assert _handle_command(agent, ui, "/deploy prod") == (
        "send",
        "Deploy prod carefully.",
    )
    assert "/deploy" in dict(_help_rows(agent))

    result = agent.run_turn("Run after reload")
    assert result.content == "After reload"
    model_system = provider.calls[-1]["messages"][0]["content"]
    assert "`added`: Added skill." in model_system
    assert "UPDATED_AGENTS_MARKER" in model_system
    assert "INITIAL_AGENTS_MARKER" not in model_system
    # Session prompt repair records the refreshed skills/project_context sections.
    system_entries = [entry for entry in session.get_branch() if entry.type == "system"]
    assert len(system_entries) >= 2


def test_reload_removes_deleted_resources_and_falls_back_gracefully(
    tmp_path: Path, isolated_home: Path
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    template = write_template(
        workspace / ".pico" / "prompts", "gone.md", body="Temporary template $1."
    )
    agent, _provider, ui = make_agent(workspace)
    assert _handle_command(agent, ui, "/gone now") == ("send", "Temporary template now.")
    template.unlink()
    assert _handle_command(agent, ui, "/reload") == ("handled", None)
    assert "0 prompt template(s)" in ui.infos[-1]
    assert _handle_command(agent, ui, "/gone now") == ("handled", None)
    assert "Unknown command" in ui.warnings[-1]
    assert _handle_command(agent, ui, "/reload extra") == ("handled", None)
    assert "Usage: /reload" in ui.warnings[-1]


def test_cli_one_shot_expands_prompt_template_and_passes_unknown_slash_through(
    tmp_path: Path, isolated_home: Path
) -> None:
    from tests.test_e2e import base_env, base_url, final_sse, mock_server, run_pico

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    write_template(
        workspace / ".pico" / "prompts",
        "review.md",
        description="Review staged changes",
        body="Review ${1:-all} changes. Raw=$ARGUMENTS",
    )
    home = tmp_path / "e2e_home"
    with mock_server([final_sse("CLI template done.")]) as mock:
        result = run_pico(
            ["--base-url", base_url(mock), "/review security"],
            cwd=workspace,
            env=base_env(home),
        )
        assert result.returncode == 0, f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        assert "CLI template done." in result.stdout
        assert mock.requests[0]["body"]["messages"][-1]["content"] == (
            "Review security changes. Raw=security"
        )
    with mock_server([final_sse("Unknown slash passed through.")]) as mock:
        result = run_pico(
            ["--base-url", base_url(mock), "/not-a-template raw"],
            cwd=workspace,
            env=base_env(home),
        )
        assert result.returncode == 0, f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        assert mock.requests[0]["body"]["messages"][-1]["content"] == "/not-a-template raw"


def test_resource_loader_returns_snapshot_metadata_and_diagnostics(
    tmp_path: Path, isolated_home: Path
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    write_skill(workspace / ".pico" / "skills", "one", name="one", description="One.")
    write_skill(workspace / ".pico" / "skills", "bad", name="bad name", description="Bad.")
    write_template(workspace / ".pico" / "prompts", "go.md", body="Go $1.", argument_hint="[target]")
    (workspace / "AGENTS.md").write_text("LOADER_AGENTS\n", encoding="utf-8")

    loader = ResourceLoader(workspace)
    snapshot = loader.discover()
    assert [skill.name for skill in snapshot.skills] == ["one"]
    assert [template.name for template in snapshot.prompt_templates] == ["go"]
    assert snapshot.prompt_templates[0].to_dict()["argumentHint"] == "[target]"
    assert [item.content for item in snapshot.agents_files] == ["LOADER_AGENTS\n"]
    assert any(item.kind == "skill" and "Invalid skill name" in item.message for item in snapshot.diagnostics)
    assert snapshot.warnings == snapshot.diagnostics
    assert loader.skills == snapshot.skills
    assert loader.prompt_templates == snapshot.prompt_templates
    assert loader.agents_files == snapshot.agents_files

    # Reload picks up additions and removals without touching the agent loop.
    write_skill(workspace / ".pico" / "skills", "two", name="two", description="Two.")
    write_template(workspace / ".pico" / "prompts", "stop.md", body="Stop.")
    (workspace / "AGENTS.md").write_text("LOADER_AGENTS_V2\n", encoding="utf-8")
    reloaded = loader.reload()
    assert {skill.name for skill in reloaded.skills} == {"one", "two"}
    assert {template.name for template in reloaded.prompt_templates} == {"go", "stop"}
    assert [item.content for item in reloaded.agents_files] == ["LOADER_AGENTS_V2\n"]


def _help_rows(agent: Agent) -> list[tuple[str, str]]:
    from pico_core.tui.repl import _help_rows as real_help_rows

    return real_help_rows(agent)
