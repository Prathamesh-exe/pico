from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pico_core.agent import Agent
from pico_core.config import Config
from pico_core.providers.llm import LLMResponse
from pico_core.permissions import AutoApprover, PermissionManager
from pico_core.repository_intelligence import (
    IndexValidationError,
    ModuleDetector,
    RepositoryIndex,
    RepositoryIndexManager,
    RepositoryIntelligenceManager,
    RepositoryScanner,
)
from pico_core.sessions.manager import SessionManager
from pico_core.tools import build_default_registry
from tests.helpers import FakeProvider, FakeUI, make_call, make_config, make_response
from tests.test_repository_intelligence import (
    PromptKeyedProvider,
    make_workspace,
    write,
)


class ReferenceProvider(PromptKeyedProvider):
    """Mapping provider that returns explicit references for selected modules."""

    def __init__(self, references: dict[str, list[str]] | None = None) -> None:
        super().__init__(prefix="RefMapped")
        self.references = references or {}

    def stream_chat(self, messages, tools, *, on_text=None, on_reasoning=None):
        module_id = self.module_id_from(messages)
        with self._lock:
            self.calls.append({"messages": messages, "tools": tools, "module": module_id})
        content = json.dumps(
            {
                "summary": f"RefMapped {module_id} purpose.",
                "responsibilities": [f"Owns {module_id} behavior"],
                "key_files": [],
                "entry_points": [],
                "dependencies": [],
                "references": list(self.references.get(module_id, [])),
                "notes": "reference fake",
            }
        )
        if on_text is not None:
            on_text(content)
        return LLMResponse(content=content, finish_reason="stop", model="fake")


def add_reference_workspace(tmp_path: Path) -> Path:
    workspace = make_workspace(tmp_path)
    write(
        workspace,
        "pico_core/session.py",
        "from .sessions import SessionError\n"
        "import json\n"
        "CONFIG = 'web/settings.yaml'\n"
        "GUIDE = '../docs/guide.md'\n"
        "\n"
        "def run():\n"
        "    return 1\n",
    )
    write(workspace, "web/settings.yaml", "port: 8080\n")
    return workspace


def repository_message(messages: list[dict[str, Any]]) -> str:
    for message in messages:
        content = message.get("content")
        if isinstance(content, str) and content.startswith("<repository_context"):
            return content
    raise AssertionError("repository_context message not found")


def test_detection_extracts_verified_references_and_generated_docs_navigate(
    tmp_path: Path,
) -> None:
    workspace = add_reference_workspace(tmp_path)
    files = RepositoryScanner(workspace).list_files()[0]
    detection = ModuleDetector(workspace).detect(files)
    modules = detection.module_map()
    assert "pico_core/sessions.py" in modules["pico_core"].references
    assert "web/settings.yaml" in modules["pico_core"].references
    assert "docs/guide.md" in modules["pico_core"].references
    assert modules["web"].references == []

    config = Config(
        repository_intelligence_use_agents=False,
        repository_intelligence_context_tokens=1000,
    )
    manager = RepositoryIntelligenceManager(workspace, config)
    result = manager.initialize()
    assert result.ok is True
    index = manager.index
    assert index is not None
    mapped = index.module_map()
    assert "web/settings.yaml" in mapped["pico_core"].references
    assert mapped["web"].referenced_by == ["pico_core"]
    assert mapped["docs"].referenced_by == ["pico_core"]

    core_doc = (workspace / ".pico" / "modules" / "pico_core.md").read_text(encoding="utf-8")
    assert "## Related locations" in core_doc
    assert "`web/settings.yaml`" in core_doc
    assert "## Navigation" in core_doc
    web_doc = (workspace / ".pico" / "modules" / "web.md").read_text(encoding="utf-8")
    assert "## Referenced by" in web_doc
    assert "`pico_core`" in web_doc
    router = (workspace / ".pico" / "PICO-ROUTER.md").read_text(encoding="utf-8")
    assert "## Module relationships" in router
    assert "`pico_core` ->" in router and "`web/settings.yaml`" in router
    assert "`web` <- referenced by `pico_core`" in router
    assert "## Router guidance" in router
    assert "module boundary is a navigation hint, not an architectural boundary" in router
    assert "find_files" in router


def test_agent_findings_references_are_normalized_merged_and_validated(
    tmp_path: Path,
) -> None:
    workspace = add_reference_workspace(tmp_path)
    provider = ReferenceProvider(
        {
            "pico_core": [
                "web/settings.yaml",
                "../escape.py",
                "missing.py",
                "pico_core/repo.py",
                "pico_core",
            ]
        }
    )
    config = Config(
        repository_intelligence_max_agents=1,
        repository_intelligence_use_agents=True,
    )
    manager = RepositoryIntelligenceManager(workspace, config, provider=provider)
    mapped = manager.initialize()
    assert mapped.ok is True
    assert provider.calls
    prompt = str(provider.calls[0]["messages"][-1]["content"])
    assert "find_files" in prompt
    assert '"references"' in prompt
    assert "follow only relevant references" in prompt
    index = manager.index
    assert index is not None
    modules = index.module_map()
    core_refs = modules["pico_core"].references
    assert "web/settings.yaml" in core_refs
    assert "pico_core/repo.py" in core_refs
    assert "pico_core/sessions.py" in core_refs
    assert "../escape.py" not in core_refs
    assert "missing.py" not in core_refs
    assert "pico_core" not in core_refs
    assert "pico_core" in modules["web"].referenced_by

    # Persisted reference fields round-trip and reject unsafe values.
    index_manager = RepositoryIndexManager(workspace)
    loaded = index_manager.load_index()
    assert loaded == index
    raw = index.to_dict()
    raw["modules"][0]["references"] = ["../escape.py"]
    with pytest.raises(IndexValidationError, match="unsafe|relative"):
        RepositoryIndex.from_dict(raw)
    raw = index.to_dict()
    raw["modules"][0]["referencedBy"] = ["/absolute"]
    with pytest.raises(IndexValidationError, match="relative"):
        RepositoryIndex.from_dict(raw)

    # Selective refresh preserves enriched references for unaffected modules.
    write(workspace, "web/app.py", "def main():\n    return 'changed'\n")
    refreshed = manager.refresh()
    assert refreshed.ok is True and refreshed.action == "refreshed"
    assert refreshed.refreshed_modules == ["web"]
    after = manager.index.module_map() if manager.index is not None else {}
    assert "pico_core/repo.py" in after["pico_core"].references
    assert "web/settings.yaml" in after["pico_core"].references


def test_reference_freshness_marks_referencing_modules_stale_and_refresh_updates_docs(
    tmp_path: Path,
) -> None:
    workspace = add_reference_workspace(tmp_path)
    provider = PromptKeyedProvider(prefix="Mapped")
    config = Config(repository_intelligence_max_agents=1)
    manager = RepositoryIntelligenceManager(workspace, config, provider=provider)
    assert manager.initialize().ok is True
    core_doc_path = workspace / ".pico" / "modules" / "pico_core.md"
    assert "web/settings.yaml" in core_doc_path.read_text(encoding="utf-8")
    calls_after_map = len(provider.calls)

    (workspace / "web" / "settings.yaml").unlink()
    report = manager.check_freshness()
    assert report is not None
    assert "pico_core" in report.stale_module_ids
    assert "web" in report.stale_module_ids
    assert "web/settings.yaml" in report.paths_for("pico_core")

    refreshed = manager.refresh()
    assert refreshed.ok is True and refreshed.action == "refreshed"
    assert "pico_core" in refreshed.refreshed_modules
    assert "web" in refreshed.refreshed_modules
    assert len(provider.calls) == calls_after_map + 2
    updated_doc = core_doc_path.read_text(encoding="utf-8")
    assert "web/settings.yaml" not in updated_doc
    assert "pico_core/sessions.py" in updated_doc
    assert manager.index is not None
    assert "web/settings.yaml" not in manager.index.module_map()["pico_core"].references
    assert manager.check_freshness().is_stale is False


def test_context_frontier_and_navigation_progress_are_bounded(tmp_path: Path) -> None:
    workspace = add_reference_workspace(tmp_path)
    config = Config(
        repository_intelligence_use_agents=False,
        repository_intelligence_context_tokens=800,
    )
    manager = RepositoryIntelligenceManager(workspace, config)
    assert manager.initialize().ok is True

    context = manager.context_for("Fix pico_core/session.py")
    assert context is not None
    assert context.startswith('<repository_context source="generated-repository-intelligence"')
    assert context.rstrip().endswith("</repository_context>")
    assert "first navigation layer" in context
    assert "## Related locations (follow when relevant)" in context
    assert "`web/settings.yaml` is a file" in context
    assert "doc `.pico/modules/web.md`" in context
    # Related documentation is listed as a frontier, never loaded wholesale.
    assert "### Module: web" not in context
    assert context.count("## Summary") == 1
    assert "web/settings.yaml" in manager.last_context_references
    assert len(context) <= config.repository_intelligence_context_tokens * 4
    assert manager.last_context_tokens <= config.repository_intelligence_context_tokens

    web_context = manager.context_for("Change web/settings.yaml")
    assert web_context is not None
    assert "### Module: web (fresh)" in web_context
    assert "`pico_core` references this module" in web_context
    assert "### Module: pico_core" not in web_context
    assert web_context.count("## Summary") == 1

    generic = manager.context_for("Summarize the project")
    assert generic is not None
    assert "## Related locations" not in generic
    assert "### Module:" not in generic

    # Track a task exploration and show progress/pending references without re-searching.
    manager.begin_navigation_task("Fix pico_core/session.py")
    manager.record_tool_exploration("read_file", {"path": "pico_core/session.py"})
    manager.record_tool_exploration("search_files", {"pattern": "SessionError", "path": "pico_core"})
    manager.record_tool_exploration("search_files", {"pattern": "SessionError", "path": "pico_core"})
    manager.record_tool_exploration("list_dir", {"path": "web"})
    manager.record_tool_exploration("read_file", {"path": "../outside.py"})
    progress_context = manager.context_for("Fix pico_core/session.py")
    assert progress_context is not None
    assert "## Exploration progress (current task)" in progress_context
    assert "Inspected files: `pico_core/session.py`" in progress_context
    assert "Visited modules:" in progress_context
    assert "search_files `SessionError` in `pico_core` (x2)" in progress_context
    assert "Discovered references not yet inspected:" in progress_context
    assert len(progress_context) <= config.repository_intelligence_context_tokens * 4
    snapshot = manager.navigation_snapshot()
    assert snapshot["exploredFiles"] == ["pico_core/session.py"]
    assert snapshot["searches"][0]["count"] == 2
    assert "../outside.py" not in snapshot["exploredFiles"]

    manager.record_tool_exploration("read_file", {"path": "web/settings.yaml"})
    snapshot = manager.navigation_snapshot()
    assert snapshot["exploredFiles"] == ["pico_core/session.py", "web/settings.yaml"]
    final_context = manager.context_for("Fix pico_core/session.py")
    assert final_context is not None
    assert "Inspected files: `pico_core/session.py`, `web/settings.yaml`" in final_context

    manager.begin_navigation_task("Change web/app.py")
    reset_context = manager.context_for("Change web/app.py")
    assert reset_context is not None
    assert "## Exploration progress" not in reset_context
    assert manager.navigation_snapshot()["exploredFiles"] == []


def test_runtime_records_progressive_exploration_and_resets_between_turns(
    tmp_path: Path,
) -> None:
    workspace = add_reference_workspace(tmp_path)
    config = make_config(repository_intelligence_max_agents=1)
    manager = RepositoryIntelligenceManager(workspace, config, provider=PromptKeyedProvider())
    assert manager.initialize().ok is True
    session_manager = SessionManager.create(
        workspace,
        base_dir=tmp_path / "sessions",
        metadata={"model": config.model, "provider": config.provider},
    )
    provider = FakeProvider(
        [
            make_response(
                "",
                tool_calls=[
                    make_call(
                        "read_file",
                        {"path": "pico_core/session.py"},
                        call_id="call_read_core",
                    )
                ],
            ),
            make_response("First done"),
            make_response("Second done"),
        ]
    )
    agent = Agent(
        config=config,
        workspace=workspace,
        provider=provider,
        tools=build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=FakeUI(),
        session_manager=session_manager,
        repository_intelligence=manager,
    )

    first = agent.run_turn("Fix pico_core/session.py reference usage")
    assert first.content == "First done"
    first_request = repository_message(provider.calls[0]["messages"])
    assert "## Exploration progress (current task)" not in first_request
    assert "## Related locations (follow when relevant)" in first_request
    assert "`web/settings.yaml`" in first_request

    second_request = repository_message(provider.calls[1]["messages"])
    assert "## Exploration progress (current task)" in second_request
    assert "Inspected files: `pico_core/session.py`" in second_request
    assert "Visited modules: `pico_core`" in second_request
    assert "Discovered references not yet inspected:" in second_request
    assert "`web/settings.yaml`" in second_request
    assert "repository_context" not in json.dumps(agent.context.history)
    assert "repository_context" not in session_manager.session_file.read_text(encoding="utf-8")
    assert manager.navigation_snapshot()["exploredFiles"] == ["pico_core/session.py"]

    second = agent.run_turn("Change web/settings.yaml port")
    assert second.content == "Second done"
    third_request = repository_message(provider.calls[2]["messages"])
    assert "## Exploration progress" not in third_request
    assert "Inspected files: `pico_core/session.py`" not in third_request
    assert "### Module: web (fresh)" in third_request
    snapshot = manager.navigation_snapshot()
    assert snapshot["task"] == "Change web/settings.yaml port"
    assert snapshot["exploredFiles"] == []
