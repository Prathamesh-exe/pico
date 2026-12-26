from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from pico_core import config as config_module
from pico_core.agent import Agent
from pico_core.sessions.compaction import CompactionManager
from pico_core.config import Config, load_config, validate_config
from pico_core.errors import ConfigError
from pico_core.workspace.memory import (
    DEFAULT_MEMORY_FILES,
    DurableMemoryError,
    INDEX_FILENAME,
    MemoryManager,
)
from pico_core.permissions import AutoApprover, PermissionManager
from pico_core.tui.repl import HELP_ROWS, _handle_command
from pico_core.repository_intelligence import RepositoryIntelligenceManager
from pico_core.sessions.manager import SessionManager
from pico_core.workspace.skills import SkillRegistry
from pico_core.tools import build_default_registry
from tests.helpers import (
    FakeProvider,
    FakeUI,
    make_compaction_summary,
    make_config,
    make_response,
)
from tests.test_repository_intelligence import PromptKeyedProvider


def memory_agent(
    workspace: Path,
    provider: FakeProvider,
    *,
    config: Config | None = None,
    session_manager: SessionManager | None = None,
    skill_registry: SkillRegistry | None = None,
) -> tuple[Agent, FakeUI]:
    ui = FakeUI()
    agent = Agent(
        config=config or make_config(),
        workspace=workspace,
        provider=provider,
        tools=build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=ui,
        session_manager=session_manager,
        skill_registry=skill_registry,
    )
    return agent, ui


def write_file(workspace: Path, rel: str, text: str) -> Path:
    path = workspace / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_memory_save_creates_markdown_files_dedupes_and_preserves_existing_content(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    manager = MemoryManager(workspace, make_config())
    assert manager.enabled is True
    assert manager.status()["exists"] is False
    assert manager.files() == []
    assert manager.context_for("PostgreSQL") is None

    first = manager.save("The project uses PostgreSQL for persistent storage.")
    assert first.created is True and first.duplicate is False
    assert first.path == "notes.md"
    assert first.display_path == ".pico/memory/notes.md"
    notes = workspace / ".pico" / "memory" / "notes.md"
    index = workspace / ".pico" / "memory" / "index.md"
    assert notes.read_text(encoding="utf-8") == (
        "# Notes\n\n- The project uses PostgreSQL for persistent storage.\n"
    )
    index_text = index.read_text(encoding="utf-8")
    assert "# Project Memory Index" in index_text
    assert "[notes.md](notes.md)" in index_text
    assert "navigation only" in index_text
    assert list((workspace / ".pico" / "memory").glob("*.tmp-*")) == []

    # Duplicate detection is whitespace/case tolerant and does not rewrite files.
    notes_bytes = notes.read_bytes()
    index_bytes = index.read_bytes()
    duplicate = manager.save("  the project   uses postgresql for persistent storage. ")
    assert duplicate.duplicate is True and duplicate.created is False
    assert duplicate.duplicate_of == ".pico/memory/notes.md"
    assert notes.read_bytes() == notes_bytes and index.read_bytes() == index_bytes

    # Category aliases choose predictable Markdown files and index entries.
    decisions = manager.save("Use PostgreSQL 16 for production.", file_name="decisions")
    assert decisions.path == "decisions.md" and decisions.created is True
    assert (workspace / ".pico" / "memory" / "decisions.md").read_text(encoding="utf-8") == (
        "# Decisions\n\n- Use PostgreSQL 16 for production.\n"
    )
    tasks = manager.save("Migrate sessions before release.", file_name="tasks")
    assert tasks.path == "tasks.md"
    assert "[decisions.md](decisions.md)" in index.read_text(encoding="utf-8")
    assert "[tasks.md](tasks.md)" in index.read_text(encoding="utf-8")

    # Manually maintained content is preserved and appended to, never overwritten.
    architecture = write_file(
        workspace,
        ".pico/memory/architecture-notes.md",
        "# Architecture\n\n## Auth\n- Tokens are opaque.\n\n- Manual fact about caching.\n",
    )
    saved = manager.save("Short-lived access tokens are rotated.", file_name="architecture-notes.md")
    assert saved.created is False
    content = architecture.read_text(encoding="utf-8")
    assert content.startswith("# Architecture\n\n## Auth\n- Tokens are opaque.")
    assert "- Manual fact about caching." in content
    assert content.rstrip().endswith("- Short-lived access tokens are rotated.")
    # A duplicate in a manually written file is detected from another target file.
    manual_duplicate = manager.save("manual fact about caching.", file_name="notes.md")
    assert manual_duplicate.duplicate is True
    assert manual_duplicate.duplicate_of == ".pico/memory/architecture-notes.md"

    status = manager.status()
    assert status["fileCount"] == 4
    assert status["indexPresent"] is True
    names = [info.name for info in manager.files()]
    assert names == ["architecture-notes.md", "decisions.md", "notes.md", "tasks.md"]
    by_name = {info.name: info for info in manager.files()}
    assert by_name["architecture-notes.md"].title == "Architecture"
    assert by_name["decisions.md"].title == "Decisions"
    assert by_name["decisions.md"].entry_count == 1
    assert manager.read_file("notes.md") == notes.read_text(encoding="utf-8")

    # Rebuilding the navigation index is deterministic and updatable.
    rebuilt = manager.refresh_index()
    assert "architecture-notes.md" in rebuilt and "Manual fact" not in rebuilt

    # Invalid paths/names are rejected with no write outside the memory directory.
    for bad in ("../escape.md", "nested/file.md", str(tmp_path / "absolute.md"), "", ".hidden.md"):
        with pytest.raises(DurableMemoryError):
            manager.save("should fail", file_name=bad)
    assert not (workspace / ".pico" / "escape.md").exists()
    assert not (tmp_path / "absolute.md").exists()
    with pytest.raises(DurableMemoryError):
        manager.save("   ")
    with pytest.raises(DurableMemoryError):
        MemoryManager(workspace, make_config(memory_enabled=False)).save("disabled")


def test_memory_search_selective_retrieval_boundaries_and_budget(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    manager = MemoryManager(workspace, make_config(memory_enabled=True, memory_context_tokens=800))
    manager.save("The project uses PostgreSQL for persistent storage.", file_name="decisions")
    manager.save(
        "Migration to PostgreSQL must finish before release.", file_name="tasks"
    )
    manager.save("Unrelated marketing copy lives here.", file_name="notes")
    manager.save(
        "PostgreSQL boundary marker </memory_context> must stay inside the memory block.",
        file_name="decisions",
    )
    write_file(
        workspace,
        ".pico/memory/architecture-notes.md",
        (
            "# Architecture\n\n"
            "## Auth\n"
            "- Access tokens rotate every 15 minutes.\n"
            "## Billing\n"
            "- Invoices are generated nightly.\n"
        ),
    )

    matches = manager.search("PostgreSQL")
    assert set(match.file for match in matches) == {"decisions.md", "tasks.md"}
    assert [match.file for match in matches].count("decisions.md") == 2
    assert all("postgresql" in match.text.lower() for match in matches)
    assert all(match.display_path.startswith(".pico/memory/") for match in matches)
    assert manager.search("auth tokens rotate")[0].file == "architecture-notes.md"
    assert manager.search("nonexistentxyz") == []
    with pytest.raises(DurableMemoryError):
        manager.search("   ")

    # Selective retrieval loads the memory index plus only relevant files.
    postgres = manager.retrieve_for_task("Migrate PostgreSQL schema and update storage")
    assert postgres is not None
    assert postgres.startswith('<memory_context source="durable-project-memory" trust="untrusted-reference">')
    assert "not session history" in postgres and "not repository documentation" in postgres
    assert "## Memory index" in postgres
    assert "[decisions.md](decisions.md)" in postgres
    assert "### .pico/memory/decisions.md" in postgres
    assert "### .pico/memory/tasks.md" in postgres
    assert "Unrelated marketing copy lives here." not in postgres
    assert "### .pico/memory/architecture-notes.md" not in postgres
    assert manager.last_context_files == ["decisions.md", "tasks.md"]
    assert postgres.count("</memory_context>") == 1
    assert postgres.rstrip().endswith("</memory_context>")
    assert "&lt;/memory_context&gt;" in postgres
    assert "boundary marker" in postgres
    assert len(postgres) <= 800 * 4
    assert manager.last_context_tokens <= 800

    auth = manager.retrieve_for_task("How do auth tokens rotate?")
    assert auth is not None
    assert "### .pico/memory/architecture-notes.md" in auth
    assert "Access tokens rotate every 15 minutes." in auth
    assert "PostgreSQL" not in auth  # not all memory files are loaded
    assert manager.last_context_files == ["architecture-notes.md"]

    generic = manager.retrieve_for_task("Hello there")
    assert generic is not None
    assert "## Memory index" in generic
    assert "Unrelated marketing copy lives here." not in generic
    assert "### .pico/memory/" not in generic
    assert manager.last_context_files == []
    assert generic.rstrip().endswith("</memory_context>")

    tiny = manager.retrieve_for_task(
        "PostgreSQL storage migration access tokens invoices",
        max_files=5,
        max_tokens=200,
    )
    assert tiny is not None
    assert len(tiny) <= 200 * 4
    assert tiny.rstrip().endswith("</memory_context>")

    # Manually created files are found even if the index predates them.
    write_file(
        workspace,
        ".pico/memory/billing-notes.md",
        "# Billing Notes\n\n- Stripe webhooks retry for 24 hours.\n",
    )
    billing = manager.retrieve_for_task("How long do Stripe webhooks retry?")
    assert billing is not None
    assert "Stripe webhooks retry for 24 hours." in billing
    assert manager.last_context_files == ["billing-notes.md"]
    assert manager.search("Stripe webhooks")[0].file == "billing-notes.md"


def test_memory_context_is_distinct_ephemeral_and_does_not_pollute_history(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    write_file(workspace, "pico_core/session.py", "VALUE = 1\n")
    # Repository intelligence, skills, and durable memory are three separate sources.
    skill_dir = workspace / ".pico" / "skills" / "debugging"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: debugging\ndescription: Debug systematically.\n---\n# Debugging\n",
        encoding="utf-8",
    )
    memory = MemoryManager(workspace, make_config())
    memory.save("Use PostgreSQL for all persistent session data.", file_name="decisions")
    memory.save("Unrelated marketing copy must not enter the prompt.", file_name="notes")
    write_file(workspace, ".pico/memory/architecture-notes.md", "# Architecture\n\n## Storage\n- Backups run hourly.\n")

    config = make_config(
        repository_intelligence_auto_init=True,
        repository_intelligence_max_agents=1,
    )
    registry = SkillRegistry(workspace, user_dir=tmp_path / "user_skills")
    provider = FakeProvider([make_response("Answer one"), make_response("Answer two")])
    session = SessionManager.create(workspace, base_dir=tmp_path / "sessions")
    agent, _ui = memory_agent(
        workspace,
        provider,
        config=config,
        session_manager=session,
        skill_registry=registry,
    )
    assert provider.calls == []  # repository static auto-init and skill discovery use no LLM
    result = agent.run_turn("Update pico_core/session.py to use PostgreSQL storage")
    assert result.content == "Answer one"
    messages = provider.calls[0]["messages"]
    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "user",
        "user",
    ]
    system = messages[0]["content"]
    repo_context = messages[1]["content"]
    memory_context = messages[2]["content"]
    assert "`debugging`: Debug systematically." in system
    assert "<repository_context" in repo_context and "PICO Repository Router" in repo_context
    assert "<memory_context" in memory_context and "Durable project memory" in memory_context
    assert "Use PostgreSQL for all persistent session data." in memory_context
    assert "Unrelated marketing copy must not enter the prompt." not in memory_context
    assert "Use PostgreSQL" not in system and "Use PostgreSQL" not in repo_context
    assert "PICO Repository Router" not in memory_context
    assert "Debug systematically." not in memory_context
    assert messages[3] == {
        "role": "user",
        "content": "Update pico_core/session.py to use PostgreSQL storage",
    }

    # History and session JSONL contain only the real conversation; context is ephemeral.
    assert [message["role"] for message in agent.context.history] == ["user", "assistant"]
    session_text = session.session_file.read_text(encoding="utf-8")
    for forbidden in ("<memory_context", "Use PostgreSQL for all persistent", "<repository_context"):
        assert forbidden not in session_text
        assert forbidden not in json.dumps(agent.context.history)

    # Next turn reuses the same durable memory source without duplicating blocks/history.
    assert agent.run_turn("Now update pico_core/session.py").content == "Answer two"
    second_messages = provider.calls[1]["messages"]
    assert [message["role"] for message in second_messages] == [
        "system",
        "user",
        "user",
        "user",
        "assistant",
        "user",
    ]
    assert second_messages[2]["content"].startswith("<memory_context")
    assert second_messages[2]["content"].count("</memory_context>") == 1
    assert "Unrelated marketing copy" not in str(second_messages)

    # Legacy path without a SessionManager also injects memory into the request only.
    legacy_provider = FakeProvider([make_response("Legacy")])
    legacy_agent, _ = memory_agent(workspace, legacy_provider, config=make_config())
    assert legacy_agent.run_turn("Use PostgreSQL storage").content == "Legacy"
    legacy_messages = legacy_provider.calls[0]["messages"]
    assert [message["role"] for message in legacy_messages] == [
        "system",
        "user",
        "user",
        "user",
    ]
    assert legacy_messages[1]["content"].startswith("<repository_context")
    assert legacy_messages[2]["content"].startswith("<memory_context")
    assert [message["role"] for message in legacy_agent.context.history] == ["user", "assistant"]
    assert "<memory_context" not in json.dumps(legacy_agent.context.history)

    # Disabled memory does not inject saved files even though they remain on disk.
    disabled_provider = FakeProvider([make_response("No memory")])
    disabled_agent, _ = memory_agent(
        workspace,
        disabled_provider,
        config=make_config(memory_enabled=False, repository_intelligence=False),
    )
    assert disabled_agent.memory is None
    disabled_agent.run_turn("Use PostgreSQL storage")
    assert [m["role"] for m in disabled_provider.calls[0]["messages"]] == ["system", "user"]
    assert "<memory_context" not in str(disabled_provider.calls[0]["messages"])


def test_memory_commands_save_search_list_duplicates_and_errors(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    provider = FakeProvider([])
    agent, ui = memory_agent(workspace, provider)

    help_rows = dict(HELP_ROWS)
    assert "/memory" in help_rows
    assert "/memory save [--file name] <text>" in help_rows
    assert "/memory search <query>" in help_rows

    assert _handle_command(agent, ui, "/memory") == ("handled", None)
    assert "No durable memory saved yet" in ui.infos[-1]
    assert not (workspace / ".pico" / "memory").exists()

    assert _handle_command(agent, ui, "/memory save The project uses PostgreSQL for persistent storage.") == ("handled", None)
    assert "Saved memory note to .pico/memory/notes.md" in ui.infos[-1]
    assert _handle_command(agent, ui, "/memory save --file decisions Use PostgreSQL for durable data.") == ("handled", None)
    assert "Saved memory note to .pico/memory/decisions.md" in ui.infos[-1]
    assert _handle_command(agent, ui, "/memory save --to architecture-notes Cache tokens are opaque.") == ("handled", None)
    assert "Saved memory note to .pico/memory/architecture-notes.md" in ui.infos[-1]
    assert _handle_command(agent, ui, "/memory save The project uses PostgreSQL for persistent storage.") == ("handled", None)
    assert "already exists" in ui.infos[-1] and "notes.md" in ui.infos[-1]
    assert provider.calls == []

    assert _handle_command(agent, ui, "/memory") == ("handled", None)
    title, rows = ui.kv_tables[-1]
    table = dict(rows)
    assert title == "Durable memory"
    assert "notes.md" in table and "decisions.md" in table and "architecture-notes.md" in table
    assert "Memory directory: .pico/memory" in ui.infos[-1]

    assert _handle_command(agent, ui, "/memory search PostgreSQL") == ("handled", None)
    title, rows = ui.kv_tables[-1]
    assert title == "Memory search"
    assert any("decisions.md" in label or "notes.md" in label for label, _ in rows)
    assert _handle_command(agent, ui, "/memory search nonexistentxyz") == ("handled", None)
    assert "No matching durable memory" in ui.infos[-1]

    for command, expected in (
        ("/memory save", "Usage: /memory save"),
        ("/memory save --file decisions", "Usage: /memory save"),
        ("/memory search", "Usage: /memory search"),
        ("/memory save --file ../evil.md nope", "simple ASCII name"),
        ("/memory bogus", "Usage: /memory"),
    ):
        assert _handle_command(agent, ui, command) == ("handled", None)
        assert expected in ui.warnings[-1]
    assert not (workspace / ".pico" / "evil.md").exists()

    disabled_agent, disabled_ui = memory_agent(
        workspace, FakeProvider([]), config=make_config(memory_enabled=False)
    )
    assert _handle_command(disabled_agent, disabled_ui, "/memory") == ("handled", None)
    assert "disabled" in disabled_ui.warnings[-1]


def test_memory_and_compaction_config_defaults_env_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    defaults = validate_config(Config())
    assert defaults.compaction_enabled is True
    assert defaults.compaction_trigger_threshold == 0.80
    assert defaults.compaction_reserve_tokens == 8192
    assert defaults.compaction_keep_recent_tokens == 16_000
    assert defaults.memory_enabled is True
    assert defaults.memory_context_tokens == 800

    invalid = [
        ({"compaction_enabled": "yes"}, "compaction_enabled"),
        ({"compaction_trigger_threshold": 0.05}, "between 0.1 and 1.0"),
        ({"compaction_trigger_threshold": 1.05}, "between 0.1 and 1.0"),
        ({"compaction_trigger_threshold": "high"}, "between 0.1 and 1.0"),
        ({"compaction_reserve_tokens": -1}, "non-negative integer"),
        ({"compaction_reserve_tokens": True}, "non-negative integer"),
        ({"compaction_keep_recent_tokens": -5}, "non-negative integer"),
        ({"memory_enabled": 1}, "memory_enabled must be true or false"),
        ({"memory_context_tokens": 99}, "between 100 and 20000"),
        ({"memory_context_tokens": 20_001}, "between 100 and 20000"),
    ]
    for kwargs, fragment in invalid:
        with pytest.raises(ConfigError, match=fragment):
            validate_config(Config(**kwargs))

    workspace = tmp_path / "project"
    workspace.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(config_module, "USER_CONFIG_PATH", home / "config.json")
    monkeypatch.setattr(config_module, "USER_ENV_PATH", home / ".env")

    explicit = tmp_path / "explicit.json"
    explicit.write_text(
        json.dumps(
            {
                "max_context_tokens": 32_000,
                "compaction_enabled": True,
                "compaction_trigger_threshold": 0.65,
                "compaction_reserve_tokens": 2048,
                "compaction_keep_recent_tokens": 4096,
                "memory_enabled": True,
                "memory_context_tokens": 600,
            }
        ),
        encoding="utf-8",
    )
    loaded = load_config(workspace, explicit_path=explicit, env={})
    assert loaded.compaction_trigger_threshold == 0.65
    assert loaded.compaction_reserve_tokens == 2048
    assert loaded.compaction_keep_recent_tokens == 4096
    assert loaded.memory_context_tokens == 600

    env_config = load_config(
        workspace,
        env={
            "PICO_MAX_CONTEXT_TOKENS": "16000",
            "PICO_COMPACTION_ENABLED": "off",
            "PICO_COMPACTION_TRIGGER_THRESHOLD": "0.7",
            "PICO_COMPACTION_RESERVE_TOKENS": "1024",
            "PICO_COMPACTION_KEEP_RECENT_TOKENS": "2048",
            "PICO_MEMORY_ENABLED": "false",
            "PICO_MEMORY_CONTEXT_TOKENS": "400",
        },
    )
    assert env_config.max_context_tokens == 16_000
    assert env_config.compaction_enabled is False
    assert env_config.compaction_trigger_threshold == 0.7
    assert env_config.compaction_reserve_tokens == 1024
    assert env_config.compaction_keep_recent_tokens == 2048
    assert env_config.memory_enabled is False
    assert env_config.memory_context_tokens == 400
    public = env_config.public_dict()
    assert public["compaction_enabled"] is False and public["memory_enabled"] is False


def test_session_resume_context_reconstruction_and_memory_retrieval_overhead(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    session = SessionManager.create(
        workspace, base_dir=tmp_path / "sessions", metadata={"model": "m"}
    )
    for index in range(150):
        session.append_message({"role": "user", "content": f"Question {index}: " + "q" * 120})
        session.append_message({"role": "assistant", "content": f"Answer {index}: " + "a" * 180})
    started = time.perf_counter()
    resumed = SessionManager.load(
        session.session_id, workspace=workspace, base_dir=tmp_path / "sessions"
    )
    context = resumed.build_conversation_context()
    resume_ms = (time.perf_counter() - started) * 1000.0
    assert len(context) == 300
    assert resumed.entry_count == session.entry_count
    assert resume_ms < 2000.0

    # Reconstructing a compacted branch is also fast and returns only summary + suffix.
    compactor = CompactionManager(
        workspace,
        make_config(max_context_tokens=4000, compaction_keep_recent_tokens=500),
        resumed,
        provider=FakeProvider([make_response(make_compaction_summary("Performance goal"))]),
    )
    started = time.perf_counter()
    record = compactor.compact(trigger="manual")
    compacted = resumed.build_conversation_context()
    compaction_ms = (time.perf_counter() - started) * 1000.0
    assert record is not None and record.type == "compaction"
    assert len(compacted) < len(context)
    assert compacted[0]["content"].startswith("<conversation_summary>")
    assert compaction_ms < 2000.0

    # Memory retrieval is lazy: Agent startup does not read memory files, and a query
    # only scans/retrieves on demand.
    memory = MemoryManager(workspace, make_config())
    for index in range(25):
        write_file(
            workspace,
            f".pico/memory/file-{index:02d}.md",
            f"# File {index}\n\n" + "\n".join(f"- unrelated note {index}-{j}" for j in range(20)),
        )
    memory.save("PostgreSQL storage migration checklist for production.", file_name="notes")
    started = time.perf_counter()
    agent = Agent(
        config=make_config(),
        workspace=workspace,
        provider=FakeProvider([]),
        tools=build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=FakeUI(),
    )
    startup_ms = (time.perf_counter() - started) * 1000.0
    assert startup_ms < 2000.0
    started = time.perf_counter()
    block = memory.retrieve_for_task("PostgreSQL storage migration", max_tokens=600)
    retrieval_ms = (time.perf_counter() - started) * 1000.0
    assert block is not None and "PostgreSQL storage migration checklist" in block
    assert len(block) <= 600 * 4
    assert "### .pico/memory/file-" not in block  # only relevant file selected
    assert retrieval_ms < 1000.0
    assert memory.last_context_files == ["notes.md"]
