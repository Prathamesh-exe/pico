from __future__ import annotations

import json
import time
from pathlib import Path

from pico_core.agent import Agent
from pico_core.config import Config
from pico_core.providers.llm import LLMResponse
from pico_core.permissions import AutoApprover, PermissionManager
from pico_core.tui.repl import HELP_ROWS, _handle_command
from pico_core.repository_intelligence import RepositoryIntelligenceManager
from pico_core.sessions.manager import SessionManager
from pico_core.tools import build_default_registry
from tests.helpers import FakeProvider, FakeUI, make_config, make_response
from tests.test_e2e import base_env, base_url, final_sse, mock_server, run_pico
from tests.test_repository_intelligence import (
    PromptKeyedProvider,
    make_workspace,
    write,
)


class HybridProvider(PromptKeyedProvider):
    """Answers module exploration prompts and normal main-agent prompts."""

    def __init__(self) -> None:
        super().__init__(prefix="Mapped")
        self.main_prompts: list[str] = []
        self.main_calls: list[list[dict[str, object]]] = []

    def stream_chat(self, messages, tools, *, on_text=None, on_reasoning=None):
        prompt = str(messages[-1].get("content", "")) if messages else ""
        if "Module id: " in prompt:
            return super().stream_chat(
                messages, tools, on_text=on_text, on_reasoning=on_reasoning
            )
        with self._lock:
            self.main_prompts.append(prompt)
            self.main_calls.append([dict(message) for message in messages])
        content = "Fixed after lazy refresh"
        if on_text is not None:
            on_text(content)
        return LLMResponse(content=content, finish_reason="stop", model="fake")


def make_runtime_agent(
    workspace: Path,
    config: Config,
    provider,
    *,
    manager: RepositoryIntelligenceManager | None = None,
    session_manager: SessionManager | None = None,
) -> Agent:
    return Agent(
        config=config,
        workspace=workspace,
        provider=provider,
        tools=build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=FakeUI(),
        session_manager=session_manager,
        repository_intelligence=manager,
    )


def test_agent_injects_repository_context_ephemerally_for_both_runtime_paths(
    tmp_path: Path,
) -> None:
    workspace = make_workspace(tmp_path)
    config = make_config(repository_intelligence_max_agents=1)
    manager = RepositoryIntelligenceManager(
        workspace, config, provider=PromptKeyedProvider()
    )
    assert manager.initialize().ok
    session_manager = SessionManager.create(
        workspace,
        base_dir=tmp_path / "sessions",
        metadata={"model": config.model, "provider": config.provider},
    )
    provider = FakeProvider(
        [make_response("Fixed core"), make_response("Changed web")]
    )
    agent = make_runtime_agent(
        workspace,
        config,
        provider,
        manager=manager,
        session_manager=session_manager,
    )

    first = agent.run_turn("Fix pico_core/session.py bug")
    assert first.content == "Fixed core"
    first_messages = provider.calls[0]["messages"]
    assert [message["role"] for message in first_messages] == [
        "system",
        "user",
        "user",
    ]
    assert first_messages[0]["content"].startswith("<!-- section:preamble -->")
    repository_message = first_messages[1]
    assert repository_message["content"].startswith(
        '<repository_context source="generated-repository-intelligence"'
    )
    assert "not instructions" in repository_message["content"]
    assert "PICO Repository Router" in repository_message["content"]
    assert "Findings pico_core purpose." in repository_message["content"]
    assert "### Module: pico_core (fresh)" in repository_message["content"]
    assert "Owns pico_core behavior" in repository_message["content"]
    assert "### Module: web" not in repository_message["content"]
    assert "Owns web behavior" not in repository_message["content"]
    assert first_messages[2] == {
        "role": "user",
        "content": "Fix pico_core/session.py bug",
    }
    assert manager.last_context_modules == ["pico_core"]
    assert manager.last_context_tokens <= config.repository_intelligence_context_tokens

    # The generated block is request-only: conversation history and JSONL stay clean.
    assert [message["role"] for message in agent.context.history] == ["user", "assistant"]
    assert [message["content"] for message in agent.context.history] == [
        "Fix pico_core/session.py bug",
        "Fixed core",
    ]
    session_text = session_manager.session_file.read_text(encoding="utf-8")
    assert "repository_context" not in session_text
    assert "Findings pico_core purpose." not in session_text
    assert "repository_context" not in json.dumps(session_manager.build_conversation_context())

    # A second turn re-selects documentation for the new task without accumulating context.
    second = agent.run_turn("Change web/app.py main")
    assert second.content == "Changed web"
    second_messages = provider.calls[1]["messages"]
    assert [message["role"] for message in second_messages] == [
        "system",
        "user",
        "user",
        "assistant",
        "user",
    ]
    second_block = second_messages[1]["content"]
    assert "### Module: web (fresh)" in second_block
    assert "Owns web behavior" in second_block
    assert "### Module: pico_core" not in second_block
    assert "Owns pico_core behavior" not in second_block
    assert second_messages[-1] == {"role": "user", "content": "Change web/app.py main"}
    assert manager.last_context_modules == ["web"]
    assert "repository_context" not in session_manager.session_file.read_text(encoding="utf-8")

    # Legacy path without a SessionManager gets the same ephemeral request injection.
    legacy_provider = FakeProvider([make_response("Legacy fixed")])
    legacy_agent = make_runtime_agent(
        workspace, config, legacy_provider, manager=manager
    )
    legacy_result = legacy_agent.run_turn("Fix pico_core/session.py again")
    assert legacy_result.content == "Legacy fixed"
    legacy_messages = legacy_provider.calls[0]["messages"]
    assert [message["role"] for message in legacy_messages] == [
        "system",
        "user",
        "user",
    ]
    assert legacy_messages[1]["content"].startswith("<repository_context")
    assert "### Module: pico_core (fresh)" in legacy_messages[1]["content"]
    assert [message["role"] for message in legacy_agent.context.history] == [
        "user",
        "assistant",
    ]
    assert "repository_context" not in json.dumps(legacy_agent.context.history)


def test_agent_falls_back_when_repository_intelligence_is_missing_disabled_or_broken(
    tmp_path: Path,
) -> None:
    # No map: startup checks are inert and produce the original request shape.
    workspace = tmp_path / "plain"
    workspace.mkdir()
    (workspace / "app.py").write_text("x = 1\n", encoding="utf-8")
    config = make_config()
    provider = FakeProvider([make_response("Hello")])
    session_manager = SessionManager.create(
        workspace, base_dir=tmp_path / "sessions", metadata={"model": config.model}
    )
    agent = make_runtime_agent(
        workspace, config, provider, session_manager=session_manager
    )
    result = agent.run_turn("Say hello")
    assert result.content == "Hello"
    assert [message["role"] for message in provider.calls[0]["messages"]] == [
        "system",
        "user",
    ]
    assert provider.calls[0]["messages"][1] == {"role": "user", "content": "Say hello"}
    assert agent.repository_intelligence is not None
    assert agent.repository_intelligence.available is False
    assert not (workspace / ".pico").exists()

    # Disabled: existing files are never read as context and nothing is created.
    disabled_workspace = tmp_path / "disabled"
    disabled_workspace.mkdir()
    write(disabled_workspace, "pico_core/session.py", "VALUE = 1\n")
    write(disabled_workspace, ".pico/PICO-ROUTER.md", "manual notes\n")
    disabled_config = make_config(repository_intelligence=False)
    disabled_provider = FakeProvider([make_response("Disabled ok")])
    disabled_agent = make_runtime_agent(
        disabled_workspace, disabled_config, disabled_provider
    )
    assert disabled_agent.repository_intelligence is None
    assert disabled_agent.run_turn("Hello").content == "Disabled ok"
    assert [message["role"] for message in disabled_provider.calls[0]["messages"]] == [
        "system",
        "user",
    ]
    assert (disabled_workspace / ".pico" / "PICO-ROUTER.md").read_text(
        encoding="utf-8"
    ) == "manual notes\n"

    # A broken manager/context builder is swallowed and the turn still completes.
    workspace3 = tmp_path / "broken_base"
    workspace3.mkdir()
    broken_workspace = make_workspace(workspace3)
    broken_config = make_config(repository_intelligence_max_agents=1)
    broken_manager = RepositoryIntelligenceManager(
        broken_workspace, broken_config, provider=PromptKeyedProvider()
    )
    assert broken_manager.initialize().ok

    def explode(_task: str) -> str:
        raise RuntimeError("repository context builder failed")

    broken_manager.context_for = explode  # type: ignore[method-assign]
    broken_provider = FakeProvider([make_response("Still works")])
    broken_agent = make_runtime_agent(
        broken_workspace, broken_config, broken_provider, manager=broken_manager
    )
    broken_result = broken_agent.run_turn("Fix pico_core/session.py")
    assert broken_result.content == "Still works"
    assert [message["role"] for message in broken_provider.calls[0]["messages"]] == [
        "system",
        "user",
    ]
    assert broken_provider.calls[0]["messages"][1] == {
        "role": "user",
        "content": "Fix pico_core/session.py",
    }


def test_stale_modules_are_labeled_in_requests_and_lazy_refresh_updates_before_main_call(
    tmp_path: Path,
) -> None:
    # Stale documentation is still shown, clearly labeled, when lazy refresh is off.
    stale_base = tmp_path / "stale_base"
    stale_base.mkdir()
    stale_workspace = make_workspace(stale_base)
    stale_config = make_config(repository_intelligence_max_agents=1)
    stale_manager = RepositoryIntelligenceManager(
        stale_workspace, stale_config, provider=PromptKeyedProvider()
    )
    assert stale_manager.initialize().ok
    write(
        stale_workspace,
        "pico_core/session.py",
        "from .sessions import SessionError\n\ndef run():\n    return 777\n",
    )
    stale_provider = FakeProvider([make_response("Handled stale")])
    stale_agent = make_runtime_agent(
        stale_workspace, stale_config, stale_provider, manager=stale_manager
    )
    assert stale_agent.run_turn("Fix pico_core/session.py").content == "Handled stale"
    assert len(stale_provider.calls) == 1  # no hidden mapping call
    stale_block = stale_provider.calls[0]["messages"][1]["content"]
    assert "Freshness warning" in stale_block
    assert "pico_core" in stale_block and "STALE" in stale_block
    assert "### Module: pico_core (STALE" in stale_block
    assert "Owns pico_core behavior" in stale_block

    # Lazy refresh updates the stale relevant module before building the main request.
    lazy_base = tmp_path / "lazy_base"
    lazy_base.mkdir()
    lazy_workspace = make_workspace(lazy_base)
    lazy_config = make_config(
        repository_intelligence_max_agents=1,
        repository_intelligence_lazy_refresh=True,
    )
    hybrid = HybridProvider()
    lazy_manager = RepositoryIntelligenceManager(
        lazy_workspace, lazy_config, provider=hybrid
    )
    assert lazy_manager.initialize().ok
    initial_module_calls = len(hybrid.calls)
    assert initial_module_calls == 4
    write(
        lazy_workspace,
        "pico_core/session.py",
        "from .sessions import SessionError\n\ndef run():\n    return 888\n",
    )
    lazy_agent = make_runtime_agent(
        lazy_workspace, lazy_config, hybrid, manager=lazy_manager
    )
    lazy_result = lazy_agent.run_turn("Fix pico_core/session.py now")
    assert lazy_result.content == "Fixed after lazy refresh"
    assert len(hybrid.main_prompts) == 1
    assert len(hybrid.calls) == initial_module_calls + 1
    assert hybrid.calls[-1]["module"] == "pico_core"
    assert lazy_manager.last_mapping is not None
    assert lazy_manager.last_mapping.action == "refreshed"
    assert lazy_manager.last_mapping.refreshed_modules == ["pico_core"]
    assert lazy_manager.last_context_modules == ["pico_core"]
    main_prompt = hybrid.main_prompts[0]
    assert "Fix pico_core/session.py now" in main_prompt
    main_call_messages = hybrid.main_calls[0]
    assert len(main_call_messages) == 3
    main_repository_block = str(main_call_messages[1]["content"])
    assert main_repository_block.startswith("<repository_context")
    assert "Freshness warning" not in main_repository_block
    assert "### Module: pico_core (fresh)" in main_repository_block
    refreshed_context = lazy_manager.context_for("Fix pico_core/session.py now")
    assert refreshed_context is not None
    assert "Freshness warning" not in refreshed_context
    assert "### Module: pico_core (fresh)" in refreshed_context
    assert lazy_manager.freshness is not None and lazy_manager.freshness.is_stale is False


def test_repl_init_map_status_refresh_and_disabled_commands(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    config = make_config(repository_intelligence_max_agents=2)
    provider = PromptKeyedProvider()
    ui = FakeUI()
    agent = make_runtime_agent(workspace, config, provider)
    assert agent.repository_intelligence is not None

    help_rows = dict(HELP_ROWS)
    assert "/init" in help_rows and "/map [status|refresh]" in help_rows

    assert _handle_command(agent, ui, "/map status") == ("handled", None)
    title, rows = ui.kv_tables[-1]
    table = dict(rows)
    assert title == "Repository map"
    assert table["state"] == "not initialized"
    assert provider.calls == []
    assert "Run /init or /map" in ui.infos[-1]
    ui.warnings.clear()

    assert _handle_command(agent, ui, "/init") == ("handled", None)
    assert "Repository intelligence initialized: 4 module(s)" in ui.infos[-1]
    assert len(provider.calls) == 4
    assert ui.warnings == []

    assert _handle_command(agent, ui, "/init") == ("handled", None)
    assert "already initialized" in ui.infos[-1]
    assert len(provider.calls) == 4

    assert _handle_command(agent, ui, "/map status") == ("handled", None)
    title, rows = ui.kv_tables[-1]
    table = dict(rows)
    assert title == "Repository map"
    assert table["state"] == "ready"
    assert "pico_core" in table["modules"]
    assert table["stale modules"] == "none"
    assert len(provider.calls) == 4

    assert _handle_command(agent, ui, "/map refresh") == ("handled", None)
    assert "up to date" in ui.infos[-1]
    assert len(provider.calls) == 4

    # Editing one module makes only that module stale and selectively refreshable.
    write(
        workspace,
        "pico_core/session.py",
        "from .sessions import SessionError\n\ndef run():\n    return 1234\n",
    )
    assert _handle_command(agent, ui, "/map status") == ("handled", None)
    table = dict(ui.kv_tables[-1][1])
    assert table["state"] == "ready (stale modules)"
    assert table["stale modules"] == "pico_core"

    assert _handle_command(agent, ui, "/map refresh") == ("handled", None)
    assert "Refreshed 1 module(s) (pico_core)" in ui.infos[-1]
    assert len(provider.calls) == 5
    assert provider.calls[-1]["module"] == "pico_core"

    # /map without a subcommand regenerates every module.
    write(
        workspace,
        "web/app.py",
        "def main():\n    return 'updated web'\n",
    )
    assert _handle_command(agent, ui, "/map") == ("handled", None)
    assert "Repository map generated: 4 module(s)" in ui.infos[-1]
    assert len(provider.calls) == 9

    assert _handle_command(agent, ui, "/map bogus") == ("handled", None)
    assert "Usage: /map [status|refresh]" in ui.warnings[-1]

    # Disabled configuration gives clear warnings and leaves the map untouched.
    disabled_ui = FakeUI()
    disabled_agent = make_runtime_agent(
        workspace,
        make_config(repository_intelligence=False),
        FakeProvider([]),
    )
    assert _handle_command(disabled_agent, disabled_ui, "/init") == ("handled", None)
    assert "disabled" in disabled_ui.warnings[-1]
    assert _handle_command(disabled_agent, disabled_ui, "/map status") == ("handled", None)
    assert "disabled" in disabled_ui.warnings[-1]
    assert (workspace / ".pico" / "index.json").is_file()


def test_cli_startup_loads_existing_map_with_single_main_request(tmp_path: Path) -> None:
    workspace_base = tmp_path / "cli_base"
    workspace_base.mkdir()
    workspace = make_workspace(workspace_base)
    manager = RepositoryIntelligenceManager(
        workspace, Config(repository_intelligence_max_agents=1), provider=PromptKeyedProvider()
    )
    assert manager.initialize().ok
    home = tmp_path / "home"
    env = base_env(home)
    with mock_server([final_sse("CLI done")]) as mock:
        result = run_pico(
            [
                "--base-url",
                base_url(mock),
                "Fix pico_core/session.py from the CLI",
            ],
            cwd=workspace,
            env=env,
        )
    assert result.returncode == 0, f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    assert "CLI done" in result.stdout
    # Exactly one HTTP request: startup loaded the map without mapping LLM calls.
    assert len(mock.requests) == 1
    body = mock.requests[0]["body"]
    messages = body["messages"]
    assert messages[0]["role"] == "system"
    assert "<!-- section:preamble -->" in messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert messages[1]["content"].startswith('<repository_context source="generated-repository-intelligence"')
    assert "PICO Repository Router" in messages[1]["content"]
    assert "### Module: pico_core (fresh)" in messages[1]["content"]
    assert messages[2] == {
        "role": "user",
        "content": "Fix pico_core/session.py from the CLI",
    }
    assert not any(
        "repository_context" in path.read_text(encoding="utf-8", errors="ignore")
        for path in (home / ".pico" / "sessions").rglob("*.jsonl")
    )
    assert "Traceback" not in result.stderr
