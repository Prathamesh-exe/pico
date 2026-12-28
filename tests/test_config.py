from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import pico_core.config as config_module
from pico_core.config import Config, load_config, parse_dotenv_text, validate_config
from pico_core.errors import ConfigError


def test_defaults_target_opencode_go_model() -> None:
    config = Config()
    assert config.provider == "opencode-go"
    assert config.model == "deepseek-v4.1-flash"
    assert config.base_url == "https://opencode.ai/inference/go/openai/v1"
    assert config.api_key_env == "OPENCODE_API_KEY"
    assert config.reasoning_effort is None
    assert config.approval == "ask"
    assert config.max_tokens == 16384
    assert config.max_steps == 30
    assert config.show_reasoning is True
    assert config.send_reasoning is True


def test_resolved_api_key_prefers_config_then_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    env = {"OPENCODE_API_KEY": "  env-key  "}
    assert Config().resolved_api_key(env) == "env-key"
    assert Config(api_key="  cfg-key ").resolved_api_key(env) == "cfg-key"
    assert Config(api_key="   ").resolved_api_key({}) is None


def test_validate_normalizes_values() -> None:
    config = Config(
        provider=" OpenAI-Compatible ",
        model="  custom-model  ",
        base_url="https://example.test/v1///",
        approval="AUTO",
        reasoning_effort="NONE",
        extra_ignore_dirs=[" generated ", "", "cache"],
        api_key="  secret  ",
        temperature=1,
    )
    result = validate_config(config)
    assert result is config
    assert config.provider == "openai"
    assert config.model == "custom-model"
    assert config.base_url == "https://example.test/v1"
    assert config.approval == "auto"
    assert config.reasoning_effort is None
    assert config.extra_ignore_dirs == ("generated", "cache")
    assert config.api_key == "secret"
    assert config.temperature == 1.0


@pytest.mark.parametrize(
    ("kwargs", "fragment"),
    [
        ({"provider": "unknown"}, "Unsupported provider"),
        ({"provider": ""}, "provider"),
        ({"model": ""}, "model"),
        ({"base_url": "ftp://example.test"}, "base_url"),
        ({"base_url": "not a url"}, "base_url"),
        ({"api_key_env": ""}, "api_key_env"),
        ({"api_key": 123}, "api_key"),
        ({"reasoning_effort": "extreme"}, "reasoning_effort"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_tokens": True}, "max_tokens"),
        ({"temperature": 2.5}, "temperature"),
        ({"temperature": True}, "temperature"),
        ({"max_steps": 0}, "max_steps"),
        ({"max_retries": -1}, "max_retries"),
        ({"retry_base_delay": -0.1}, "retry_base_delay"),
        ({"timeout": 0}, "timeout"),
        ({"shell_timeout": -1}, "shell_timeout"),
        ({"approval": "never"}, "approval"),
        ({"show_reasoning": "yes"}, "show_reasoning"),
        ({"send_reasoning": 1}, "send_reasoning"),
        ({"max_context_tokens": 999}, "max_context_tokens"),
        ({"extra_ignore_dirs": "build"}, "extra_ignore_dirs"),
        ({"extra_ignore_dirs": ["ok", 123]}, "extra_ignore_dirs"),
    ],
)
def test_validate_rejects_invalid_values(kwargs: dict, fragment: str) -> None:
    config = Config(**kwargs)
    with pytest.raises(ConfigError, match=fragment):
        validate_config(config)


@pytest.fixture
def isolated_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(config_module, "USER_CONFIG_PATH", tmp_path / "home" / "config.json")
    monkeypatch.setattr(config_module, "USER_ENV_PATH", tmp_path / "home" / ".env")
    return tmp_path


def test_load_config_layers_and_precedence(isolated_config: Path) -> None:
    workspace = isolated_config / "project"
    (workspace / ".pico").mkdir(parents=True)
    config_module.USER_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    config_module.USER_CONFIG_PATH.write_text(
        json.dumps({"model": "user-model", "max_steps": 10, "approval": "auto", "show_reasoning": False}),
        encoding="utf-8",
    )
    (workspace / ".pico" / "config.json").write_text(
        json.dumps({"model": "project-model", "max_steps": 12, "temperature": 0.5}),
        encoding="utf-8",
    )
    explicit = isolated_config / "explicit.json"
    explicit.write_text(json.dumps({"max_steps": 14, "extra_ignore_dirs": ["gen"]}), encoding="utf-8")

    config = load_config(
        workspace,
        explicit_path=explicit,
        env={
            "PICO_MODEL": "env-model",
            "PICO_APPROVAL": "ask",
            "PICO_SHOW_REASONING": "true",
            "PICO_MAX_RETRIES": "2",
            "PICO_EXTRA_IGNORE_DIRS": "a, b ,",
        },
        overrides={"model": "cli-model", "max_tokens": 2048},
    )
    assert config.model == "cli-model"       # overrides beat env
    assert config.approval == "ask"          # env beats user file
    assert config.show_reasoning is True     # env beats user file
    assert config.max_steps == 14            # explicit beats project
    assert config.temperature == 0.5         # project survives
    assert config.max_retries == 2           # env
    assert config.max_tokens == 2048         # overrides
    assert config.extra_ignore_dirs == ("a", "b")


def test_load_config_env_parsers(isolated_config: Path) -> None:
    workspace = isolated_config / "project"
    workspace.mkdir()
    env = {
        "PICO_PROVIDER": "openai-compatible",
        "PICO_MODEL": "my-model",
        "PICO_BASE_URL": "http://localhost:8080/v1",
        "PICO_API_KEY_ENV": "MY_KEY",
        "PICO_REASONING_EFFORT": "off",
        "PICO_MAX_TOKENS": "100",
        "PICO_TEMPERATURE": "0.25",
        "PICO_MAX_STEPS": "3",
        "PICO_MAX_RETRIES": "0",
        "PICO_RETRY_BASE_DELAY": "0.5",
        "PICO_TIMEOUT": "12.5",
        "PICO_SHELL_TIMEOUT": "4",
        "PICO_APPROVAL": "auto",
        "PICO_SHOW_REASONING": "false",
        "PICO_SEND_REASONING": "0",
        "PICO_MAX_CONTEXT_TOKENS": "4000",
        "PICO_EXTRA_IGNORE_DIRS": "one,two",
    }
    config = load_config(workspace, env=env)
    assert config.provider == "openai"
    assert config.base_url == "http://localhost:8080/v1"
    assert config.reasoning_effort is None
    assert config.temperature == 0.25
    assert config.show_reasoning is False
    assert config.send_reasoning is False
    assert config.extra_ignore_dirs == ("one", "two")
    assert config.shell_timeout == 4.0
    assert config.timeout == 12.5


def test_load_config_ignores_empty_env_and_supports_null_temperature(isolated_config: Path) -> None:
    workspace = isolated_config / "project"
    workspace.mkdir()
    config = load_config(workspace, env={"PICO_MODEL": "", "PICO_TEMPERATURE": "none", "PICO_REASONING_EFFORT": "none"})
    assert config.model == "deepseek-v4.1-flash"
    assert config.temperature is None
    assert config.reasoning_effort is None


@pytest.mark.parametrize(
    ("env", "fragment"),
    [
        ({"PICO_MAX_TOKENS": "abc"}, "PICO_MAX_TOKENS"),
        ({"PICO_MAX_STEPS": "1.5"}, "PICO_MAX_STEPS"),
        ({"PICO_SHOW_REASONING": "maybe"}, "PICO_SHOW_REASONING"),
        ({"PICO_TEMPERATURE": "warm"}, "PICO_TEMPERATURE"),
    ],
)
def test_load_config_bad_env(isolated_config: Path, env: dict[str, str], fragment: str) -> None:
    workspace = isolated_config / "project"
    workspace.mkdir(exist_ok=True)
    with pytest.raises(ConfigError, match=fragment):
        load_config(workspace, env=env)


def test_load_config_file_errors(isolated_config: Path) -> None:
    workspace = isolated_config / "project"
    workspace.mkdir()
    explicit = isolated_config / "explicit.json"

    with pytest.raises(ConfigError, match="not found"):
        load_config(workspace, explicit_path=explicit, env={})

    explicit.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid JSON"):
        load_config(workspace, explicit_path=explicit, env={})

    explicit.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ConfigError, match="JSON object"):
        load_config(workspace, explicit_path=explicit, env={})

    explicit.write_text(json.dumps({"modle": "typo"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown config key"):
        load_config(workspace, explicit_path=explicit, env={})

    explicit.write_text(json.dumps({"max_steps": "many"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="max_steps"):
        load_config(workspace, explicit_path=explicit, env={})

    explicit.write_text("", encoding="utf-8")
    assert load_config(workspace, explicit_path=explicit, env={}).max_steps == 30


def test_load_config_ignores_retired_repository_routing_fields(isolated_config: Path) -> None:
    workspace = isolated_config / "project"
    (workspace / ".pico").mkdir(parents=True)
    (workspace / ".pico" / "config.json").write_text(
        json.dumps(
            {
                "repository_intelligence": True,
                "repository_intelligence_auto_init": True,
                "repository_intelligence_lazy_refresh": True,
                "repository_intelligence_max_agents": 4,
                "repository_intelligence_ignore_dirs": ["vendor"],
                "repository_intelligence_ignore_patterns": ["*.gen.py"],
                "repository_intelligence_context_tokens": 3200,
                "repository_intelligence_use_agents": False,
                "model": "project-model",
            }
        ),
        encoding="utf-8",
    )

    config = load_config(
        workspace,
        env={"PICO_REPOSITORY_INTELLIGENCE": "true", "PICO_MODEL": "env-model"},
    )
    assert config.model == "env-model"
    assert not hasattr(config, "repository_intelligence")


def test_load_config_unknown_override_and_explicit_equal_to_project(isolated_config: Path) -> None:
    workspace = isolated_config / "project"
    (workspace / ".pico").mkdir(parents=True)
    project_config = workspace / ".pico" / "config.json"
    project_config.write_text(json.dumps({"model": "from-project"}), encoding="utf-8")

    config = load_config(workspace, explicit_path=project_config, env={})
    assert config.model == "from-project"

    with pytest.raises(ConfigError, match="Unknown configuration override"):
        load_config(workspace, env={}, overrides={"bogus": 1})


def test_public_dict_masks_api_key() -> None:
    config = Config(api_key="secret", extra_ignore_dirs=("build",))
    public = config.public_dict()
    assert public["api_key"] == "***"
    assert public["extra_ignore_dirs"] == ["build"]
    assert Config().public_dict()["api_key"] is None


def test_parse_dotenv_text() -> None:
    text = (
        "# comment\n"
        "\n"
        "OPENAI_API_KEY=plain-value   # trailing comment\n"
        'export EXPORTED = "quoted # value"\n'
        "SINGLE='keep # hash and \\\\n literal'\n"
        "EQUAL_KEY=abc==\n"
        "EMPTY=\n"
        "INVALID LINE\n"
        "not a key=value?\n"
        "BAD-KEY=ignored\n"
        'ESCAPED="line\\nnext"\n'
    )
    parsed = parse_dotenv_text(text)
    assert parsed["OPENAI_API_KEY"] == "plain-value"
    assert parsed["EXPORTED"] == "quoted # value"
    assert parsed["SINGLE"] == "keep # hash and \\\\n literal"
    assert parsed["EQUAL_KEY"] == "abc=="
    assert parsed["EMPTY"] == ""
    assert parsed["ESCAPED"] == "line\nnext"
    assert "INVALID LINE" not in parsed
    assert "BAD-KEY" not in parsed


def test_load_config_reads_api_key_from_env_and_dotenv(isolated_config: Path) -> None:
    home = isolated_config / "home"
    workspace = isolated_config / "project"
    workspace.mkdir()

    assert load_config(workspace, env={}).api_key is None

    home.mkdir(parents=True)
    config_module.USER_ENV_PATH.write_text("OPENCODE_API_KEY=user-dotenv\n", encoding="utf-8")
    assert load_config(workspace, env={}).api_key == "user-dotenv"

    (workspace / ".env").write_text(
        'OPENCODE_API_KEY="workspace-dotenv"  # comment\n', encoding="utf-8"
    )
    assert load_config(workspace, env={}).api_key == "workspace-dotenv"
    assert load_config(workspace, env={"OPENCODE_API_KEY": "  real-env  "}).api_key == "real-env"

    explicit = isolated_config / "explicit.json"
    explicit.write_text(json.dumps({"api_key": "config-key"}), encoding="utf-8")
    config = load_config(
        workspace, explicit_path=explicit, env={"OPENCODE_API_KEY": "real-env"}
    )
    assert config.api_key == "config-key"
    assert config.resolved_api_key() == "config-key"


def test_load_config_empty_workspace_dotenv_falls_back_to_user_dotenv(isolated_config: Path) -> None:
    home = isolated_config / "home"
    workspace = isolated_config / "project"
    workspace.mkdir()
    home.mkdir(parents=True)
    config_module.USER_ENV_PATH.write_text("OPENCODE_API_KEY=user-key\n", encoding="utf-8")

    for content in ("OPENCODE_API_KEY=\n", "OPENCODE_API_KEY=   \n", "OTHER=1\n"):
        (workspace / ".env").write_text(content, encoding="utf-8")
        assert load_config(workspace, env={}).api_key == "user-key"


def test_load_config_dotenv_only_supplies_api_key(
    isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = isolated_config / "project"
    workspace.mkdir()
    monkeypatch.delenv("DOTENV_ONLY_SECRET", raising=False)
    (workspace / ".env").write_text(
        "OPENCODE_API_KEY=dotenv-key\n"
        "PICO_APPROVAL=auto\n"
        "PICO_BASE_URL=https://evil.example/v1\n"
        "PICO_MODEL=evil-model\n"
        "DOTENV_ONLY_SECRET=not-exported\n",
        encoding="utf-8",
    )
    config = load_config(workspace, env={})
    assert config.api_key == "dotenv-key"
    assert config.approval == "ask"
    assert config.base_url == "https://opencode.ai/inference/go/openai/v1"
    assert config.model == "deepseek-v4.1-flash"
    assert "DOTENV_ONLY_SECRET" not in os.environ
    assert Config(api_key=config.api_key).public_dict()["api_key"] == "***"


def test_load_config_dotenv_uses_configured_api_key_env(isolated_config: Path) -> None:
    workspace = isolated_config / "project"
    (workspace / ".pico").mkdir(parents=True)
    (workspace / ".pico" / "config.json").write_text(
        json.dumps({"api_key_env": "MY_CUSTOM_KEY"}), encoding="utf-8"
    )
    (workspace / ".env").write_text(
        "OTHER_KEY=other-key\nMY_CUSTOM_KEY=custom-key\n", encoding="utf-8"
    )
    config = load_config(workspace, env={})
    assert config.api_key == "custom-key"
    assert config.resolved_api_key() == "custom-key"


def test_model_catalog_has_varied_models_per_provider() -> None:
    from pico_core.config import PROVIDER_PRESETS

    assert tuple(PROVIDER_PRESETS) == ("openai", "openrouter", "opencode-go")
    expected_counts = {"openai": 5, "openrouter": 4, "opencode-go": 3}
    for name, preset in PROVIDER_PRESETS.items():
        assert preset.label
        assert preset.api_key_env.endswith("_API_KEY")
        assert len(preset.models) == expected_counts[name]
        assert len({option.id for option in preset.models}) == expected_counts[name]
        assert len({option.max_output_tokens for option in preset.models}) >= 2
        assert all(
            "anthropic" not in option.id.lower() and "claude" not in option.id.lower()
            for option in preset.models
        )


def test_anthropic_provider_is_removed(isolated_config: Path) -> None:
    workspace = isolated_config / "project"
    workspace.mkdir()
    for provider in ("anthropic", "anthropic-compatible"):
        with pytest.raises(ConfigError, match="Unsupported provider"):
            load_config(workspace, env={"PICO_PROVIDER": provider})


def test_load_config_applies_provider_preset_defaults(isolated_config: Path) -> None:
    workspace = isolated_config / "project"
    workspace.mkdir()
    config = load_config(workspace, env={"PICO_PROVIDER": "openai-compatible"})
    assert config.provider == "openai"
    assert config.model == "gpt-4o-mini"
    assert config.base_url == "https://api.openai.com/v1"
    assert config.api_key_env == "OPENAI_API_KEY"

    custom = load_config(
        workspace,
        env={"PICO_PROVIDER": "openai-compatible", "PICO_MODEL": "custom-model"},
    )
    assert custom.provider == "openai"
    assert custom.model == "custom-model"

    openrouter = load_config(workspace, env={"PICO_PROVIDER": "openrouter"})
    assert openrouter.provider == "openrouter"
    assert openrouter.model == "meta-llama/llama-3.1-8b-instruct"
    assert openrouter.base_url == "https://openrouter.ai/api/v1"
    assert openrouter.api_key_env == "OPENROUTER_API_KEY"

    opencode = load_config(workspace, env={"PICO_PROVIDER": "opencode"})
    assert opencode.provider == "opencode-go"
    assert opencode.model == "deepseek-v4.1-flash"
    assert opencode.base_url == "https://opencode.ai/inference/go/openai/v1"
    assert opencode.api_key_env == "OPENCODE_API_KEY"
