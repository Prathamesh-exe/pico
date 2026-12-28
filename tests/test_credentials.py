"""Offline tests for provider credentials, auth CLI, and ModelRuntime auth."""

from __future__ import annotations

import json
import logging
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

import pico as pico_cli
import pico_core.config as config_module
from pico_core.agent import Agent
from pico_core.config import Config, load_config
from pico_core.credentials import (
    CredentialStoreError,
    get_stored_provider_key,
    read_auth_data,
    remove_provider_key,
    resolve_config_credential,
    store_provider_key,
    stored_provider_keys,
    stored_provider_names,
)
from pico_core.errors import LLMError
from pico_core.permissions import AutoApprover, PermissionManager
from pico_core.providers.runtime import ModelRuntime
from pico_core.sessions.manager import SessionManager
from pico_core.tools import build_default_registry
from tests.helpers import FakeUI

SSE_HEADERS = {"content-type": "text/event-stream; charset=utf-8"}


def _sse_ok(text: str = "hello") -> httpx.Response:
    events = [
        {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    body += "data: [DONE]\n\n"
    return httpx.Response(200, headers=SSE_HEADERS, content=body.encode("utf-8"))


@pytest.fixture
def isolated_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setattr(config_module, "USER_CONFIG_PATH", tmp_path / "home" / "config.json")
    monkeypatch.setattr(config_module, "USER_ENV_PATH", tmp_path / "home" / ".env")
    return tmp_path


def _workspace(tmp_path: Path, name: str = "workspace") -> Path:
    workspace = tmp_path / name
    workspace.mkdir(parents=True, exist_ok=True)
    return workspace


# ---------------------------------------------------------------- storage/resolution


def test_store_multiple_providers_preserves_entries_and_telemetry(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    (workspace / ".pico").mkdir()
    (workspace / ".pico" / "auth.json").write_text(
        json.dumps(
            {
                "telemetry": {
                    "langfuse": {
                        "public_key": "pk-test",
                        "secret_key": "sk-lf-telemetry-secret",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    (workspace / ".gitignore").write_text("node_modules/\n.env", encoding="utf-8")

    store_provider_key(workspace, "openrouter", "sk-or-one")
    store_provider_key(workspace, "openai", "sk-openai-two")

    data = read_auth_data(workspace)
    assert data["openrouter"] == {"type": "api_key", "key": "sk-or-one"}
    assert data["openai"] == {"type": "api_key", "key": "sk-openai-two"}
    assert data["telemetry"]["langfuse"]["public_key"] == "pk-test"
    assert stored_provider_names(workspace) == ["openai", "openrouter"]
    assert get_stored_provider_key(workspace, "openrouter") == "sk-or-one"
    assert stored_provider_keys(workspace) == ("sk-or-one", "sk-openai-two")

    gitignore = (workspace / ".gitignore").read_text(encoding="utf-8")
    assert gitignore == "node_modules/\n.env\n.pico/auth.json\n"

    # Updating one provider preserves the others and does not duplicate gitignore.
    store_provider_key(workspace, "openrouter", "sk-or-updated")
    assert read_auth_data(workspace)["openai"]["key"] == "sk-openai-two"
    assert (workspace / ".gitignore").read_text(encoding="utf-8").count(".pico/auth.json") == 1

    assert remove_provider_key(workspace, "openrouter") is True
    remaining = read_auth_data(workspace)
    assert "openrouter" not in remaining and remaining["openai"]["key"] == "sk-openai-two"
    assert "telemetry" in remaining
    assert remove_provider_key(workspace, "missing") is False


def test_existing_gitignore_is_preserved_and_idempotent(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    existing = "# keep me\nbuild/\n"
    (workspace / ".gitignore").write_text(existing, encoding="utf-8")
    store_provider_key(workspace, "openrouter", "key-1")
    content = (workspace / ".gitignore").read_text(encoding="utf-8")
    assert content == existing + ".pico/auth.json\n"
    store_provider_key(workspace, "openai", "key-2")
    assert (workspace / ".gitignore").read_text(encoding="utf-8") == content

    already = _workspace(tmp_path, "already")
    (already / ".gitignore").write_text("dist/\n.pico/auth.json\n", encoding="utf-8")
    before = (already / ".gitignore").read_bytes()
    store_provider_key(already, "openai", "key-3")
    assert (already / ".gitignore").read_bytes() == before


def test_store_rejects_empty_keys_and_reserved_names(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    with pytest.raises(CredentialStoreError, match="empty"):
        store_provider_key(workspace, "openrouter", "   ")
    with pytest.raises(CredentialStoreError, match="reserved"):
        store_provider_key(workspace, "telemetry", "not-allowed")
    assert not (workspace / ".pico" / "auth.json").exists()


def test_env_precedence_over_dotenv_and_auth_file(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    store_provider_key(workspace, "openrouter", "stored-key")
    config = Config(
        provider="openrouter",
        model="meta-llama/llama-3.1-8b-instruct",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        api_key=None,
    )
    stored = resolve_config_credential(config, workspace, env={})
    assert (stored.api_key, stored.source) == ("stored-key", "auth_file")

    env_result = resolve_config_credential(
        config, workspace, env={"OPENROUTER_API_KEY": "env-key"}
    )
    assert (env_result.api_key, env_result.source) == ("env-key", "env")

    (workspace / ".env").write_text("OPENROUTER_API_KEY=dotenv-key\n", encoding="utf-8")
    dotenv_result = resolve_config_credential(config, workspace, env={})
    assert (dotenv_result.api_key, dotenv_result.source) == ("dotenv-key", "dotenv")
    assert (
        resolve_config_credential(
            config, workspace, env={"OPENROUTER_API_KEY": "env-key"}
        ).api_key
        == "env-key"
    )


def test_load_config_runtime_prefers_env_then_auth_and_ignores_stale_loaded_key(
    tmp_path: Path, isolated_config: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _workspace(tmp_path)
    (workspace / ".pico").mkdir(exist_ok=True)
    (workspace / ".pico" / "config.json").write_text(
        json.dumps({"provider": "openrouter"}), encoding="utf-8"
    )
    store_provider_key(workspace, "openrouter", "stored-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    loaded_with_env = load_config(workspace, env={"OPENROUTER_API_KEY": "env-key"})
    assert loaded_with_env.api_key == "env-key"  # legacy config field
    assert getattr(loaded_with_env, "_api_key_explicit") is False

    from_env = ModelRuntime(
        loaded_with_env, workspace, env={"OPENROUTER_API_KEY": "env-key"}
    ).prepare_request_options()
    assert (from_env.api_key, from_env.credential_source) == ("env-key", "env")

    # Removing the environment key later must not reuse a stale config.api_key.
    from_auth = ModelRuntime(loaded_with_env, workspace, env={}).prepare_request_options()
    assert (from_auth.api_key, from_auth.credential_source) == ("stored-key", "auth_file")


def test_explicit_inline_key_still_works_with_model_runtime(
    tmp_path: Path, isolated_config: Path
) -> None:
    workspace = _workspace(tmp_path)
    (workspace / ".pico").mkdir(exist_ok=True)
    (workspace / ".pico" / "config.json").write_text(
        json.dumps({"provider": "openrouter", "api_key": "inline-key"}), encoding="utf-8"
    )
    config = load_config(workspace, env={"OPENROUTER_API_KEY": "env-key"})
    options = ModelRuntime(config, workspace, env={"OPENROUTER_API_KEY": "env-key"}).prepare_request_options()
    assert (options.api_key, options.credential_source) == ("inline-key", "explicit_config")
    assert "inline-key" not in repr(options)


def test_missing_credentials_and_malformed_auth_file_are_non_secret(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    config = Config(
        provider="openrouter",
        model="meta-llama/llama-3.1-8b-instruct",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        api_key=None,
    )
    runtime = ModelRuntime(config, workspace, env={})
    with pytest.raises(LLMError) as missing:
        runtime.prepare_request_options()
    message = str(missing.value)
    assert "OpenRouter API key is not configured." in message
    assert "Set OPENROUTER_API_KEY or run:" in message
    assert "pico auth set openrouter" in message
    assert missing.value.hint and "pico auth set openrouter" in missing.value.hint
    with pytest.raises(LLMError):
        runtime.stream_chat([{"role": "user", "content": "hi"}], [])

    auth = workspace / ".pico" / "auth.json"
    auth.parent.mkdir(exist_ok=True)
    malformed = '{"openrouter": {"type": "api_key", "key": "sk-secret-malformed"'
    auth.write_text(malformed, encoding="utf-8")
    before = auth.read_text(encoding="utf-8")

    with pytest.raises(CredentialStoreError) as read_error:
        resolve_config_credential(config, workspace, env={})
    assert "sk-secret-malformed" not in str(read_error.value)
    with pytest.raises(CredentialStoreError):
        store_provider_key(workspace, "openai", "new-key")
    assert auth.read_text(encoding="utf-8") == before
    with pytest.raises(LLMError) as runtime_error:
        runtime.prepare_request_options()
    assert "sk-secret-malformed" not in str(runtime_error.value)

    bad_path = _workspace(tmp_path, "directory-auth")
    (bad_path / ".pico" / "auth.json").mkdir(parents=True)
    with pytest.raises(CredentialStoreError, match="regular file"):
        read_auth_data(bad_path)


def test_atomic_write_failure_preserves_existing_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = _workspace(tmp_path)
    store_provider_key(workspace, "openai", "existing-key")
    auth = workspace / ".pico" / "auth.json"
    before = auth.read_text(encoding="utf-8")

    def fail_replace(src: Any, dst: Any) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr("pico_core.credentials.os.replace", fail_replace)
    with pytest.raises(CredentialStoreError, match="Could not write"):
        store_provider_key(workspace, "openrouter", "new-key")
    assert auth.read_text(encoding="utf-8") == before
    assert not list((workspace / ".pico").glob(".auth.json.tmp-*"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits only")
def test_posix_permissions_are_restrictive_from_creation(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    store_provider_key(workspace, "openrouter", "key")
    auth = workspace / ".pico" / "auth.json"
    assert stat.S_IMODE((workspace / ".pico").stat().st_mode) == 0o700
    assert stat.S_IMODE(auth.stat().st_mode) == 0o600
    os.chmod(auth, 0o644)
    store_provider_key(workspace, "openai", "second")
    assert stat.S_IMODE(auth.stat().st_mode) == 0o600


# ---------------------------------------------------------------- config/runtime


def test_custom_provider_config_env_reference_headers_and_builtin_inheritance(
    tmp_path: Path, isolated_config: Path
) -> None:
    workspace = _workspace(tmp_path)
    (workspace / ".pico").mkdir()
    (workspace / ".pico" / "config.json").write_text(
        json.dumps(
            {
                "provider": "myapi",
                "providers": {
                    "myapi": {
                        "label": "My API",
                        "baseUrl": "https://api.example.test/v1",
                        "apiKey": "${MYAPI_KEY}",
                        "headers": {"X-Tenant": "acme", "Authorization": "Token custom"},
                        "models": [
                            {
                                "id": "m1",
                                "name": "Model One",
                                "contextWindow": 32000,
                                "maxOutputTokens": 4096,
                            }
                        ],
                        "defaultModel": "m1",
                    },
                    "openrouter": {"apiKey": "${OPENROUTER_API_KEY}"},
                },
            }
        ),
        encoding="utf-8",
    )
    config = load_config(workspace, env={"MYAPI_KEY": "myapi-secret"})
    assert config.provider == "myapi"
    assert config.model == "m1"
    assert config.base_url == "https://api.example.test/v1"
    assert config.api_key_env == "MYAPI_KEY"
    assert config.providers["openrouter"].models  # inherited built-in models
    assert config.providers["openrouter"].base_url == "https://openrouter.ai/api/v1"
    assert "myapi-secret" not in json.dumps(config.public_dict())
    assert "myapi-secret" not in repr(config)

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _sse_ok("custom-ok")

    runtime = ModelRuntime(
        config,
        workspace,
        transport=httpx.MockTransport(handler),
        env={"MYAPI_KEY": "myapi-secret"},
    )
    response = runtime.stream_chat([{"role": "user", "content": "hi"}], [])
    assert response.content == "custom-ok"
    assert seen[0].headers["authorization"] == "Token custom"
    assert seen[0].headers["x-tenant"] == "acme"
    assert str(seen[0].url) == "https://api.example.test/v1/chat/completions"
    options = runtime.prepare_request_options()
    assert options.api_key == "myapi-secret"
    assert "myapi-secret" not in repr(options)


def test_keyless_custom_provider_and_header_env_expansion(tmp_path: Path, isolated_config: Path) -> None:
    workspace = _workspace(tmp_path)
    (workspace / ".pico").mkdir()
    (workspace / ".pico" / "config.json").write_text(
        json.dumps(
            {
                "provider": "local",
                "providers": {
                    "local": {
                        "baseUrl": "http://127.0.0.1:1234/v1",
                        "headers": {"X-Org": "${LOCAL_ORG}"},
                        "models": ["local-model"],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    config = load_config(workspace, env={})
    assert config.providers["local"].requires_api_key is False
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _sse_ok()

    runtime = ModelRuntime(
        config,
        workspace,
        transport=httpx.MockTransport(handler),
        env={"LOCAL_ORG": "org-123"},
    )
    options = runtime.prepare_request_options()
    assert options.api_key is None and options.requires_auth is False
    runtime.stream_chat([{"role": "user", "content": "hi"}], [])
    assert "authorization" not in seen[0].headers
    assert seen[0].headers["x-org"] == "org-123"


def test_model_runtime_adapter_options_and_headers_env_then_auth(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    store_provider_key(workspace, "openrouter", "stored-secret")
    config = Config(
        provider="openrouter",
        model="meta-llama/llama-3.1-8b-instruct",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        api_key=None,
        retry_base_delay=0.0,
    )
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _sse_ok("ok")

    runtime = ModelRuntime(
        config,
        workspace,
        transport=httpx.MockTransport(handler),
        env={"OPENROUTER_API_KEY": "env-secret"},
    )
    options = runtime.prepare_request_options()
    assert (options.api_key, options.credential_source) == ("env-secret", "env")
    assert "env-secret" not in repr(options)
    request = runtime.build_request(
        [{"role": "user", "content": "hi"}], "system", []
    )
    assert request.options is not None
    assert request.options.api_key == "env-secret"
    runtime.stream_chat(request.messages, request.tools)
    assert seen[0].headers["authorization"] == "Bearer env-secret"
    assert "env-secret" not in json.dumps(seen[0].content.decode("utf-8"))

    auth_runtime = ModelRuntime(
        config,
        workspace,
        transport=httpx.MockTransport(handler),
        env={},
    )
    auth_request = auth_runtime.build_request(
        [{"role": "user", "content": "hi"}], "system", []
    )
    assert auth_request.options is not None and auth_request.options.api_key == "stored-secret"
    auth_runtime.stream_chat(auth_request.messages, auth_request.tools)
    assert seen[1].headers["authorization"] == "Bearer stored-secret"


def test_secret_never_enters_session_history_or_model_context(
    tmp_path: Path,
    isolated_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    workspace = _workspace(tmp_path)
    (workspace / ".pico").mkdir()
    (workspace / ".pico" / "config.json").write_text(
        json.dumps({"provider": "openai", "model": "gpt-4o-mini"}), encoding="utf-8"
    )
    secret = "sk-stored-session-secret-12345"
    store_provider_key(workspace, "openai", secret)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = load_config(workspace, env={})
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _sse_ok("Hello from model.")

    runtime = ModelRuntime(
        config,
        workspace,
        transport=httpx.MockTransport(handler),
        env={},
    )
    base_dir = tmp_path / "sessions"
    manager = SessionManager.create(
        workspace,
        base_dir=base_dir,
        metadata={"provider": config.provider, "model": config.model},
    )
    ui = FakeUI()
    agent = Agent(
        config=config,
        workspace=workspace,
        provider=runtime,
        tools=build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=ui,
        session_manager=manager,
    )
    with caplog.at_level(logging.DEBUG):
        result = agent.run_turn("Hello")
    assert result.stop_reason == "complete"
    assert result.content == "Hello from model."
    assert len(seen) == 1
    assert seen[0].headers["authorization"] == f"Bearer {secret}"
    assert secret not in seen[0].content.decode("utf-8")
    assert secret not in json.dumps(agent.context.history)
    assert secret not in json.dumps(ui.events)
    for session_file in base_dir.rglob("*.jsonl"):
        assert secret not in session_file.read_text(encoding="utf-8")
    assert secret not in caplog.text


# ---------------------------------------------------------------- auth CLI


def test_cli_auth_set_list_status_remove(
    tmp_path: Path,
    isolated_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _workspace(tmp_path)
    for name in (
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "OPENCODE_API_KEY",
        "PICO_PROVIDER",
        "PICO_API_KEY_ENV",
    ):
        monkeypatch.delenv(name, raising=False)
    secret = "sk-cli-secret-value"
    prompts: list[str] = []

    def fake_getpass(prompt: str) -> str:
        prompts.append(prompt)
        return secret

    monkeypatch.setattr(pico_cli.getpass, "getpass", fake_getpass)
    rc = pico_cli.main(["-C", str(workspace), "auth", "set", "openrouter"])
    output = capsys.readouterr()
    assert rc == 0
    assert secret not in output.out + output.err
    assert "Saved credential for openrouter in .pico/auth.json." in output.out
    assert "openrouter" in prompts[0]
    assert read_auth_data(workspace)["openrouter"]["key"] == secret

    rc = pico_cli.main(["-C", str(workspace), "auth", "list"])
    output = capsys.readouterr()
    assert rc == 0
    assert "openrouter" in output.out and "configured (.pico/auth.json)" in output.out
    assert secret not in output.out + output.err

    rc = pico_cli.main(
        ["-C", str(workspace), "--provider", "openrouter", "auth", "status"]
    )
    output = capsys.readouterr()
    assert rc == 0
    assert "OpenRouter (openrouter) credential is configured (.pico/auth.json)." in output.out
    assert secret not in output.out + output.err

    rc = pico_cli.main(["-C", str(workspace), "auth", "status"])
    output = capsys.readouterr()
    assert rc == 1
    assert "OpenCode Go API key is not configured." in output.out
    assert "pico auth set opencode-go" in output.out
    assert secret not in output.out + output.err

    rc = pico_cli.main(["-C", str(workspace), "auth", "remove", "openrouter"])
    output = capsys.readouterr()
    assert rc == 0 and "Removed stored credential for openrouter." in output.out
    assert "openrouter" not in read_auth_data(workspace)
    rc = pico_cli.main(["-C", str(workspace), "auth", "list"])
    output = capsys.readouterr()
    assert rc == 0 and "No provider credentials configured." in output.out


def test_cli_auth_set_validation_and_no_key_arguments(
    tmp_path: Path,
    isolated_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _workspace(tmp_path)
    secret = "sk-secret-passed-as-argument"
    rc = pico_cli.main(
        ["-C", str(workspace), "auth", "set", "openrouter", secret]
    )
    output = capsys.readouterr()
    assert rc == 2
    assert secret not in output.out + output.err
    assert "Usage: pico auth set <provider>" in output.out
    assert not (workspace / ".pico" / "auth.json").exists()

    rc = pico_cli.main(
        ["-C", str(workspace), "--api-key", secret, "auth", "status"]
    )
    output = capsys.readouterr()
    assert rc == 2
    assert secret not in output.out + output.err
    assert "not accepted as command-line arguments" in output.out

    monkeypatch.setattr(pico_cli.getpass, "getpass", lambda _prompt: "   ")
    rc = pico_cli.main(["-C", str(workspace), "auth", "set", "openrouter"])
    output = capsys.readouterr()
    assert rc == 2 and "API key cannot be empty." in output.out
    assert not (workspace / ".pico" / "auth.json").exists()

    monkeypatch.setattr(pico_cli.getpass, "getpass", lambda _prompt: (_ for _ in ()).throw(EOFError()))
    rc = pico_cli.main(["-C", str(workspace), "auth", "set", "openrouter"])
    output = capsys.readouterr()
    assert rc == 130 and "Cancelled." in output.out

    rc = pico_cli.main(["-C", str(workspace), "auth", "bogus"])
    output = capsys.readouterr()
    assert rc == 2 and "Usage: pico auth set" in output.out


def test_cli_auth_set_reads_piped_non_tty_input_without_echo(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    secret = "sk-piped-non-tty-secret"
    repo_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [
            sys.executable,
            str(repo_root / "pico.py"),
            "-C",
            str(workspace),
            "auth",
            "set",
            "openrouter",
        ],
        input=secret + "\n",
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    assert secret not in result.stdout + result.stderr
    assert read_auth_data(workspace)["openrouter"]["key"] == secret
    assert ".pico/auth.json" in (workspace / ".gitignore").read_text(encoding="utf-8")


def test_cli_auth_handles_malformed_file_without_leaking_secret(
    tmp_path: Path,
    isolated_config: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workspace = _workspace(tmp_path)
    auth = workspace / ".pico" / "auth.json"
    auth.parent.mkdir()
    secret = "sk-secret-malformed-cli"
    auth.write_text('{"openrouter": {"key": "' + secret, encoding="utf-8")
    before = auth.read_text(encoding="utf-8")
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)

    for args in (
        ["-C", str(workspace), "auth", "list"],
        ["-C", str(workspace), "auth", "status", "openrouter"],
        ["-C", str(workspace), "auth", "remove", "openrouter"],
    ):
        rc = pico_cli.main(args)
        output = capsys.readouterr()
        assert rc == 1
        assert secret not in output.out + output.err
        assert "Invalid JSON" in output.out + output.err
        assert "Traceback" not in output.out + output.err

    assert auth.read_text(encoding="utf-8") == before

    rc = pico_cli.main(["-C", str(workspace), "--provider", "openrouter", "hello"])
    output = capsys.readouterr()
    assert rc == 2
    assert secret not in output.out + output.err
    assert "Could not read stored credentials" in output.out + output.err


def test_cli_auth_json_enables_request_and_missing_key_message(
    tmp_path: Path,
) -> None:
    from tests.test_e2e import base_env, base_url, final_sse, mock_server, run_pico

    workspace = _workspace(tmp_path)
    home = tmp_path / "home"
    missing = run_pico(
        ["--provider", "openrouter", "say hi"],
        cwd=workspace,
        env=base_env(home, key=None),
    )
    assert missing.returncode == 2
    assert "OpenRouter API key is not configured." in missing.stdout
    assert "Set OPENROUTER_API_KEY or run:" in missing.stdout
    assert "pico auth set openrouter" in missing.stdout
    assert "Traceback" not in missing.stderr

    secret = "sk-stored-opencode-e2e-secret"
    (workspace / ".pico").mkdir()
    (workspace / ".pico" / "auth.json").write_text(
        json.dumps({"opencode-go": {"type": "api_key", "key": secret}}),
        encoding="utf-8",
    )
    with mock_server([final_sse("Used stored credential.")]) as mock:
        result = run_pico(
            ["--base-url", base_url(mock), "say hi"],
            cwd=workspace,
            env=base_env(home, key=None),
        )
        assert result.returncode == 0, f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        assert "Used stored credential." in result.stdout
        assert secret not in result.stdout and secret not in result.stderr
        assert len(mock.requests) == 1
        assert mock.requests[0]["headers"]["authorization"] == f"Bearer {secret}"
        assert secret not in json.dumps(mock.requests[0]["body"])
    for path in home.rglob("*"):
        if path.is_file():
            assert secret not in path.read_text(encoding="utf-8", errors="ignore")
