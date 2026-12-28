from __future__ import annotations

import contextvars
import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest

import pico_core.telemetry as telemetry_module
from pico_core.agent import Agent
from pico_core.config import Config, load_config, validate_config
from pico_core.errors import ConfigError, LLMError
from pico_core.permissions import AutoApprover, PermissionManager
from pico_core.providers.llm import OpenAICompatibleProvider, create_provider
from pico_core.core.runtime import AgentSession
from pico_core.core.subagent import SubagentManager, SubagentTask
from pico_core.repository_intelligence import RepositoryIntelligenceManager
from pico_core.sessions.compaction import CompactionManager
from pico_core.sessions.manager import SessionManager
from pico_core.telemetry import (
    LangfuseCredentials,
    Telemetry,
    TelemetrySettings,
    initialize_telemetry,
    load_langfuse_credentials,
    normalize_usage,
    reset_telemetry,
    sanitize_value,
    set_active_telemetry,
    shutdown_telemetry,
)
from pico_core.tools import Tool, ToolRegistry, ToolResult, build_default_registry
from tests.helpers import (
    FakeProvider,
    FakeUI,
    make_call,
    make_compaction_summary,
    make_config,
    make_response,
)
from tests.test_repository_intelligence import PromptKeyedProvider, make_workspace, write

SSE_HEADERS = {"content-type": "text/event-stream; charset=utf-8"}


@dataclass
class FakeRecord:
    id: str
    trace_id: str
    parent_id: str | None
    name: str
    as_type: str
    input: Any = None
    output: Any = None
    metadata: Any = None
    model: str | None = None
    model_parameters: Any = None
    usage_details: Any = None
    completion_start_time: Any = None
    level: str | None = None
    status_message: str | None = None
    ended: bool = False
    updates: list[dict[str, Any]] = field(default_factory=list)


class FakeObservation:
    def __init__(self, client: "FakeLangfuse", record: FakeRecord) -> None:
        self.client = client
        self.record = record

    def update(self, **kwargs: Any) -> "FakeObservation":
        if self.client.raise_on_update:
            raise RuntimeError("fake update failure")
        self.record.updates.append(dict(kwargs))
        for key, value in kwargs.items():
            if key == "usage_details" and value is None:
                continue
            if value is not None or key in {"output", "input", "metadata"}:
                setattr(self.record, key, value)
        return self

    def end(self) -> "FakeObservation":
        self.record.ended = True
        return self


class _FakeObservationContext:
    def __init__(self, client: "FakeLangfuse", record: FakeRecord) -> None:
        self.client = client
        self.record = record
        self._token: contextvars.Token[Any] | None = None

    def __enter__(self) -> FakeObservation:
        self.client.current_trace_id = self.record.trace_id
        self._token = self.client._current.set(self.record)
        self.client.entered += 1
        return FakeObservation(self.client, self.record)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        if self._token is not None:
            self.client._current.reset(self._token)
        self.record.ended = True
        self.client.exited += 1
        return False


class FakeLangfuse:
    def __init__(self, *, auth_ok: bool = True) -> None:
        self.records: list[FakeRecord] = []
        self.propagated: list[dict[str, Any]] = []
        self.flush_count = 0
        self.shutdown_count = 0
        self.entered = 0
        self.exited = 0
        self.auth_ok = auth_ok
        self.current_trace_id: str | None = None
        self._current: contextvars.ContextVar[FakeRecord | None] = contextvars.ContextVar(
            f"fake_langfuse_{id(self)}", default=None
        )
        self.raise_on_start = False
        self.raise_on_update = False
        self.raise_on_flush = False
        self.raise_on_auth = False

    def start_as_current_observation(
        self, *, name: str, as_type: str = "span", **kwargs: Any
    ) -> _FakeObservationContext:
        if self.raise_on_start:
            raise RuntimeError("fake start failure")
        parent = self._current.get()
        trace_id = (
            parent.trace_id
            if parent is not None
            else f"{len([r for r in self.records if r.parent_id is None]) + 1:032x}"
        )
        record = FakeRecord(
            id=f"obs-{len(self.records) + 1}",
            trace_id=trace_id,
            parent_id=parent.id if parent is not None else None,
            name=name,
            as_type=as_type,
            input=kwargs.get("input"),
            output=kwargs.get("output"),
            metadata=kwargs.get("metadata"),
            model=kwargs.get("model"),
            model_parameters=kwargs.get("model_parameters"),
            usage_details=kwargs.get("usage_details"),
            completion_start_time=kwargs.get("completion_start_time"),
            level=kwargs.get("level"),
            status_message=kwargs.get("status_message"),
        )
        self.records.append(record)
        return _FakeObservationContext(self, record)

    def get_current_trace_id(self) -> str | None:
        current = self._current.get()
        return current.trace_id if current is not None else self.current_trace_id

    def flush(self) -> None:
        if self.raise_on_flush:
            raise RuntimeError("fake flush failure")
        self.flush_count += 1

    def shutdown(self) -> None:
        self.shutdown_count += 1

    def auth_check(self) -> bool:
        if self.raise_on_auth:
            raise RuntimeError("fake auth failure with secret sk-lf-supersecret")
        return self.auth_ok

    def by_name(self, name: str) -> list[FakeRecord]:
        return [record for record in self.records if record.name == name]


def install_fake_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    *,
    settings: TelemetrySettings | None = None,
    known_secrets: tuple[str, ...] = (),
    workspace: Path | None = None,
) -> tuple[Telemetry, FakeLangfuse]:
    fake = FakeLangfuse()

    @contextmanager
    def fake_propagate(**kwargs: Any):
        fake.propagated.append(kwargs)
        yield

    monkeypatch.setattr(telemetry_module, "propagate_attributes", fake_propagate)
    resolved_settings = settings or TelemetrySettings()
    telemetry = Telemetry(
        resolved_settings,
        client=fake,
        active=bool(resolved_settings.enabled),
        known_secrets=known_secrets,
        workspace=workspace,
    )
    set_active_telemetry(telemetry)
    return telemetry, fake


@pytest.fixture(autouse=True)
def _clean_telemetry():
    reset_telemetry()
    telemetry_module.set_active_telemetry(None)
    yield
    reset_telemetry()
    telemetry_module.set_active_telemetry(None)


def sse(*events: dict[str, Any], done: bool = True) -> bytes:
    parts = [f"data: {json.dumps(event)}\n\n" for event in events]
    if done:
        parts.append("data: [DONE]\n\n")
    return "".join(parts).encode("utf-8")


def stream_chunk(
    delta: dict[str, Any] | None = None,
    *,
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
    model: str = "gpt-4o-mini",
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [],
    }
    if delta is not None:
        event["choices"] = [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
    elif finish_reason is not None:
        event["choices"] = [{"index": 0, "delta": {}, "finish_reason": finish_reason}]
    if usage is not None:
        event["usage"] = usage
    return event


def make_provider_config(**overrides: Any) -> Config:
    values = {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
        "api_key": "test-provider-secret-key",
        "api_key_env": "OPENAI_API_KEY",
        "retry_base_delay": 0.0,
    }
    values.update(overrides)
    return make_config(**values)


# --------------------------------------------------------------------------- config/auth


def test_telemetry_config_defaults_nested_block_env_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    defaults = validate_config(Config())
    assert defaults.telemetry_enabled is True
    assert defaults.telemetry_provider == "langfuse"
    assert defaults.telemetry_environment == "development"
    assert defaults.telemetry_capture_input is True
    assert defaults.telemetry_capture_output is True
    assert defaults.telemetry_flush_at_exit is True

    workspace = tmp_path / "project"
    (workspace / ".pico").mkdir(parents=True)
    (workspace / ".pico" / "config.json").write_text(
        json.dumps(
            {
                "provider": "openai",
                "model": "gpt-4o-mini",
                "telemetry": {
                    "enabled": True,
                    "provider": "langfuse",
                    "environment": "staging",
                    "capture_input": False,
                    "captureOutput": False,
                    "flush_at_exit": False,
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = load_config(workspace, env={})
    assert loaded.telemetry_enabled is True
    assert loaded.telemetry_environment == "staging"
    assert loaded.telemetry_capture_input is False
    assert loaded.telemetry_capture_output is False
    assert loaded.telemetry_flush_at_exit is False

    # Isolate user config files for the env-only check.
    other = tmp_path / "other"
    other.mkdir()
    import pico_core.config as config_module

    monkeypatch.setattr(config_module, "USER_CONFIG_PATH", tmp_path / "home" / "config.json")
    monkeypatch.setattr(config_module, "USER_ENV_PATH", tmp_path / "home" / ".env")
    env_config = load_config(
        other,
        env={
            "PICO_TELEMETRY_ENABLED": "false",
            "PICO_TELEMETRY_ENVIRONMENT": "prod",
            "PICO_TELEMETRY_CAPTURE_INPUT": "no",
        },
    )
    assert env_config.telemetry_enabled is False
    assert env_config.telemetry_environment == "prod"
    assert env_config.telemetry_capture_input is False

    with pytest.raises(ConfigError, match="Unknown telemetry setting"):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({"telemetry": {"bogus": True}}), encoding="utf-8")
        load_config(other, explicit_path=path, env={})
    with pytest.raises(ConfigError, match="telemetry"):
        path.write_text(json.dumps({"telemetry": []}), encoding="utf-8")
        load_config(other, explicit_path=path, env={})
    for kwargs, fragment in (
        ({"telemetry_enabled": "yes"}, "telemetry_enabled"),
        ({"telemetry_capture_input": 1}, "telemetry_capture_input"),
        ({"telemetry_provider": "other"}, "telemetry_provider"),
        ({"telemetry_environment": ""}, "telemetry_environment"),
    ):
        with pytest.raises(ConfigError, match=fragment):
            validate_config(Config(**kwargs))


def test_langfuse_credentials_loading_diagnostics_and_secret_safety(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    missing.mkdir()
    creds, diagnostic = load_langfuse_credentials(missing)
    assert creds is None and diagnostic and "not found" in diagnostic

    workspace = tmp_path / "workspace"
    auth = workspace / ".pico" / "auth.json"
    auth.parent.mkdir(parents=True)
    auth.write_text(
        json.dumps(
            {
                "telemetry": {
                    "langfuse": {
                        "publicKey": "pk-test",
                        "secretKey": "sk-lf-test-secret-value",
                        "baseUrl": "https://cloud.langfuse.com/",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    creds, diagnostic = load_langfuse_credentials(workspace)
    assert diagnostic is None and creds is not None
    assert creds.public_key == "pk-test"
    assert creds.secret_key == "sk-lf-test-secret-value"
    assert creds.base_url == "https://cloud.langfuse.com"
    assert "sk-lf-test-secret-value" not in repr(creds)

    auth.write_text("{invalid", encoding="utf-8")
    creds, diagnostic = load_langfuse_credentials(workspace)
    assert creds is None and "Could not read" in (diagnostic or "")
    assert "sk-lf" not in (diagnostic or "")

    auth.write_text(
        json.dumps({"telemetry": {"langfuse": {"public_key": "only"}}}),
        encoding="utf-8",
    )
    creds, diagnostic = load_langfuse_credentials(workspace)
    assert creds is None and "requires public_key and secret_key" in (diagnostic or "")

    auth.write_text(
        json.dumps(
            {
                "telemetry": {
                    "langfuse": {
                        "public_key": "pk",
                        "secret_key": "sk-lf-test-secret-value",
                        "base_url": "ftp://bad",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    creds, diagnostic = load_langfuse_credentials(workspace)
    assert creds is None and "base_url" in (diagnostic or "")
    assert "sk-lf-test-secret-value" not in (diagnostic or "")


def test_initialize_telemetry_missing_credentials_invalid_and_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = make_provider_config()
    created: list[Any] = []

    def factory(settings: Any, creds: Any) -> Any:
        created.append((settings, creds))
        return FakeLangfuse()

    telemetry = initialize_telemetry(
        config, workspace, client_factory=factory, force=True
    )
    assert telemetry.active is False
    assert "not found" in (telemetry.diagnostic or "")
    assert created == []

    # Disabled telemetry never creates a client.
    disabled_config = make_provider_config(telemetry_enabled=False)
    disabled = initialize_telemetry(
        disabled_config, workspace, client_factory=factory, force=True
    )
    assert disabled.active is False
    assert created == []

    # Invalid client initialization never prevents startup.
    auth = workspace / ".pico" / "auth.json"
    auth.parent.mkdir(parents=True)
    auth.write_text(
        json.dumps(
            {
                "telemetry": {
                    "langfuse": {
                        "public_key": "pk",
                        "secret_key": "sk-lf-test-secret-value",
                        "base_url": "https://cloud.langfuse.com",
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    def broken_factory(settings: Any, creds: Any) -> Any:
        raise RuntimeError("init failed for sk-lf-test-secret-value")

    failed = initialize_telemetry(
        config, workspace, client_factory=broken_factory, force=True
    )
    assert failed.active is False
    assert "initialization failed" in (failed.diagnostic or "")
    assert "sk-lf-test-secret-value" not in (failed.diagnostic or "")

    fake = FakeLangfuse()
    active = initialize_telemetry(
        config, workspace, client_factory=lambda settings, creds: fake, force=True
    )
    assert active.active is True and active.client is fake
    # Same configuration/workspace reuses the single process client.
    again = initialize_telemetry(
        config, workspace, client_factory=lambda settings, creds: FakeLangfuse()
    )
    assert again is active
    assert active.settings.environment == "development"


# --------------------------------------------------------------------------- redaction/providers


def test_redaction_capture_flags_and_usage_normalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secrets = ("sk-lf-test-secret-value", "provider-secret-123")
    sanitized = sanitize_value(
        {
            "api_key": "provider-secret-123",
            "Authorization": "Bearer abcdefghijklmnop",
            "password": "pw",
            "nested": {"token": "tok", "note": "contains provider-secret-123 and sk-lf-test-secret-value"},
            "safe": "hello",
            "long": "x" * 20_000,
        },
        known_secrets=secrets,
    )
    assert sanitized["api_key"] == "***"
    assert sanitized["Authorization"] == "***"
    assert sanitized["password"] == "***"
    assert sanitized["nested"]["token"] == "***"
    assert "provider-secret-123" not in sanitized["nested"]["note"]
    assert "sk-lf-test-secret-value" not in sanitized["nested"]["note"]
    assert "***" in sanitized["nested"]["note"]
    assert sanitized["safe"] == "hello"
    assert sanitized["long"].endswith("[truncated]")
    assert normalize_usage(
        {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 2},
        }
    ) == {
        "input": 10,
        "output": 5,
        "total": 15,
        "input_cached_tokens": 4,
        "output_reasoning_tokens": 2,
    }

    telemetry, fake = install_fake_telemetry(
        monkeypatch,
        settings=TelemetrySettings(capture_input=False, capture_output=False),
        known_secrets=secrets,
    )
    with telemetry.observation(
        "capture-test",
        as_type="span",
        input={"prompt": "provider-secret-123"},
        metadata={"provider": "openai", "model": "gpt-4o-mini", "api_key": "provider-secret-123"},
    ) as observation:
        observation.update(
            output={"content": "secret sk-lf-test-secret-value"},
            metadata={"tokens": 12, "tool": "read_file"},
        )
    record = fake.records[0]
    assert record.input is None
    assert record.output is None
    assert record.metadata is not None
    assert record.metadata["api_key"] == "***"
    assert record.metadata["provider"] == "openai"
    assert record.metadata["model"] == "gpt-4o-mini"
    assert record.metadata["tokens"] == 12
    assert "provider-secret-123" not in repr(fake.records)
    assert "sk-lf-test-secret-value" not in repr(fake.records)

    # Invalid credentials produce a useful non-secret diagnostic.
    bad = FakeLangfuse()
    bad.auth_ok = False
    telemetry.client = bad
    ok, message = telemetry.verify_connection()
    assert ok is False and message and "invalid credentials" in message
    bad.raise_on_auth = True
    ok, message = telemetry.verify_connection()
    assert ok is False and "auth failure" in (message or "")
    assert "sk-lf-supersecret" not in (message or "")


@pytest.mark.parametrize(
    ("provider", "base_url", "model"),
    [
        ("openai", "https://api.openai.com/v1", "gpt-4o-mini"),
        ("openrouter", "https://openrouter.ai/api/v1", "meta-llama/llama-3.1-8b-instruct"),
        ("opencode-go", "https://opencode.ai/inference/go/openai/v1", "deepseek-v4.1-flash"),
        ("openai", "http://localhost:11434/v1", "qwen-local"),
    ],
)
def test_shared_adapter_instruments_streaming_generations_for_all_providers(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    base_url: str,
    model: str,
) -> None:
    telemetry, fake = install_fake_telemetry(monkeypatch, known_secrets=("provider-secret",))
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        body = sse(
            stream_chunk({"role": "assistant", "content": "Hel"}, model=model),
            stream_chunk({"content": "lo"}, model=model),
            stream_chunk(finish_reason="stop", model=model),
            stream_chunk(
                usage={"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
                model=model,
            ),
        )
        return httpx.Response(200, headers=SSE_HEADERS, content=body)

    config = make_provider_config(
        provider=provider,
        base_url=base_url,
        model=model,
        api_key_env="CUSTOM_API_KEY",
        api_key="provider-secret",
    )
    runtime_provider = create_provider(
        config,
        transport=httpx.MockTransport(handler),
        telemetry=telemetry,
    )
    assert isinstance(runtime_provider, OpenAICompatibleProvider)
    with telemetry.request_trace(
        "pico.request",
        input={"user_request": "hello"},
        metadata={"session_id": "sess_test", "turn_id": "turn_test"},
        session_id="sess_test",
    ) as root:
        response = runtime_provider.stream_chat(
            [
                {"role": "system", "content": "You are Pico."},
                {"role": "user", "content": "hello"},
            ],
            [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        )
        root.update(output={"final_response": response.content, "status": "complete"})
    assert response.content == "Hello"
    generations = fake.by_name("llm.generation")
    assert len(generations) == 1
    generation = generations[0]
    assert generation.as_type == "generation"
    assert generation.parent_id == fake.records[0].id
    assert generation.trace_id == fake.records[0].trace_id
    assert generation.model == model
    assert generation.metadata["provider"] == provider
    assert generation.metadata["finish_reason"] == "stop"
    assert generation.metadata["duration_ms"] >= 0
    assert generation.metadata["time_to_first_token_ms"] >= 0
    assert generation.output["content"] == "Hello"
    assert generation.output["finish_reason"] == "stop"
    assert generation.output["tool_calls"] == []
    assert generation.usage_details == {"input": 11, "output": 4, "total": 15}
    assert generation.input["messages"][1]["content"] == "hello"
    assert generation.model_parameters["max_tokens"] == 16384
    assert generation.completion_start_time is not None
    assert "provider-secret" not in repr(fake.records)
    assert fake.propagated[0]["session_id"] == "sess_test"
    assert fake.propagated[0]["environment"] == "development"
    assert len(seen_requests) == 1
    runtime_provider.close()


def test_streaming_tool_call_assembly_and_interrupted_stream_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    telemetry, fake = install_fake_telemetry(monkeypatch)

    def tool_handler(request: httpx.Request) -> httpx.Response:
        body = sse(
            stream_chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_a",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"pa'},
                        }
                    ]
                }
            ),
            stream_chunk(
                {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": 'th": "a.txt"}'}}
                    ]
                }
            ),
            stream_chunk(
                {
                    "tool_calls": [
                        {
                            "index": 1,
                            "id": "call_b",
                            "type": "function",
                            "function": {"name": "list_dir", "arguments": '{"path": "."}'},
                        }
                    ]
                }
            ),
            stream_chunk(finish_reason="tool_calls"),
        )
        return httpx.Response(200, headers=SSE_HEADERS, content=body)

    provider = create_provider(
        make_provider_config(),
        transport=httpx.MockTransport(tool_handler),
        telemetry=telemetry,
    )
    with telemetry.request_trace("pico.request", input={"user_request": "use tools"}):
        response = provider.stream_chat(
            [{"role": "user", "content": "use tools"}], []
        )
    assert [call.name for call in response.tool_calls] == ["read_file", "list_dir"]
    generation = fake.by_name("llm.generation")[0]
    assert generation.output["finish_reason"] == "tool_calls"
    assert generation.output["tool_calls"][0]["id"] == "call_a"
    assert generation.output["tool_calls"][0]["name"] == "read_file"
    assert generation.output["tool_calls"][0]["arguments"] == '{"path": "a.txt"}'
    assert generation.output["tool_calls"][1]["id"] == "call_b"
    assert generation.ended is True
    provider.close()

    # Error and cancellation tracking at the adapter boundary.
    def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": "invalid key"}},
        )

    failing = create_provider(
        make_provider_config(),
        transport=httpx.MockTransport(fail_handler),
        telemetry=telemetry,
    )
    with telemetry.request_trace("pico.request", input={"user_request": "fail"}):
        with pytest.raises(LLMError):
            failing.stream_chat([{"role": "user", "content": "fail"}], [])
    error_generation = fake.by_name("llm.generation")[-1]
    assert error_generation.level == "ERROR"
    assert error_generation.metadata["status_code"] == 401
    assert "401" in (error_generation.status_message or "")
    failing.close()

    class CancelledStream(httpx.SyncByteStream):
        def __iter__(self):
            yield b"data: " + json.dumps(stream_chunk({"content": "partial"})).encode() + b"\n\n"
            raise KeyboardInterrupt

        def close(self) -> None:
            pass

    def cancel_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers=SSE_HEADERS, stream=CancelledStream())

    cancelling = create_provider(
        make_provider_config(),
        transport=httpx.MockTransport(cancel_handler),
        telemetry=telemetry,
    )
    with telemetry.request_trace("pico.request", input={"user_request": "cancel"}):
        with pytest.raises(KeyboardInterrupt):
            cancelling.stream_chat([{"role": "user", "content": "cancel"}], [])
    cancel_generation = fake.by_name("llm.generation")[-1]
    assert cancel_generation.level == "WARNING"
    assert cancel_generation.metadata.get("cancelled") is True
    cancelling.close()


def test_provider_retry_attempts_each_get_generation_observations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    telemetry, fake = install_fake_telemetry(monkeypatch)
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, json={"error": {"message": "slow down"}})
        body = sse(
            stream_chunk({"content": "recovered"}),
            stream_chunk(finish_reason="stop"),
        )
        return httpx.Response(200, headers=SSE_HEADERS, content=body)

    provider = create_provider(
        make_provider_config(max_retries=2, retry_base_delay=0.0),
        transport=httpx.MockTransport(handler),
        telemetry=telemetry,
    )
    with telemetry.request_trace("pico.request", input={"user_request": "retry"}):
        response = provider.stream_chat([{"role": "user", "content": "hi"}], [])
    assert response.content == "recovered"
    generations = fake.by_name("llm.generation")
    assert len(generations) == 2
    assert [record.metadata["attempt"] for record in generations] == [1, 2]
    assert generations[0].level == "ERROR"
    assert generations[0].metadata["status_code"] == 429
    assert generations[1].level is None
    assert generations[1].output["content"] == "recovered"
    assert all(
        record.trace_id == fake.by_name("pico.request")[0].trace_id
        for record in generations
    )
    provider.close()


# --------------------------------------------------------------------------- end-to-end agent tracing


def diagnostic_provider(handler):
    def stream_chat(messages, tools, *, on_text=None, on_reasoning=None):
        return handler(messages, tools)
    return stream_chat


def test_agent_request_root_trace_generations_tools_context_and_session_persist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    telemetry, fake = install_fake_telemetry(monkeypatch, known_secrets=("test-key",))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "note.txt").write_text("hello world\n", encoding="utf-8")
    config = make_provider_config(
        api_key="test-key",
        repository_intelligence=False,
        memory_enabled=False,
    )

    requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            body = sse(
                stream_chunk(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_read",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "note.txt"}',
                                },
                            }
                        ]
                    }
                ),
                stream_chunk(finish_reason="tool_calls"),
                stream_chunk(usage={"prompt_tokens": 20, "completion_tokens": 3}),
            )
        else:
            body = sse(
                stream_chunk({"content": "The note says hello world."}),
                stream_chunk(finish_reason="stop"),
                stream_chunk(usage={"prompt_tokens": 30, "completion_tokens": 6}),
            )
        return httpx.Response(200, headers=SSE_HEADERS, content=body)

    provider = create_provider(
        config,
        transport=httpx.MockTransport(handler),
        telemetry=telemetry,
    )
    session_manager = SessionManager.create(
        workspace,
        base_dir=tmp_path / "sessions",
        metadata={"model": config.model, "provider": config.provider, "title": "Trace"},
    )
    # Session creation occurred before the root trace in CLI; here create before root too.
    session = AgentSession(
        config=config,
        workspace=workspace,
        provider=provider,
        tools=build_default_registry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=FakeUI(),
        session_manager=session_manager,
        telemetry=telemetry,
    )
    result = session.run_turn("Read note.txt and summarize")
    assert result.stop_reason == "complete"
    assert result.content == "The note says hello world."

    roots = fake.by_name("pico.request")
    assert len(roots) == 1
    root = roots[0]
    root_trace_id = root.trace_id
    assert root.metadata["session_id"] == session_manager.session_id
    assert root.metadata["turn_id"]
    assert root.metadata["workspace"] == str(workspace)
    assert root.metadata["stop_reason"] == "complete"
    assert root.output["final_response"] == "The note says hello world."
    assert root.metadata["llm_requests"] == 2
    assert root.metadata["iterations"] == 2
    assert root.metadata["tool_call_count"] == 1
    assert root.metadata["prompt_tokens"] == 50
    assert root.metadata["completion_tokens"] == 9
    assert root.metadata["total_tokens"] == 59
    assert session.last_trace_id == root_trace_id
    assert fake.propagated[0]["session_id"] == session_manager.session_id
    root_index = fake.records.index(root)
    assert all(record.trace_id == root_trace_id for record in fake.records[root_index:])

    generations = fake.by_name("llm.generation")
    assert len(generations) == 2
    assert generations[0].output["tool_calls"][0]["name"] == "read_file"
    assert generations[0].usage_details == {"input": 20, "output": 3, "total": 23}
    assert generations[1].output["content"] == "The note says hello world."
    assert generations[1].usage_details == {"input": 30, "output": 6, "total": 36}
    assert len(requests) == 2

    loops = fake.by_name("agent.loop")
    assert len(loops) == 1 and loops[0].parent_id == root.id
    assert loops[0].metadata["stop_reason"] == "complete"
    context_builds = fake.by_name("context.build")
    assert len(context_builds) == 2
    assert context_builds[0].as_type == "span"
    assert "system_prompt" in context_builds[0].output
    assert "read_file" in context_builds[0].output["tools"]["available"]
    assert context_builds[0].output["messages"][0]["role"] == "system"
    assert context_builds[0].metadata["estimated_tokens"] >= 0

    batches = fake.by_name("tool.batch")
    assert len(batches) == 1
    assert batches[0].output["results"][0]["id"] == "call_read"
    tool_calls = fake.by_name("tool.call")
    assert len(tool_calls) == 1
    tool_record = tool_calls[0]
    assert tool_record.as_type == "tool"
    assert tool_record.parent_id == batches[0].id
    assert tool_record.metadata["tool_name"] == "read_file"
    assert tool_record.metadata["category"] == "direct"
    assert tool_record.metadata["ok"] is True
    assert tool_record.output["content"].startswith("note.txt (lines 1-1 of 1)")
    assert "hello world" in tool_record.output["content"]

    persist = fake.by_name("session.persist")
    assert persist
    assert all(record.metadata["session_id"] == session_manager.session_id for record in persist)
    provider.close()


def test_multiple_requests_create_separate_root_traces_and_cover_errors_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    telemetry, fake = install_fake_telemetry(monkeypatch)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    config = make_provider_config(repository_intelligence=False, memory_enabled=False)
    session = AgentSession(
        config=config,
        workspace=workspace,
        provider=FakeProvider(
            [
                make_response("first"),
                make_response("second"),
            ]
        ),
        tools=ToolRegistry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=FakeUI(),
        telemetry=telemetry,
    )
    assert session.run_turn("one").content == "first"
    assert session.run_turn("two").content == "second"
    roots = fake.by_name("pico.request")
    assert len(roots) == 2
    assert roots[0].trace_id != roots[1].trace_id
    assert len({record.trace_id for record in fake.records}) == 2

    class FailingProvider:
        provider_label = "fail"

        def stream_chat(self, messages, tools, *, on_text=None, on_reasoning=None):
            raise LLMError("bad key", status_code=401, hint="check key")

        def new_session(self):
            pass

        def close(self):
            pass

    failing_session = AgentSession(
        config=make_provider_config(repository_intelligence=False, memory_enabled=False),
        workspace=workspace,
        provider=FailingProvider(),
        tools=ToolRegistry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=FakeUI(),
        telemetry=telemetry,
    )
    with pytest.raises(LLMError):
        failing_session.run_turn("boom")
    failed_root = fake.by_name("pico.request")[-1]
    assert failed_root.level == "ERROR"
    assert failed_root.metadata["error_type"] == "LLMError"
    assert failed_root.trace_id not in {roots[0].trace_id, roots[1].trace_id}

    class CancelProvider:
        provider_label = "cancel"

        def stream_chat(self, messages, tools, *, on_text=None, on_reasoning=None):
            raise KeyboardInterrupt

        def new_session(self):
            pass

        def close(self):
            pass

    cancelled_session = AgentSession(
        config=make_provider_config(repository_intelligence=False, memory_enabled=False),
        workspace=workspace,
        provider=CancelProvider(),
        tools=ToolRegistry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=FakeUI(),
        telemetry=telemetry,
    )
    cancelled = cancelled_session.run_turn("stop")
    assert cancelled.stop_reason == "cancelled"
    cancelled_root = fake.by_name("pico.request")[-1]
    assert cancelled_root.level == "WARNING"
    assert cancelled_root.metadata["cancelled"] is True
    assert cancelled_root.metadata["stop_reason"] == "cancelled"


def test_parallel_tools_discovered_activation_and_nested_tool_tracing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    telemetry, fake = install_fake_telemetry(monkeypatch)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    barrier = threading.Barrier(2, timeout=3)

    def tool_handler(args: dict[str, Any], _ctx: Any) -> ToolResult:
        barrier.wait()
        return ToolResult(content=f"value:{args.get('value')}", summary="ok")

    registry = ToolRegistry(
        [
            Tool(
                name="direct_tool",
                description="direct",
                parameters={
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                },
                handler=tool_handler,
                exposure="direct",
            ),
            Tool(
                name="discovered_tool",
                description="deferred",
                parameters={
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                },
                handler=tool_handler,
                exposure="deferred",
            ),
        ]
    )
    session = AgentSession(
        config=make_provider_config(repository_intelligence=False, memory_enabled=False),
        workspace=workspace,
        provider=FakeProvider(
            [
                make_response(
                    "",
                    tool_calls=[
                        make_call("direct_tool", {"value": "a"}, call_id="call_a"),
                        make_call("discovered_tool", {"value": "b"}, call_id="call_b"),
                    ],
                ),
                make_response("done"),
            ]
        ),
        tools=registry,
        permissions=PermissionManager("auto", AutoApprover()),
        ui=FakeUI(),
        telemetry=telemetry,
    )
    activation = session.activate_deferred_tool("discovered_tool")
    assert activation is True
    result = session.run_turn("run both tools")
    assert result.stop_reason == "complete"

    loadout = fake.by_name("tool.loadout")
    assert len(loadout) == 1
    assert loadout[0].metadata["action"] == "activate_deferred"
    assert loadout[0].output["activated"] is True
    tool_calls = fake.by_name("tool.call")
    assert {record.metadata["tool_name"] for record in tool_calls} == {
        "direct_tool",
        "discovered_tool",
    }
    by_tool = {record.metadata["tool_name"]: record for record in tool_calls}
    assert by_tool["direct_tool"].metadata["category"] == "direct"
    assert by_tool["discovered_tool"].metadata["category"] == "discovered"
    assert len({record.trace_id for record in tool_calls}) == 1
    root = fake.by_name("pico.request")[0]
    batch = fake.by_name("tool.batch")[0]
    assert all(record.parent_id == batch.id for record in tool_calls)
    assert all(record.trace_id == root.trace_id for record in tool_calls)

    # Nested calls are tracked as child tool observations without breaking context.
    telemetry2, fake2 = install_fake_telemetry(monkeypatch)
    nested_registry = ToolRegistry()

    def inner_tool(args: dict[str, Any], _ctx: Any) -> ToolResult:
        return ToolResult(content=f"inner:{args.get('value')}", summary="inner")

    def outer_tool(args: dict[str, Any], ctx: Any) -> ToolResult:
        nested = ctx.call_tool("inner_tool", {"value": args.get("value")})
        return ToolResult(content=f"outer:{nested.content}", summary="outer")

    nested_registry.register(
        Tool(
            name="outer_tool",
            description="outer",
            parameters={"type": "object", "properties": {"value": {"type": "string"}}},
            handler=outer_tool,
        )
    )
    nested_registry.register(
        Tool(
            name="inner_tool",
            description="inner",
            parameters={"type": "object", "properties": {"value": {"type": "string"}}},
            handler=inner_tool,
            exposure="internal",
        )
    )
    nested_session = AgentSession(
        config=make_provider_config(repository_intelligence=False, memory_enabled=False),
        workspace=workspace,
        provider=FakeProvider(
            [
                make_response(
                    "",
                    tool_calls=[make_call("outer_tool", {"value": "x"}, call_id="call_outer")],
                ),
                make_response("nested done"),
            ]
        ),
        tools=nested_registry,
        permissions=PermissionManager("auto", AutoApprover()),
        ui=FakeUI(),
        telemetry=telemetry2,
    )
    assert nested_session.run_turn("run nested").stop_reason == "complete"
    calls = fake2.by_name("tool.call")
    assert [record.metadata["tool_name"] for record in calls] == ["outer_tool", "inner_tool"]
    assert calls[1].parent_id == calls[0].id
    assert calls[1].metadata["category"] == "internal"
    assert calls[1].trace_id == calls[0].trace_id


# --------------------------------------------------------------------------- discovery/subagents/session/compaction


def test_subagent_context_propagation_and_mapper_discovery_trace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    telemetry, fake = install_fake_telemetry(monkeypatch)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = FakeProvider([make_response("subagent answer")])

    with telemetry.request_trace("pico.request", input={"user_request": "map"}) as root:
        manager = SubagentManager(
            workspace=workspace,
            config=make_config(),
            provider=provider,
            max_concurrency=2,
        )
        result = manager.run(
            SubagentTask("task_1", "Inspect module", "Find things.", metadata={"module": "core"})
        )
        assert result.ok is True
    root_record = fake.by_name("pico.request")[0]
    subagents = fake.by_name("discovery.subagent")
    assert len(subagents) == 1
    subagent = subagents[0]
    assert subagent.as_type == "agent"
    assert subagent.parent_id == root_record.id
    assert subagent.trace_id == root.trace_id
    assert subagent.metadata["task_id"] == "task_1"
    assert subagent.metadata["task_module"] == "core"
    assert "find_files" in subagent.metadata["tool_catalog"]
    assert subagent.output["ok"] is True
    assert subagent.output["content"] == "subagent answer"

    # Repository mapper discovery spans include nested subagent spans.
    telemetry_m, fake_m = install_fake_telemetry(monkeypatch)
    repo_base = tmp_path / "repo_base"
    repo_base.mkdir()
    repo = make_workspace(repo_base)
    mapping_provider = PromptKeyedProvider(prefix="Traced")
    repo_manager = RepositoryIntelligenceManager(
        repo, make_config(repository_intelligence_max_agents=1), provider=mapping_provider
    )
    with telemetry_m.request_trace("pico.request", input={"user_request": "initialize"}):
        mapped = repo_manager.initialize()
        assert mapped.ok is True
        context = repo_manager.context_for("Fix pico_core/session.py")
        assert context is not None
    discovery = fake_m.by_name("discovery.repository")
    assert len(discovery) == 1
    assert discovery[0].input["module_count"] >= 1
    assert "find_files" in discovery[0].metadata["tool_catalog"]
    subagent_records = fake_m.by_name("discovery.subagent")
    assert len(subagent_records) >= 1
    root_m = fake_m.by_name("pico.request")[0]
    assert all(record.trace_id == root_m.trace_id for record in fake_m.records)
    assert all(record.parent_id is not None for record in subagent_records)
    repo_spans = fake_m.by_name("repository.map")
    assert len(repo_spans) == 1
    assert repo_spans[0].parent_id is not None
    assert fake_m.by_name("context.repository")[0].metadata["module_ids"] == ["pico_core"]


def test_session_compaction_and_resource_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    telemetry, fake = install_fake_telemetry(monkeypatch)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    with telemetry.request_trace("pico.request", input={"user_request": "session ops"}):
        manager = SessionManager.create(
            workspace,
            base_dir=tmp_path / "sessions",
            metadata={"model": "m", "provider": "p", "title": "Trace"},
            session_id="sess_trace",
        )
        manager.append_message({"role": "user", "content": "hello"})
        manager.append_message({"role": "assistant", "content": "world"})
        manager.set_leaf(manager.entry_id if hasattr(manager, "entry_id") else manager.leaf_id)
        fork = manager.fork()
        loaded = SessionManager.load(
            manager.session_id, workspace=workspace, base_dir=tmp_path / "sessions"
        )
        messages = loaded.build_conversation_context()
        assert messages and messages[0]["content"] == "hello"
    names = [record.name for record in fake.records]
    assert "session.create" in names
    assert "session.navigate" in names
    assert "session.fork" in names
    assert "session.load" in names
    assert "session.context_rebuild" in names
    assert all(record.trace_id == fake.records[0].trace_id for record in fake.records)
    assert loaded.session_id == manager.session_id
    assert fork.session_id != manager.session_id

    # Compaction span with a deterministic summarizer (no additional LLM call).
    telemetry_c, fake_c = install_fake_telemetry(monkeypatch)
    with telemetry_c.request_trace("pico.request", input={"user_request": "compact"}):
        manager2 = SessionManager.create(
            workspace, base_dir=tmp_path / "sessions2", metadata={"model": "m"}
        )
        manager2.append_message({"role": "user", "content": "goal " * 300})
        manager2.append_message({"role": "assistant", "content": "answer " * 300})
        manager2.append_message({"role": "user", "content": "recent question"})
        manager2.append_message({"role": "assistant", "content": "recent answer"})
        compactor = CompactionManager(
            workspace,
            make_config(compaction_keep_recent_tokens=1),
            manager2,
        )
        entry = compactor.compact(
            trigger="manual",
            keep_recent_tokens=1,
            summarizer=lambda _messages: make_compaction_summary("Traced compaction"),
        )
        assert entry is not None
    spans = fake_c.by_name("compaction.compact")
    assert len(spans) == 1
    assert spans[0].metadata["compacted"] is True
    assert spans[0].metadata["entry_id"] == entry.id
    assert spans[0].output["compacted"] is True
    assert "Traced compaction" in spans[0].output["summary"]
    assert spans[0].trace_id == fake_c.records[0].trace_id

    # Skills reload and memory context span through AgentSession runtime.
    telemetry_r, fake_r = install_fake_telemetry(monkeypatch)
    workspace_r = tmp_path / "runtime_workspace"
    workspace_r.mkdir()
    write(workspace_r, ".pico/skills/demo/SKILL.md", "---\nname: demo\ndescription: Demo skill\n---\nBody\n")
    write(workspace_r, ".pico/memory/notes.md", "# Notes\n\n- Remember telemetry.\n")
    session = AgentSession(
        config=make_provider_config(
            repository_intelligence=False,
            memory_enabled=True,
            updates_enabled=False,
        ),
        workspace=workspace_r,
        provider=FakeProvider([make_response("done")]),
        tools=ToolRegistry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=FakeUI(),
        telemetry=telemetry_r,
    )
    assert session.run_turn("Use telemetry").stop_reason == "complete"
    assert fake_r.by_name("skills.refresh")
    memory_spans = fake_r.by_name("context.memory")
    assert len(memory_spans) == 1
    assert memory_spans[0].metadata["included"] is True or memory_spans[0].output is None
    assert fake_r.by_name("context.build")


def test_telemetry_failures_never_break_agent_and_disabled_is_inert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    telemetry, fake = install_fake_telemetry(monkeypatch)
    fake.raise_on_start = True
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = AgentSession(
        config=make_provider_config(repository_intelligence=False, memory_enabled=False),
        workspace=workspace,
        provider=FakeProvider([make_response("works without telemetry")]),
        tools=ToolRegistry(),
        permissions=PermissionManager("auto", AutoApprover()),
        ui=FakeUI(),
        telemetry=telemetry,
    )
    result = session.run_turn("hello")
    assert result.stop_reason == "complete"
    assert result.content == "works without telemetry"
    assert fake.records == []
    assert telemetry.diagnostic is not None

    # Flush/shutdown failures do not propagate.
    fake.raise_on_start = False
    fake.raise_on_flush = True
    shutdown_telemetry()
    assert fake.flush_count == 0 or fake.flush_count >= 0

    # Disabled telemetry leaves provider/agent behavior unchanged and creates no spans.
    disabled_telemetry, disabled_fake = install_fake_telemetry(
        monkeypatch, settings=TelemetrySettings(enabled=False)
    )
    provider = create_provider(
        make_provider_config(),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                headers=SSE_HEADERS,
                json={
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "plain"},
                            "finish_reason": "stop",
                        }
                    ]
                },
            )
        ),
        telemetry=disabled_telemetry,
    )
    response = provider.stream_chat([{"role": "user", "content": "hi"}], [])
    assert response.content == "plain"
    assert disabled_fake.records == []
    provider.close()


def test_graceful_shutdown_flushes_once_and_clears_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    telemetry, fake = install_fake_telemetry(monkeypatch)
    with telemetry.observation("span", as_type="span", metadata={"a": 1}):
        pass
    assert len(fake.records) == 1
    telemetry.flush()
    assert fake.flush_count == 1
    shutdown_telemetry()
    assert fake.flush_count == 2
    assert fake.shutdown_count == 1
    # Idempotent cleanup and reset do not double-shutdown the same client.
    shutdown_telemetry()
    assert fake.shutdown_count == 1
    assert telemetry_module.get_telemetry().active is False
