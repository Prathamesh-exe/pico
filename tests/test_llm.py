from __future__ import annotations

import json
from typing import Any, Iterable

import httpx
import pytest

from pico_core.config import Config
from pico_core.errors import ConfigError, LLMError
from pico_core.llm import AnthropicProvider, OpenAICompatibleProvider, create_provider
from tests.helpers import make_config

SSE_HEADERS = {"content-type": "text/event-stream; charset=utf-8"}
MESSAGES = [
    {"role": "system", "content": "You are Pico."},
    {"role": "user", "content": "Hello"},
]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }
]


def chunk(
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


def sse(*events: Any, done: bool = True) -> bytes:
    parts: list[str] = []
    for event in events:
        payload = event if isinstance(event, str) else json.dumps(event)
        parts.append(f"data: {payload}\n\n")
    if done:
        parts.append("data: [DONE]\n\n")
    return "".join(parts).encode("utf-8")


def ok_sse(text: str = "ok") -> httpx.Response:
    return httpx.Response(
        200,
        headers=SSE_HEADERS,
        content=sse(chunk({"content": text}), chunk(finish_reason="stop")),
    )


def json_error(status: int, message: str, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(
        status,
        headers=headers or {},
        json={"error": {"message": message, "type": "test_error"}},
    )


def provider_for(
    handler: Any,
    config: Any = None,
    *,
    on_retry: Any = None,
    sleep: Any = None,
) -> tuple[OpenAICompatibleProvider, list[float]]:
    sleeps: list[float] = []

    def record_sleep(delay: float) -> None:
        sleeps.append(delay)

    provider = create_provider(
        config or make_config(),
        on_retry=on_retry,
        transport=httpx.MockTransport(handler),
        sleep=sleep if sleep is not None else record_sleep,
    )
    return provider, sleeps


class BrokenStream(httpx.SyncByteStream):
    """Yields byte chunks and raises embedded exceptions mid-stream."""

    def __init__(self, chunks: Iterable[bytes | Exception]) -> None:
        self.chunks = list(chunks)

    def __iter__(self):
        for item in self.chunks:
            if isinstance(item, Exception):
                raise item
            yield item

    def close(self) -> None:
        pass


BROKEN = object()


def test_request_headers_payload_and_session_id() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return ok_sse("pong")

    provider, _ = provider_for(handler, make_config(reasoning_effort="high"))
    response = provider.stream_chat(MESSAGES, TOOLS)

    assert response.content == "pong"
    assert response.finish_reason == "stop"
    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == "https://api.openai.com/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer test-key"
    assert request.headers["content-type"].startswith("application/json")
    assert request.headers["accept"].startswith("text/event-stream")
    assert request.headers["user-agent"].startswith("pico/")

    body = json.loads(request.content)
    assert body == {
        "model": "gpt-4o-mini",
        "messages": MESSAGES,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 16384,
        "tools": TOOLS,
        "tool_choice": "auto",
        "reasoning_effort": "high",
    }

    provider.new_session()
    provider.close()


def test_payload_omits_optional_fields() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return ok_sse()

    provider, _ = provider_for(handler, make_config(reasoning_effort=None, temperature=0.2, max_tokens=123))
    provider.stream_chat(MESSAGES, [])
    body = seen[0]
    assert body["max_tokens"] == 123
    assert body["temperature"] == 0.2
    assert "reasoning_effort" not in body
    assert "tools" not in body
    assert "tool_choice" not in body
    provider.close()


def test_missing_api_key_fails_before_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PICO_TEST_MISSING_KEY", raising=False)
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return ok_sse()

    provider, _ = provider_for(handler, make_config(api_key=None, api_key_env="PICO_TEST_MISSING_KEY"))
    with pytest.raises(LLMError) as exc_info:
        provider.stream_chat(MESSAGES, TOOLS)
    assert "No API key" in str(exc_info.value)
    assert "PICO_TEST_MISSING_KEY" in (exc_info.value.hint or "")
    assert called is False


def test_streams_reasoning_text_usage_and_ignores_comments() -> None:
    body = (
        b": keep-alive\n\n"
        b"event: message\n"
        + sse(
            chunk({"role": "assistant", "reasoning_content": "Let me "}),
            chunk({"reasoning_content": "think."}),
            chunk({"content": "Hello"}),
            chunk({"content": ", world"}),
            chunk(finish_reason="stop"),
            {
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "model": "gpt-4o-mini",
                "choices": [],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            },
            done=False,
        )
    )

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, headers=SSE_HEADERS, content=body)

    text_events: list[str] = []
    reasoning_events: list[str] = []
    provider, _ = provider_for(handler)
    response = provider.stream_chat(
        MESSAGES,
        TOOLS,
        on_text=text_events.append,
        on_reasoning=reasoning_events.append,
    )

    assert calls["n"] == 1
    assert reasoning_events == ["Let me ", "think."]
    assert text_events == ["Hello", ", world"]
    assert response.content == "Hello, world"
    assert response.reasoning == "Let me think."
    assert response.tool_calls == []
    assert response.finish_reason == "stop"
    assert response.usage == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    assert response.model == "gpt-4o-mini"


def test_stream_without_done_marker_is_accepted_when_finish_reason_present() -> None:
    body = sse(chunk({"content": "hi"}), chunk(finish_reason="stop"), done=False)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers=SSE_HEADERS, content=body)

    provider, _ = provider_for(handler)
    assert provider.stream_chat(MESSAGES, TOOLS).content == "hi"


def test_tool_call_deltas_are_assembled_across_chunks() -> None:
    body = sse(
        chunk({"tool_calls": [{"index": 0, "id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": '{"pa'}}]}),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": 'th": "a.txt"}'}}]}),
        chunk({"tool_calls": [{"index": 1, "id": "call_b", "type": "function", "function": {"name": "update_plan", "arguments": '{"todos": []}'}}]}),
        chunk(finish_reason="tool_calls"),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers=SSE_HEADERS, content=body)

    provider, _ = provider_for(handler)
    response = provider.stream_chat(MESSAGES, TOOLS)
    assert response.finish_reason == "tool_calls"
    assert response.content == ""
    assert [call.id for call in response.tool_calls] == ["call_a", "call_b"]
    assert [call.name for call in response.tool_calls] == ["read_file", "update_plan"]
    assert response.tool_calls[0].arguments == {"path": "a.txt"}
    assert response.tool_calls[0].raw_arguments == '{"path": "a.txt"}'
    assert response.tool_calls[0].parse_error is None
    assert response.tool_calls[1].arguments == {"todos": []}


def test_tool_call_parse_errors_and_generated_ids() -> None:
    body = sse(
        chunk({"tool_calls": [{"index": 0, "function": {"name": "read_file", "arguments": "{bad"}}]}),
        chunk({"tool_calls": [{"index": 1, "function": {"name": "list_dir", "arguments": "[1, 2]"}}]}),
        chunk({"tool_calls": [{"index": 2, "id": "call_empty", "function": {"name": "list_dir"}}]}),
        chunk(finish_reason="tool_calls"),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers=SSE_HEADERS, content=body)

    provider, _ = provider_for(handler)
    response = provider.stream_chat(MESSAGES, TOOLS)
    assert len(response.tool_calls) == 3

    bad_json = response.tool_calls[0]
    assert bad_json.id.startswith("call_0_")
    assert bad_json.arguments == {}
    assert bad_json.raw_arguments == "{bad"
    assert bad_json.parse_error is not None and "Expecting" in bad_json.parse_error

    not_object = response.tool_calls[1]
    assert not_object.arguments == {}
    assert not_object.parse_error is not None and "JSON object" in not_object.parse_error

    empty_args = response.tool_calls[2]
    assert empty_args.id == "call_empty"
    assert empty_args.arguments == {}
    assert empty_args.raw_arguments == "{}"
    assert empty_args.parse_error is None


def test_non_stream_json_response_is_supported() -> None:
    payload = {
        "id": "chatcmpl-test",
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "reasoning_content": "thinking",
                    "content": "hi",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "list_dir", "arguments": '{"path": "."}'},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 4},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    text_events: list[str] = []
    reasoning_events: list[str] = []
    provider, _ = provider_for(handler)
    response = provider.stream_chat(
        MESSAGES,
        TOOLS,
        on_text=text_events.append,
        on_reasoning=reasoning_events.append,
    )
    assert text_events == ["hi"]
    assert reasoning_events == ["thinking"]
    assert response.content == "hi"
    assert response.reasoning == "thinking"
    assert response.finish_reason == "tool_calls"
    assert response.usage == {"prompt_tokens": 3, "completion_tokens": 4}
    assert response.tool_calls[0].arguments == {"path": "."}


def test_non_stream_errors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": []})

    provider, _ = provider_for(handler)
    with pytest.raises(LLMError, match="no choices"):
        provider.stream_chat(MESSAGES, TOOLS)

    def handler2(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json", headers={"content-type": "application/json"})

    provider2, sleeps = provider_for(handler2, make_config(max_retries=1, retry_base_delay=0.0))
    with pytest.raises(LLMError, match="invalid JSON"):
        provider2.stream_chat(MESSAGES, TOOLS)
    assert len(sleeps) == 1  # invalid JSON before any output is retried


def test_retries_transient_errors_then_succeeds() -> None:
    attempts = {"n": 0}
    retries: list[tuple[int, int, float, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return json_error(429, "slow down", {"retry-after": "0.01"})
        if attempts["n"] == 2:
            return json_error(503, "temporarily unavailable")
        return ok_sse("recovered")

    provider, sleeps = provider_for(
        handler,
        make_config(max_retries=3, retry_base_delay=1.0),
        on_retry=lambda *args: retries.append(args),
    )
    response = provider.stream_chat(MESSAGES, TOOLS)

    assert response.content == "recovered"
    assert attempts["n"] == 3
    assert sleeps == [0.01, 2.0]
    assert [item[:3] for item in retries] == [(1, 3, 0.01), (2, 3, 2.0)]
    assert "HTTP 429" in retries[0][3] and "slow down" in retries[0][3]
    assert "HTTP 503" in retries[1][3]


def test_retries_exhausted_raises_with_hint_and_exponential_backoff() -> None:
    attempts = {"n": 0}
    retries: list[tuple[int, int, float, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return json_error(500, "server exploded")

    provider, sleeps = provider_for(
        handler,
        make_config(max_retries=2, retry_base_delay=0.5),
        on_retry=lambda *args: retries.append(args),
    )
    with pytest.raises(LLMError) as exc_info:
        provider.stream_chat(MESSAGES, TOOLS)

    error = exc_info.value
    assert error.status_code == 500
    assert error.retryable is True
    assert "HTTP 500" in error.message and "server exploded" in error.message
    assert error.hint is not None and "trouble" in error.hint
    assert attempts["n"] == 3
    assert sleeps == [0.5, 1.0]
    assert [item[:3] for item in retries] == [(1, 2, 0.5), (2, 2, 1.0)]


def test_401_and_400_are_not_retried() -> None:
    attempts = {"n": 0}
    retries: list[Any] = []

    def unauthorized(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return json_error(401, "invalid key")

    provider, sleeps = provider_for(
        unauthorized,
        make_config(max_retries=3, retry_base_delay=0.1),
        on_retry=lambda *args: retries.append(args),
    )
    with pytest.raises(LLMError) as exc_info:
        provider.stream_chat(MESSAGES, TOOLS)
    error = exc_info.value
    assert error.status_code == 401
    assert error.retryable is False
    assert "HTTP 401" in error.message and "invalid key" in error.message
    assert error.hint is not None and "OPENAI_API_KEY" in error.hint
    assert attempts["n"] == 1 and sleeps == [] and retries == []

    attempts["n"] = 0

    def bad_request(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return json_error(400, "unknown field")

    provider2, sleeps2 = provider_for(bad_request, make_config(max_retries=3))
    with pytest.raises(LLMError) as exc_info2:
        provider2.stream_chat(MESSAGES, TOOLS)
    assert exc_info2.value.status_code == 400
    assert "unknown field" in exc_info2.value.message
    assert attempts["n"] == 1 and sleeps2 == []


def test_network_errors_retry_and_error_text_is_preserved() -> None:
    attempts = {"n": 0}
    retries: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise httpx.ConnectError("connection refused")
        return ok_sse("back online")

    provider, sleeps = provider_for(
        handler,
        make_config(max_retries=1, retry_base_delay=0.0),
        on_retry=lambda *args: retries.append(args),
    )
    assert provider.stream_chat(MESSAGES, TOOLS).content == "back online"
    assert attempts["n"] == 2
    assert sleeps == [0.0]
    assert len(retries) == 1 and "ConnectError" in retries[0][3]

    def always_down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("still down")

    provider2, sleeps2 = provider_for(always_down, make_config(max_retries=1, retry_base_delay=0.0))
    with pytest.raises(LLMError) as exc_info:
        provider2.stream_chat(MESSAGES, TOOLS)
    error = exc_info.value
    assert "Network error" in error.message and "ConnectError" in error.message
    assert error.hint is not None and "network" in error.hint
    assert sleeps2 == [0.0]


def test_stream_error_event_is_not_retried() -> None:
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(200, headers=SSE_HEADERS, content=sse({"error": {"message": "boom"}}, chunk(finish_reason="stop")))

    provider, sleeps = provider_for(handler, make_config(max_retries=2))
    with pytest.raises(LLMError, match="Model stream error: boom"):
        provider.stream_chat(MESSAGES, TOOLS)
    assert attempts["n"] == 1 and sleeps == []


def test_incomplete_stream_without_output_is_retried() -> None:
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(200, headers=SSE_HEADERS, content=sse(chunk({"role": "assistant"}), done=False))
        return ok_sse("complete")

    provider, sleeps = provider_for(handler, make_config(max_retries=1, retry_base_delay=0.0))
    response = provider.stream_chat(MESSAGES, TOOLS)
    assert response.content == "complete"
    assert attempts["n"] == 2
    assert sleeps == [0.0]


def test_incomplete_stream_after_output_is_not_retried() -> None:
    attempts = {"n": 0}
    text_events: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        payload = sse(chunk({"content": "partial"}), done=False)
        return httpx.Response(200, headers=SSE_HEADERS, stream=BrokenStream([payload]))

    provider, sleeps = provider_for(handler, make_config(max_retries=3, retry_base_delay=0.0))
    with pytest.raises(LLMError, match="ended before the response was complete"):
        provider.stream_chat(MESSAGES, TOOLS, on_text=text_events.append)
    assert text_events == ["partial"]
    assert attempts["n"] == 1
    assert sleeps == []


def test_mid_stream_transport_error_after_output_is_not_retried() -> None:
    attempts = {"n": 0}
    text_events: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(
            200,
            headers=SSE_HEADERS,
            stream=BrokenStream([sse(chunk({"content": "partial"}), done=False), httpx.ReadError("connection dropped")]),
        )

    provider, sleeps = provider_for(handler, make_config(max_retries=3, retry_base_delay=0.0))
    with pytest.raises(LLMError) as exc_info:
        provider.stream_chat(MESSAGES, TOOLS, on_text=text_events.append)
    assert text_events == ["partial"]
    assert "Network error" in exc_info.value.message
    assert attempts["n"] == 1
    assert sleeps == []


def test_mid_stream_transport_error_before_output_is_retried() -> None:
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(200, headers=SSE_HEADERS, stream=BrokenStream([httpx.ReadError("dropped early")]))
        return ok_sse("second try")

    provider, sleeps = provider_for(handler, make_config(max_retries=1, retry_base_delay=0.0))
    response = provider.stream_chat(MESSAGES, TOOLS)
    assert response.content == "second try"
    assert attempts["n"] == 2
    assert sleeps == [0.0]


def test_malformed_stream_chunk_before_output_is_retried() -> None:
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(200, headers=SSE_HEADERS, content=b"data: {broken\n\n")
        return ok_sse("good")

    provider, sleeps = provider_for(handler, make_config(max_retries=1, retry_base_delay=0.0))
    assert provider.stream_chat(MESSAGES, TOOLS).content == "good"
    assert attempts["n"] == 2
    assert sleeps == [0.0]


def test_malformed_stream_chunk_after_output_is_not_retried() -> None:
    attempts = {"n": 0}
    text_events: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        payload = sse(chunk({"content": "hi"}), done=False) + b"data: {broken\n\n"
        return httpx.Response(200, headers=SSE_HEADERS, content=payload)

    provider, sleeps = provider_for(handler, make_config(max_retries=2))
    with pytest.raises(LLMError, match="Malformed stream chunk"):
        provider.stream_chat(MESSAGES, TOOLS, on_text=text_events.append)
    assert text_events == ["hi"]
    assert attempts["n"] == 1  # content was already streamed, so no retry
    assert sleeps == []



def test_opencode_provider_uses_session_header() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return ok_sse("ok")

    config = Config(
        provider="opencode-go",
        model="deepseek-v4.1-flash",
        base_url="https://opencode.ai/inference/go/openai/v1",
        api_key_env="OPENCODE_API_KEY",
        api_key="test-key",
        retry_base_delay=0.0,
    )
    provider = create_provider(config, transport=httpx.MockTransport(handler))
    assert isinstance(provider, OpenAICompatibleProvider)
    provider.stream_chat(MESSAGES, TOOLS)
    first_session = requests[0].headers["x-opencode-session"]
    assert first_session.startswith("ses_")
    assert str(requests[0].url) == "https://opencode.ai/inference/go/openai/v1/chat/completions"
    provider.new_session()
    provider.stream_chat(MESSAGES, TOOLS)
    assert requests[1].headers["x-opencode-session"] != first_session
    provider.close()

def _anthropic_events(*events: dict[str, Any]) -> bytes:
    parts: list[str] = []
    for event in events:
        parts.append(f"event: {event['type']}\n")
        parts.append(f"data: {json.dumps(event)}\n\n")
    return "".join(parts).encode("utf-8")


def anthropic_config(**overrides: Any) -> Config:
    values: dict[str, Any] = {
        "provider": "anthropic",
        "model": "claude-3-5-sonnet-latest",
        "base_url": "https://api.anthropic.com/v1",
        "api_key_env": "ANTHROPIC_API_KEY",
        "api_key": "anthropic-key",
        "retry_base_delay": 0.0,
    }
    values.update(overrides)
    return Config(**values)


def test_anthropic_request_headers_payload_and_tool_conversion() -> None:
    requests: list[httpx.Request] = []
    body = _anthropic_events(
        {"type": "message_start", "message": {"model": "claude-3-5-sonnet-latest", "usage": {"input_tokens": 5}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
        {"type": "message_stop"},
    )

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, headers=SSE_HEADERS, content=body)

    messages = [
        {"role": "system", "content": "You are Pico."},
        {"role": "user", "content": "Read notes.txt"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_read",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "notes.txt"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_read", "content": "notes"},
    ]
    provider = create_provider(
        anthropic_config(temperature=0.2),
        transport=httpx.MockTransport(handler),
    )
    assert isinstance(provider, AnthropicProvider)
    response = provider.stream_chat(messages, TOOLS)

    assert response.content == "ok"
    assert response.finish_reason == "stop"
    assert response.usage == {"input_tokens": 5, "output_tokens": 2}
    assert response.model == "claude-3-5-sonnet-latest"
    request = requests[0]
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == "anthropic-key"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert request.headers["accept"].startswith("text/event-stream")
    assert "authorization" not in request.headers
    payload = json.loads(request.content)
    assert payload["model"] == "claude-3-5-sonnet-latest"
    assert payload["system"] == "You are Pico."
    assert payload["stream"] is True
    assert payload["max_tokens"] == 16384
    assert payload["temperature"] == 0.2
    assert payload["tool_choice"] == {"type": "auto"}
    assert payload["tools"] == [
        {
            "name": "read_file",
            "description": "Read a file",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
        }
    ]
    assert payload["messages"] == [
        {"role": "user", "content": "Read notes.txt"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "call_read",
                    "name": "read_file",
                    "input": {"path": "notes.txt"},
                }
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "call_read", "content": "notes"}],
        },
    ]
    provider.close()


def test_anthropic_streams_reasoning_text_and_tool_calls() -> None:
    body = _anthropic_events(
        {"type": "message_start", "message": {"model": "claude-opus-4-test", "usage": {"input_tokens": 9}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Plan."}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Doing it."}},
        {"type": "content_block_stop", "index": 1},
        {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {}}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"path\": "}},
        {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "\"a.txt\"}"}},
        {"type": "content_block_stop", "index": 2},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 7}},
        {"type": "message_stop"},
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers=SSE_HEADERS, content=body)

    texts: list[str] = []
    reasoning: list[str] = []
    provider = create_provider(
        anthropic_config(model="claude-opus-4-test"),
        transport=httpx.MockTransport(handler),
    )
    response = provider.stream_chat(MESSAGES, TOOLS, on_text=texts.append, on_reasoning=reasoning.append)
    assert texts == ["Doing it."]
    assert reasoning == ["Plan."]
    assert response.content == "Doing it."
    assert response.reasoning == "Plan."
    assert response.finish_reason == "tool_calls"
    assert response.usage == {"input_tokens": 9, "output_tokens": 7}
    assert response.model == "claude-opus-4-test"
    assert len(response.tool_calls) == 1
    call = response.tool_calls[0]
    assert call.id == "toolu_1" and call.name == "read_file"
    assert call.arguments == {"path": "a.txt"}
    provider.close()


def test_anthropic_non_stream_json_response() -> None:
    payload = {
        "model": "claude-test",
        "content": [
            {"type": "text", "text": "hi"},
            {"type": "tool_use", "id": "toolu_1", "name": "list_dir", "input": {"path": "."}},
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 3, "output_tokens": 4},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    texts: list[str] = []
    provider = create_provider(
        anthropic_config(),
        transport=httpx.MockTransport(handler),
    )
    response = provider.stream_chat(MESSAGES, TOOLS, on_text=texts.append)
    assert texts == ["hi"]
    assert response.content == "hi"
    assert response.finish_reason == "tool_calls"
    assert response.tool_calls[0].arguments == {"path": "."}
    provider.close()


def test_factory_rejects_unknown_provider() -> None:
    with pytest.raises(ConfigError, match="Unsupported provider"):
        create_provider(make_config(provider="mystery"))
