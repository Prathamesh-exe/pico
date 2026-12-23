"""LLM provider abstraction: OpenAI-compatible and Anthropic-compatible clients."""

from __future__ import annotations

import json
import secrets
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Mapping

import httpx

from . import __version__
from .config import SUPPORTED_PROVIDERS, Config, normalize_provider, provider_preset
from .errors import ConfigError, LLMError

MAX_RETRY_DELAY = 30.0
TextCallback = Callable[[str], None]
RetryCallback = Callable[[int, int, float, str], None]


@dataclass
class ToolCall:
    """One tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = "{}"
    parse_error: str | None = None


@dataclass
class LLMResponse:
    """The fully assembled result of one streamed model call."""

    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    model: str | None = None


class LLMProvider(ABC):
    """Provider interface consumed by the agent loop."""

    @abstractmethod
    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        on_text: TextCallback | None = None,
        on_reasoning: TextCallback | None = None,
    ) -> LLMResponse:
        """Run one chat completion, streaming deltas to optional callbacks."""

    def new_session(self) -> None:
        """Start a fresh routing/session identifier."""

    def close(self) -> None:
        """Release network resources."""


@dataclass
class _EmissionState:
    emitted: bool = False


@dataclass
class _ToolCallBuilder:
    id: str = ""
    name: str = ""
    arguments: list[str] = field(default_factory=list)


class _ResponseAccumulator:
    """Assembles streamed text, reasoning, and fragmented tool calls."""

    def __init__(
        self,
        *,
        on_text: TextCallback | None,
        on_reasoning: TextCallback | None,
        state: _EmissionState,
    ) -> None:
        self.on_text = on_text
        self.on_reasoning = on_reasoning
        self.state = state
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self._tool_builders: dict[int, _ToolCallBuilder] = {}

    def add_delta(self, delta: Mapping[str, Any]) -> None:
        reasoning = delta.get("reasoning_content")
        if not isinstance(reasoning, str):
            alt = delta.get("reasoning")
            reasoning = alt if isinstance(alt, str) else None
        if reasoning:
            self.reasoning_parts.append(reasoning)
            self.state.emitted = True
            if self.on_reasoning is not None:
                self.on_reasoning(reasoning)

        content = delta.get("content")
        if isinstance(content, str) and content:
            self.content_parts.append(content)
            self.state.emitted = True
            if self.on_text is not None:
                self.on_text(content)

        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            for position, tool_call in enumerate(tool_calls):
                if isinstance(tool_call, Mapping):
                    self._add_tool_call_delta(tool_call, position)

    def _add_tool_call_delta(self, tool_call: Mapping[str, Any], position: int) -> None:
        index = tool_call.get("index", position)
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            index = position
        builder = self._tool_builders.setdefault(index, _ToolCallBuilder())

        call_id = tool_call.get("id")
        if isinstance(call_id, str) and call_id:
            builder.id = call_id

        function = tool_call.get("function")
        if not isinstance(function, Mapping):
            return
        name = function.get("name")
        if isinstance(name, str) and name and name != builder.name:
            # Names normally arrive whole, but some gateways split them into chunks.
            builder.name += name
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            builder.arguments.append(arguments)
        elif arguments is not None:
            builder.arguments.append(json.dumps(arguments, ensure_ascii=False))

    def finish_tool_calls(self) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for index in sorted(self._tool_builders):
            builder = self._tool_builders[index]
            if not builder.name and not builder.arguments and not builder.id:
                continue
            raw_arguments = "".join(builder.arguments).strip() or "{}"
            parsed: dict[str, Any] = {}
            parse_error: str | None = None
            try:
                value = json.loads(raw_arguments)
                if not isinstance(value, dict):
                    raise ValueError("arguments must be a JSON object")
                parsed = value
            except (json.JSONDecodeError, ValueError) as exc:
                parse_error = str(exc)
            call_id = builder.id or f"call_{index}_{secrets.token_hex(4)}"
            calls.append(
                ToolCall(
                    id=call_id,
                    name=builder.name,
                    arguments=parsed,
                    raw_arguments=raw_arguments,
                    parse_error=parse_error,
                )
            )
        return calls


def _error_text_from_object(value: Any) -> str:
    if isinstance(value, Mapping):
        message = value.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()
        return json.dumps(dict(value), ensure_ascii=False)[:500]
    if isinstance(value, str):
        return value.strip()
    return ""


def _error_text_from_body(body: str) -> str:
    text = body.strip()
    if not text:
        return ""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return text[:500]
    if isinstance(data, Mapping):
        if data.get("error"):
            message = _error_text_from_object(data["error"])
            if message:
                return message
        for key in ("message", "detail"):
            message = data.get(key)
            if isinstance(message, str) and message.strip():
                return message.strip()
    return text[:500]


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    text = value.strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


class _BaseHTTPProvider(LLMProvider):
    """Shared HTTP retry, timeout, and error handling for model providers."""

    provider_label = "Provider"

    def __init__(
        self,
        config: Config,
        *,
        on_retry: RetryCallback | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if config.provider not in SUPPORTED_PROVIDERS:
            raise ConfigError(f"Unsupported provider: {config.provider!r}")
        self.config = config
        self.provider_label = provider_preset(config.provider).label
        self.on_retry = on_retry
        self._sleep = sleep
        self._client = httpx.Client(transport=transport, follow_redirects=False)

    def new_session(self) -> None:
        """Stateless providers need no per-session routing identifier."""

    def close(self) -> None:
        self._client.close()

    def _timeout(self) -> httpx.Timeout:
        return httpx.Timeout(self.config.timeout, connect=min(15.0, self.config.timeout))

    def _retry_delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return max(0.0, min(retry_after, MAX_RETRY_DELAY))
        return min(self.config.retry_base_delay * (2 ** (attempt - 1)), MAX_RETRY_DELAY)

    def _error_from_response(self, status: int, body: str, headers: Mapping[str, str]) -> LLMError:
        detail = _error_text_from_body(body)
        message = f"Model request failed (HTTP {status})" + (f": {detail}" if detail else ".")
        hint = None
        if status == 401:
            hint = f"Check {self.config.api_key_env} and verify your {self.provider_label} API key."
        elif status == 403:
            hint = "The key may lack access to this model or endpoint."
        elif status == 404:
            hint = "Check the model ID and base_url in your configuration."
        elif status == 429:
            hint = "Rate or usage limit reached. Wait for the limit to reset or switch models."
        elif status == 400:
            hint = "The request was rejected. If you changed model settings, try the defaults."
        elif status >= 500:
            hint = "The service may be having trouble. Retrying usually helps; try again shortly."
        retryable = status in {408, 409, 425, 429} or status >= 500
        return LLMError(
            message,
            status_code=status,
            hint=hint,
            retryable=retryable,
            retry_after=_parse_retry_after(headers.get("retry-after") if headers else None),
        )

    def _stream_once(
        self,
        payload: dict[str, Any],
        headers: dict[str, str],
        on_text: TextCallback | None,
        on_reasoning: TextCallback | None,
        state: _EmissionState,
    ) -> LLMResponse:
        raise NotImplementedError

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        on_text: TextCallback | None = None,
        on_reasoning: TextCallback | None = None,
    ) -> LLMResponse:
        payload = self._payload(messages, tools)
        headers = self._headers()
        attempts = self.config.max_retries + 1

        for attempt in range(1, attempts + 1):
            state = _EmissionState()
            try:
                return self._stream_once(payload, headers, on_text, on_reasoning, state)
            except LLMError as exc:
                if not exc.retryable or state.emitted or attempt >= attempts:
                    raise
                delay = self._retry_delay(attempt, exc.retry_after)
                if self.on_retry is not None:
                    self.on_retry(attempt, attempts - 1, delay, exc.message)
                self._sleep(delay)
            except httpx.HTTPError as exc:
                error = LLMError(
                    f"Network error talking to {self.config.base_url}: {exc.__class__.__name__}: {exc}",
                    hint="Check your network connection, proxy, or base_url.",
                    retryable=True,
                )
                if state.emitted or attempt >= attempts:
                    raise error from exc
                delay = self._retry_delay(attempt, None)
                if self.on_retry is not None:
                    self.on_retry(attempt, attempts - 1, delay, error.message)
                self._sleep(delay)

        raise LLMError("Model request failed without an error.")  # pragma: no cover - loop always returns/raises


class OpenAICompatibleProvider(_BaseHTTPProvider):
    """OpenAI Chat Completions compatible streaming client."""

    provider_label = "OpenAI-compatible"

    def __init__(
        self,
        config: Config,
        *,
        on_retry: RetryCallback | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(config, on_retry=on_retry, transport=transport, sleep=sleep)
        self.session_id = self._new_session_id()

    @staticmethod
    def _new_session_id() -> str:
        return "ses_" + secrets.token_hex(13)

    def new_session(self) -> None:
        self.session_id = self._new_session_id()

    def _missing_key_error(self) -> LLMError:
        return LLMError(
            f"No API key found. Set {self.config.api_key_env} or config `api_key`.",
            hint=f"Add your {self.provider_label} API key to {self.config.api_key_env} (environment or .env).",
        )

    def _endpoint(self) -> str:
        base = self.config.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    def _headers(self) -> dict[str, str]:
        api_key = self.config.resolved_api_key()
        if not api_key:
            raise self._missing_key_error()
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": f"pico/{__version__}",
        }
        if self.config.provider == "opencode-go":
            headers["x-opencode-session"] = self.session_id
        return headers

    def _payload(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": self.config.max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if self.config.reasoning_effort:
            payload["reasoning_effort"] = self.config.reasoning_effort
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        return payload

    def _stream_once(
        self,
        payload: dict[str, Any],
        headers: dict[str, str],
        on_text: TextCallback | None,
        on_reasoning: TextCallback | None,
        state: _EmissionState,
    ) -> LLMResponse:
        accumulator = _ResponseAccumulator(on_text=on_text, on_reasoning=on_reasoning, state=state)
        model_name = self.config.model
        finish_reason: str | None = None
        usage: dict[str, Any] = {}

        with self._client.stream(
            "POST",
            self._endpoint(),
            headers=headers,
            json=payload,
            timeout=self._timeout(),
        ) as response:
            if response.status_code >= 400:
                body = response.read().decode("utf-8", errors="replace")
                raise self._error_from_response(response.status_code, body, response.headers)

            content_type = response.headers.get("content-type", "").lower()
            if "text/event-stream" not in content_type:
                raw = response.read().decode("utf-8", errors="replace")
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise LLMError(
                        f"The model returned invalid JSON: {exc}",
                        retryable=not state.emitted,
                    ) from exc
                return self._handle_non_stream(data, accumulator, model_name)

            data_lines: list[str] = []

            def dispatch(payload_text: str) -> bool:
                nonlocal model_name, finish_reason, usage
                text = payload_text.strip()
                if not text:
                    return False
                if text == "[DONE]":
                    return True
                try:
                    event = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise LLMError(
                        f"Malformed stream chunk from the model: {exc}",
                        retryable=not state.emitted,
                    ) from exc
                if not isinstance(event, dict):
                    raise LLMError("Malformed stream chunk from the model: expected a JSON object.")
                if event.get("error"):
                    detail = _error_text_from_object(event["error"])
                    raise LLMError(f"Model stream error: {detail or 'unknown error'}")
                if isinstance(event.get("model"), str) and event["model"]:
                    model_name = event["model"]
                if isinstance(event.get("usage"), dict):
                    usage = event["usage"]
                choices = event.get("choices")
                if isinstance(choices, list):
                    for choice in choices:
                        if not isinstance(choice, dict):
                            continue
                        delta = choice.get("delta")
                        if not isinstance(delta, dict):
                            fallback = choice.get("message")
                            delta = fallback if isinstance(fallback, dict) else None
                        if delta:
                            accumulator.add_delta(delta)
                        if choice.get("finish_reason") is not None:
                            finish_reason = str(choice["finish_reason"])
                return False

            done = False
            for line in response.iter_lines():
                if line == "":
                    if data_lines:
                        if dispatch("\n".join(data_lines)):
                            done = True
                            data_lines = []
                            break
                        data_lines = []
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
                elif line.startswith("{"):
                    # Tolerate servers that send one raw JSON object per line.
                    data_lines.append(line)

            if data_lines and not done:
                done = dispatch("\n".join(data_lines))
            if not done and finish_reason is None:
                raise LLMError(
                    "The model stream ended before the response was complete.",
                    retryable=not state.emitted,
                )

            return LLMResponse(
                content="".join(accumulator.content_parts),
                reasoning="".join(accumulator.reasoning_parts),
                tool_calls=accumulator.finish_tool_calls(),
                finish_reason=finish_reason,
                usage=usage,
                model=model_name or None,
            )

    def _handle_non_stream(
        self,
        data: Any,
        accumulator: _ResponseAccumulator,
        model_name: str,
    ) -> LLMResponse:
        if not isinstance(data, dict):
            raise LLMError("The model returned an unexpected response shape.")
        if data.get("error"):
            raise LLMError(f"Model error: {_error_text_from_object(data['error'])}")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError("The model response contained no choices.")
        finish_reason: str | None = None
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if isinstance(message, dict):
                accumulator.add_delta(message)
            if choice.get("finish_reason") is not None:
                finish_reason = str(choice["finish_reason"])
        raw_usage = data.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        model = data.get("model") if isinstance(data.get("model"), str) and data["model"] else model_name
        return LLMResponse(
            content="".join(accumulator.content_parts),
            reasoning="".join(accumulator.reasoning_parts),
            tool_calls=accumulator.finish_tool_calls(),
            finish_reason=finish_reason,
            usage=usage,
            model=model or None,
        )


_ANTHROPIC_STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "refusal": "content_filter",
    "pause_turn": "stop",
}


def _anthropic_finish_reason(raw: Any) -> str | None:
    if raw is None:
        return None
    value = str(raw)
    return _ANTHROPIC_STOP_REASONS.get(value, value)


def _build_tool_call(call_id: str, name: str, raw_arguments: str, index: int) -> ToolCall:
    raw = raw_arguments.strip() or "{}"
    parsed: dict[str, Any] = {}
    parse_error: str | None = None
    try:
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("arguments must be a JSON object")
        parsed = value
    except (json.JSONDecodeError, ValueError) as exc:
        parse_error = str(exc)
    return ToolCall(
        id=call_id or f"call_{index}_{secrets.token_hex(4)}",
        name=name,
        arguments=parsed,
        raw_arguments=raw,
        parse_error=parse_error,
    )


class AnthropicProvider(_BaseHTTPProvider):
    """Anthropic Messages API compatible streaming client (BYOK)."""

    provider_label = "Anthropic-compatible"
    api_version = "2023-06-01"

    def _missing_key_error(self) -> LLMError:
        return LLMError(
            f"No API key found. Set {self.config.api_key_env} or config `api_key`.",
            hint=f"Add your {self.provider_label} API key to {self.config.api_key_env} (environment or .env).",
        )

    def _endpoint(self) -> str:
        base = self.config.base_url.rstrip("/")
        if base.endswith("/messages"):
            return base
        if base.endswith("/v1"):
            return base + "/messages"
        return base + "/v1/messages"

    def _headers(self) -> dict[str, str]:
        api_key = self.config.resolved_api_key()
        if not api_key:
            raise self._missing_key_error()
        return {
            "x-api-key": api_key,
            "anthropic-version": self.api_version,
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": f"pico/{__version__}",
        }

    def _convert_messages(
        self, messages: list[dict[str, Any]]
    ) -> tuple[str, list[dict[str, Any]]]:
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []

        def append_message(role: str, content: Any) -> None:
            if not content:
                return
            if converted and converted[-1]["role"] == role:
                previous = converted[-1]["content"]
                prev_blocks = (
                    [{"type": "text", "text": previous}]
                    if isinstance(previous, str) and previous
                    else previous
                )
                next_blocks = (
                    [{"type": "text", "text": content}]
                    if isinstance(content, str) and content
                    else content
                )
                if isinstance(prev_blocks, list) and isinstance(next_blocks, list):
                    converted[-1]["content"] = prev_blocks + next_blocks
                    return
            if isinstance(content, str):
                converted.append({"role": role, "content": content})
            else:
                converted.append({"role": role, "content": content})

        for message in messages:
            if not isinstance(message, Mapping):
                continue
            role = message.get("role")
            content = message.get("content")
            if role == "system":
                if isinstance(content, str) and content.strip():
                    system_parts.append(content)
                continue
            if role == "user":
                if isinstance(content, (str, list)):
                    append_message("user", content if content else None)
                continue
            if role == "assistant":
                blocks: list[dict[str, Any]] = []
                if isinstance(content, str) and content:
                    blocks.append({"type": "text", "text": content})
                raw_calls = message.get("tool_calls")
                if isinstance(raw_calls, list):
                    for call in raw_calls:
                        if not isinstance(call, Mapping):
                            continue
                        call_id = call.get("id")
                        function = call.get("function")
                        if not isinstance(function, Mapping):
                            continue
                        name = function.get("name")
                        if not isinstance(name, str) or not name:
                            continue
                        raw_arguments = function.get("arguments")
                        try:
                            parsed = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
                        except (json.JSONDecodeError, TypeError):
                            parsed = {}
                        if not isinstance(parsed, dict):
                            parsed = {}
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": call_id if isinstance(call_id, str) and call_id else f"toolu_{secrets.token_hex(6)}",
                                "name": name,
                                "input": parsed,
                            }
                        )
                if blocks:
                    if len(blocks) == 1 and blocks[0]["type"] == "text":
                        append_message("assistant", blocks[0]["text"])
                    else:
                        append_message("assistant", blocks)
                continue
            if role == "tool":
                call_id = message.get("tool_call_id")
                text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                block = {
                    "type": "tool_result",
                    "tool_use_id": call_id if isinstance(call_id, str) and call_id else "",
                    "content": text,
                }
                append_message("user", [block])
        return "\n\n".join(system_parts), converted

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for tool in tools:
            function = tool.get("function") if isinstance(tool, Mapping) else None
            if not isinstance(function, Mapping):
                function = tool if isinstance(tool, Mapping) else None
            if not isinstance(function, Mapping):
                continue
            name = function.get("name")
            if not isinstance(name, str) or not name:
                continue
            parameters = function.get("parameters")
            if not isinstance(parameters, Mapping):
                parameters = {"type": "object", "properties": {}}
            item: dict[str, Any] = {"name": name, "input_schema": dict(parameters)}
            description = function.get("description")
            if isinstance(description, str) and description:
                item["description"] = description
            converted.append(item)
        return converted

    def _payload(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        system, converted = self._convert_messages(messages)
        payload: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "messages": converted,
            "stream": True,
        }
        if system:
            payload["system"] = system
        converted_tools = self._convert_tools(tools)
        if converted_tools:
            payload["tools"] = converted_tools
            payload["tool_choice"] = {"type": "auto"}
        if self.config.temperature is not None:
            payload["temperature"] = self.config.temperature
        return payload

    def _stream_once(
        self,
        payload: dict[str, Any],
        headers: dict[str, str],
        on_text: TextCallback | None,
        on_reasoning: TextCallback | None,
        state: _EmissionState,
    ) -> LLMResponse:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_blocks: dict[int, dict[str, Any]] = {}
        model_name = self.config.model
        finish_reason: str | None = None
        usage: dict[str, Any] = {}

        with self._client.stream(
            "POST",
            self._endpoint(),
            headers=headers,
            json=payload,
            timeout=self._timeout(),
        ) as response:
            if response.status_code >= 400:
                body = response.read().decode("utf-8", errors="replace")
                raise self._error_from_response(response.status_code, body, response.headers)

            content_type = response.headers.get("content-type", "").lower()
            if "text/event-stream" not in content_type:
                raw = response.read().decode("utf-8", errors="replace")
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise LLMError(
                        f"The model returned invalid JSON: {exc}",
                        retryable=not state.emitted,
                    ) from exc
                return self._handle_non_stream(data, model_name, on_text, on_reasoning, state)

            data_lines: list[str] = []
            done = False

            def dispatch(payload_text: str) -> None:
                nonlocal model_name, finish_reason, usage, done
                text = payload_text.strip()
                if not text:
                    return
                try:
                    event = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise LLMError(
                        f"Malformed stream chunk from the model: {exc}",
                        retryable=not state.emitted,
                    ) from exc
                if not isinstance(event, dict):
                    raise LLMError("Malformed stream chunk from the model: expected a JSON object.")
                event_type = event.get("type")
                if event_type == "error" or event.get("error"):
                    detail = _error_text_from_object(event.get("error") or event)
                    raise LLMError(f"Model stream error: {detail or 'unknown error'}")
                if event_type == "message_start":
                    message = event.get("message")
                    if isinstance(message, Mapping):
                        if isinstance(message.get("model"), str) and message["model"]:
                            model_name = message["model"]
                        raw_usage = message.get("usage")
                        if isinstance(raw_usage, Mapping):
                            for key in ("input_tokens", "output_tokens"):
                                value = raw_usage.get(key)
                                if isinstance(value, int) and not isinstance(value, bool):
                                    usage[key] = value
                elif event_type == "content_block_start":
                    index = event.get("index", 0)
                    block = event.get("content_block")
                    if isinstance(block, Mapping):
                        block_type = block.get("type")
                        if block_type == "tool_use":
                            tool_blocks[index] = {
                                "id": block.get("id") if isinstance(block.get("id"), str) else "",
                                "name": block.get("name") if isinstance(block.get("name"), str) else "",
                                "parts": [],
                                "initial": block.get("input") if isinstance(block.get("input"), Mapping) else {},
                            }
                        elif block_type == "text":
                            initial = block.get("text")
                            if isinstance(initial, str) and initial:
                                content_parts.append(initial)
                                state.emitted = True
                                if on_text is not None:
                                    on_text(initial)
                        elif block_type == "thinking":
                            initial = block.get("thinking")
                            if isinstance(initial, str) and initial:
                                reasoning_parts.append(initial)
                                state.emitted = True
                                if on_reasoning is not None:
                                    on_reasoning(initial)
                elif event_type == "content_block_delta":
                    index = event.get("index", 0)
                    delta = event.get("delta")
                    if isinstance(delta, Mapping):
                        delta_type = delta.get("type")
                        if delta_type == "text_delta":
                            chunk = delta.get("text")
                            if isinstance(chunk, str) and chunk:
                                content_parts.append(chunk)
                                state.emitted = True
                                if on_text is not None:
                                    on_text(chunk)
                        elif delta_type == "thinking_delta":
                            chunk = delta.get("thinking")
                            if isinstance(chunk, str) and chunk:
                                reasoning_parts.append(chunk)
                                state.emitted = True
                                if on_reasoning is not None:
                                    on_reasoning(chunk)
                        elif delta_type == "input_json_delta":
                            partial = delta.get("partial_json")
                            if isinstance(partial, str):
                                block_state = tool_blocks.setdefault(
                                    index,
                                    {"id": "", "name": "", "parts": [], "initial": {}},
                                )
                                block_state["parts"].append(partial)
                elif event_type == "message_delta":
                    delta = event.get("delta")
                    if isinstance(delta, Mapping) and delta.get("stop_reason") is not None:
                        finish_reason = _anthropic_finish_reason(delta["stop_reason"])
                    raw_usage = event.get("usage")
                    if isinstance(raw_usage, Mapping):
                        for key in ("input_tokens", "output_tokens"):
                            value = raw_usage.get(key)
                            if isinstance(value, int) and not isinstance(value, bool):
                                usage[key] = value
                elif event_type == "message_stop":
                    done = True

            for line in response.iter_lines():
                if line == "":
                    if data_lines:
                        dispatch("\n".join(data_lines))
                        data_lines = []
                        if done:
                            break
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
                elif line.startswith("{"):
                    data_lines.append(line)

            if data_lines and not done:
                dispatch("\n".join(data_lines))
            if not done and finish_reason is None:
                raise LLMError(
                    "The model stream ended before the response was complete.",
                    retryable=not state.emitted,
                )

            calls: list[ToolCall] = []
            for index in sorted(tool_blocks):
                block_state = tool_blocks[index]
                parts = "".join(block_state.get("parts") or []).strip()
                initial = block_state.get("initial") or {}
                if parts:
                    raw_arguments = parts
                elif initial:
                    raw_arguments = json.dumps(initial, ensure_ascii=False)
                else:
                    raw_arguments = "{}"
                calls.append(
                    _build_tool_call(
                        str(block_state.get("id") or ""),
                        str(block_state.get("name") or ""),
                        raw_arguments,
                        index,
                    )
                )
            return LLMResponse(
                content="".join(content_parts),
                reasoning="".join(reasoning_parts),
                tool_calls=calls,
                finish_reason=finish_reason,
                usage=usage,
                model=model_name or None,
            )

    def _handle_non_stream(
        self,
        data: Any,
        model_name: str,
        on_text: TextCallback | None,
        on_reasoning: TextCallback | None,
        state: _EmissionState,
    ) -> LLMResponse:
        if not isinstance(data, dict):
            raise LLMError("The model returned an unexpected response shape.")
        if data.get("error"):
            raise LLMError(f"Model error: {_error_text_from_object(data['error'])}")
        blocks = data.get("content")
        if not isinstance(blocks, list):
            raise LLMError("The model response contained no content.")
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        calls: list[ToolCall] = []
        for index, block in enumerate(blocks):
            if not isinstance(block, Mapping):
                continue
            block_type = block.get("type")
            if block_type == "text":
                text = block.get("text")
                if isinstance(text, str) and text:
                    content_parts.append(text)
                    state.emitted = True
                    if on_text is not None:
                        on_text(text)
            elif block_type == "thinking":
                thinking = block.get("thinking")
                if isinstance(thinking, str) and thinking:
                    reasoning_parts.append(thinking)
                    state.emitted = True
                    if on_reasoning is not None:
                        on_reasoning(thinking)
            elif block_type == "tool_use":
                raw_input = block.get("input")
                input_value = raw_input if isinstance(raw_input, Mapping) else {}
                calls.append(
                    _build_tool_call(
                        block.get("id") if isinstance(block.get("id"), str) else "",
                        block.get("name") if isinstance(block.get("name"), str) else "",
                        json.dumps(input_value, ensure_ascii=False),
                        index,
                    )
                )
        raw_usage = data.get("usage")
        usage: dict[str, Any] = dict(raw_usage) if isinstance(raw_usage, Mapping) else {}
        model = data.get("model") if isinstance(data.get("model"), str) and data["model"] else model_name
        return LLMResponse(
            content="".join(content_parts),
            reasoning="".join(reasoning_parts),
            tool_calls=calls,
            finish_reason=_anthropic_finish_reason(data.get("stop_reason")),
            usage=usage,
            model=model or None,
        )

def create_provider(
    config: Config,
    *,
    on_retry: RetryCallback | None = None,
    transport: httpx.BaseTransport | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> LLMProvider:
    """Factory for the configured provider (OpenAI or Anthropic compatible)."""
    provider = normalize_provider(config.provider)
    if provider not in SUPPORTED_PROVIDERS:
        raise ConfigError(
            f"Unsupported provider {config.provider!r}. Use one of: {', '.join(SUPPORTED_PROVIDERS)}."
        )
    if provider == "anthropic":
        return AnthropicProvider(config, on_retry=on_retry, transport=transport, sleep=sleep)
    return OpenAICompatibleProvider(config, on_retry=on_retry, transport=transport, sleep=sleep)
