"""LLM provider abstraction and OpenAI-compatible streaming client."""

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

from .. import __version__
from ..config import Config, provider_preset
from ..errors import ConfigError, LLMError
from ..telemetry import get_telemetry, normalize_usage
from .options import RequestOptions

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
        on_first_delta: Callable[[], None] | None = None,
    ) -> None:
        self.on_text = on_text
        self.on_reasoning = on_reasoning
        self.state = state
        self.on_first_delta = on_first_delta
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self._tool_builders: dict[int, _ToolCallBuilder] = {}

    def add_delta(self, delta: Mapping[str, Any]) -> None:
        if self.on_first_delta is not None:
            self.on_first_delta()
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
    supports_request_options = True

    def __init__(
        self,
        config: Config,
        *,
        on_retry: RetryCallback | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        telemetry: Any | None = None,
    ) -> None:
        self.preset = provider_preset(config.provider, config=config)
        self.config = config
        self.provider_label = self.preset.label
        self.on_retry = on_retry
        self._sleep = sleep
        self._telemetry = telemetry
        self._client = httpx.Client(transport=transport, follow_redirects=False)

    def _get_telemetry(self) -> Any:
        return self._telemetry if self._telemetry is not None else get_telemetry()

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
            hint = (
                f"Check {self.config.api_key_env} / .pico/auth.json or run: "
                f"pico auth set {self.config.provider}."
            )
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
        on_first_delta: Callable[[], None] | None = None,
    ) -> LLMResponse:
        raise NotImplementedError

    def _request_model_parameters(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for key in ("max_tokens", "temperature", "reasoning_effort", "tool_choice", "stream"):
            value = payload.get(key)
            if isinstance(value, (str, int, float, bool)):
                params[key] = value
        if isinstance(payload.get("stream_options"), Mapping):
            try:
                params["include_usage"] = bool(payload["stream_options"].get("include_usage"))
            except Exception:
                pass
        return params

    @staticmethod
    def _generation_output(response: LLMResponse) -> dict[str, Any]:
        return {
            "content": response.content,
            "tool_calls": [
                {
                    "id": call.id,
                    "name": call.name,
                    "arguments": call.raw_arguments,
                    "parse_error": call.parse_error,
                }
                for call in response.tool_calls
            ],
            "finish_reason": response.finish_reason,
        }

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        on_text: TextCallback | None = None,
        on_reasoning: TextCallback | None = None,
        options: RequestOptions | None = None,
    ) -> LLMResponse:
        payload = self._payload(messages, tools)
        headers = self._headers(options)
        attempts = self.config.max_retries + 1
        telemetry = self._get_telemetry()
        telemetry_active = bool(getattr(telemetry, "active", False))
        model_name = str(payload.get("model") or self.config.model)
        provider_name = str(getattr(self.config, "provider", "") or "")
        model_params = self._request_model_parameters(payload)
        base_metadata = {
            "provider": provider_name,
            "base_url": str(getattr(self.config, "base_url", "") or ""),
            "tool_count": len(tools or []),
            "message_count": len(messages or []),
            "max_retries": max(0, int(self.config.max_retries)),
        }

        for attempt in range(1, attempts + 1):
            state = _EmissionState()
            if not telemetry_active:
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
                continue

            attempt_started = time.monotonic()
            first_token_mono: float | None = None
            first_token_wall: datetime | None = None

            def mark_first_delta() -> None:
                nonlocal first_token_mono, first_token_wall
                if first_token_mono is None:
                    first_token_mono = time.monotonic()
                    first_token_wall = datetime.now(timezone.utc)

            def traced_text(delta: str) -> None:
                mark_first_delta()
                if on_text is not None:
                    on_text(delta)

            def traced_reasoning(delta: str) -> None:
                mark_first_delta()
                if on_reasoning is not None:
                    on_reasoning(delta)

            attempt_metadata = {
                **base_metadata,
                "attempt": attempt,
                "max_attempts": attempts,
            }
            try:
                with telemetry.observation(
                    "llm.generation",
                    as_type="generation",
                    input={"messages": messages, "tools": tools},
                    metadata=attempt_metadata,
                    model=model_name,
                    model_parameters=model_params,
                ) as observation:
                    response = self._stream_once(
                        payload,
                        headers,
                        traced_text,
                        traced_reasoning,
                        state,
                        on_first_delta=mark_first_delta,
                    )
                    elapsed = time.monotonic() - attempt_started
                    metadata_update: dict[str, Any] = {
                        "finish_reason": response.finish_reason,
                        "response_model": response.model or model_name,
                        "duration_ms": round(elapsed * 1000, 2),
                        "reasoning_chars": len(response.reasoning or ""),
                    }
                    if first_token_mono is not None:
                        metadata_update["time_to_first_token_ms"] = round(
                            max(0.0, (first_token_mono - attempt_started)) * 1000, 2
                        )
                    observation.update(
                        output=self._generation_output(response),
                        metadata=metadata_update,
                        model=response.model or model_name,
                        usage_details=normalize_usage(response.usage),
                        completion_start_time=first_token_wall,
                    )
                    return response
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
        telemetry: Any | None = None,
    ) -> None:
        super().__init__(
            config,
            on_retry=on_retry,
            transport=transport,
            sleep=sleep,
            telemetry=telemetry,
        )
        self.session_id = self._new_session_id()

    @staticmethod
    def _new_session_id() -> str:
        return "ses_" + secrets.token_hex(13)

    def new_session(self) -> None:
        self.session_id = self._new_session_id()

    def _missing_key_error(self) -> LLMError:
        setup = f"Set {self.config.api_key_env} or run:\npico auth set {self.config.provider}"
        return LLMError(
            f"No API key found for {self.provider_label}.\n\n{setup}",
            hint=f"Set {self.config.api_key_env} or run: pico auth set {self.config.provider}",
        )

    def _endpoint(self) -> str:
        base = self.config.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    @staticmethod
    def _set_header(headers: dict[str, str], name: str, value: str) -> None:
        lowered = name.lower()
        for existing in [key for key in headers if key.lower() == lowered]:
            del headers[existing]
        headers[name] = value

    def _headers(self, options: RequestOptions | None = None) -> dict[str, str]:
        headers: dict[str, str] = {}
        if options is not None:
            custom_headers = (*self.preset.headers, *options.header_items())
            if options.api_key:
                headers["Authorization"] = f"Bearer {options.api_key}"
            elif options.requires_auth and not any(
                name.lower() == "authorization" for name, _value in custom_headers
            ):
                raise self._missing_key_error()
        else:
            # Compatibility path for direct provider construction/tests. The
            # CLI and agent runtime use ModelRuntime and pass RequestOptions.
            api_key = self.config.resolved_api_key()
            if not api_key and self.preset.requires_api_key:
                raise self._missing_key_error()
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            custom_headers = self.preset.headers
        headers["Content-Type"] = "application/json"
        headers["Accept"] = "text/event-stream"
        headers["User-Agent"] = f"pico/{__version__}"
        for name, value in custom_headers:
            if isinstance(name, str) and name and isinstance(value, str):
                self._set_header(headers, name, value)
        if self.config.provider == "opencode-go":
            self._set_header(headers, "x-opencode-session", self.session_id)
        return headers

    def _payload(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": True,
            "max_tokens": self.config.max_tokens,
        }
        if self.preset.include_usage:
            payload["stream_options"] = {"include_usage": True}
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
        on_first_delta: Callable[[], None] | None = None,
    ) -> LLMResponse:
        accumulator = _ResponseAccumulator(
            on_text=on_text,
            on_reasoning=on_reasoning,
            state=state,
            on_first_delta=on_first_delta,
        )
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


def create_provider(
    config: Config,
    *,
    on_retry: RetryCallback | None = None,
    transport: httpx.BaseTransport | None = None,
    sleep: Callable[[float], None] = time.sleep,
    telemetry: Any | None = None,
) -> LLMProvider:
    """Factory for the configured provider preset (built-in or configured)."""
    try:
        provider_preset(config.provider, config=config)
    except ConfigError:
        raise
    return OpenAICompatibleProvider(
        config,
        on_retry=on_retry,
        transport=transport,
        sleep=sleep,
        telemetry=telemetry,
    )


__all__ = [
    "LLMProvider",
    "LLMResponse",
    "OpenAICompatibleProvider",
    "RequestOptions",
    "RetryCallback",
    "TextCallback",
    "ToolCall",
    "create_provider",
]
