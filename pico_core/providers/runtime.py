"""Model runtime: credential resolution and prepared request options.

``ModelRuntime`` is the boundary between the agent loop and an
OpenAI-compatible transport. It identifies the selected provider, resolves its
credential (environment/.env, then ``.pico/auth.json``) without exposing it to
the loop, prepares authentication/custom headers, and hands a
:class:`~pico_core.providers.adapter.ProviderRequest` carrying
:class:`RequestOptions` to the shared HTTP adapter.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..config import Config, provider_preset
from ..credentials import (
    CredentialStoreError,
    ResolvedCredential,
    missing_credential_error_message,
    resolve_config_credential,
)
from ..errors import LLMError
from .adapter import OpenAICompatibleAdapter, ProviderRequest
from .llm import LLMProvider, LLMResponse, RetryCallback, TextCallback, create_provider
from .options import RequestOptions

_ENV_REF_RE = re.compile(r"^\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?$")


class ModelRuntime(LLMProvider):
    """Provider-aware request preparation and authenticated transport facade."""

    def __init__(
        self,
        config: Config,
        workspace: Path | str | None = None,
        *,
        adapter: OpenAICompatibleAdapter | None = None,
        transport: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
        telemetry: Any | None = None,
        on_retry: RetryCallback | None = None,
        env: Mapping[str, str] | None = None,
        provider: LLMProvider | None = None,
    ) -> None:
        self.config = config
        self.workspace = (
            Path(workspace).expanduser().resolve()
            if workspace is not None
            else Path.cwd().resolve()
        )
        self.adapter = adapter or OpenAICompatibleAdapter()
        self._env = env
        self._on_retry = on_retry
        if provider is None:
            provider = create_provider(
                config,
                on_retry=on_retry,
                transport=transport,
                sleep=sleep,
                telemetry=telemetry,
            )
        elif on_retry is not None and hasattr(provider, "on_retry"):
            setattr(provider, "on_retry", on_retry)
        self._provider = provider

    def __getattr__(self, name: str) -> Any:
        return getattr(self._provider, name)

    @property
    def provider(self) -> LLMProvider:
        return self._provider

    @property
    def provider_label(self) -> str:
        label = getattr(self._provider, "provider_label", None)
        if isinstance(label, str) and label:
            return label
        try:
            return provider_preset(self.config.provider, config=self.config).label
        except Exception:
            return str(self.config.provider)

    @property
    def on_retry(self) -> RetryCallback | None:
        return self._on_retry

    @on_retry.setter
    def on_retry(self, value: RetryCallback | None) -> None:
        self._on_retry = value
        if hasattr(self._provider, "on_retry"):
            setattr(self._provider, "on_retry", value)

    def _env_map(self, env: Mapping[str, str] | None = None) -> Mapping[str, str]:
        if env is not None:
            return env
        if self._env is not None:
            return self._env
        return os.environ

    def resolve_credential(
        self, *, env: Mapping[str, str] | None = None
    ) -> ResolvedCredential:
        """Resolve the selected provider credential without leaking it."""
        return resolve_config_credential(
            self.config,
            self.workspace,
            env=self._env_map(env),
        )

    def _resolve_header_value(
        self, value: str, env: Mapping[str, str]
    ) -> str | None:
        match = _ENV_REF_RE.fullmatch(value.strip())
        if not match:
            return value
        resolved = env.get(match.group(1))
        if resolved is None:
            return None
        resolved = resolved.strip()
        return resolved or None

    def prepare_request_options(
        self, *, require_credentials: bool = True
    ) -> RequestOptions:
        """Resolve provider credentials and build per-request transport options."""
        preset = provider_preset(self.config.provider, config=self.config)
        env_name = str(
            getattr(self.config, "api_key_env", "") or preset.api_key_env or ""
        ).strip()
        try:
            credential = self.resolve_credential()
        except CredentialStoreError as exc:
            raise LLMError(
                f"Could not read stored credentials: {exc}",
                hint=(
                    f"Fix or remove .pico/auth.json, or set {env_name}."
                    if env_name
                    else "Fix or remove .pico/auth.json."
                ),
            ) from exc
        if not credential.found and preset.requires_api_key and require_credentials:
            message, hint = missing_credential_error_message(
                provider=preset.name,
                provider_label=preset.label,
                api_key_env=env_name,
            )
            raise LLMError(message, hint=hint)
        env = self._env_map()
        headers: list[tuple[str, str]] = []
        for name, raw_value in preset.headers:
            value = self._resolve_header_value(raw_value, env)
            if value is not None:
                headers.append((name, value))
        return RequestOptions(
            provider=preset.name,
            provider_label=preset.label,
            base_url=str(self.config.base_url or preset.base_url),
            api_key=credential.api_key,
            headers=tuple(headers),
            include_usage=preset.include_usage,
            credential_source=credential.source,
            requires_auth=bool(preset.requires_api_key),
        )

    def build_request(
        self,
        messages: Sequence[Any],
        system_prompt: str,
        tools: Sequence[Any],
        *,
        options: RequestOptions | None = None,
    ) -> ProviderRequest:
        """Build a provider request with prepared auth options attached."""
        prepared = options if options is not None else self.prepare_request_options()
        return self.adapter.build_request(
            messages, system_prompt, tools, options=prepared
        )

    def prepare_request(
        self,
        messages: Sequence[Any],
        system_prompt: str,
        tools: Sequence[Any],
    ) -> ProviderRequest:
        """Alias for :meth:`build_request` with freshly resolved credentials."""
        return self.build_request(messages, system_prompt, tools)

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        on_text: TextCallback | None = None,
        on_reasoning: TextCallback | None = None,
        options: RequestOptions | None = None,
    ) -> LLMResponse:
        prepared = options if options is not None else self.prepare_request_options()
        if getattr(self._provider, "supports_request_options", False):
            return self._provider.stream_chat(  # type: ignore[call-arg]
                messages,
                tools,
                on_text=on_text,
                on_reasoning=on_reasoning,
                options=prepared,
            )
        return self._provider.stream_chat(
            messages,
            tools,
            on_text=on_text,
            on_reasoning=on_reasoning,
        )

    def new_session(self) -> None:
        self._provider.new_session()

    def close(self) -> None:
        self._provider.close()


__all__ = ["ModelRuntime", "RequestOptions"]
