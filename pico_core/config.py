"""Configuration loading, validation, and environment/CLI precedence."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlparse

from .errors import ConfigError

@dataclass(frozen=True)
class ModelOption:
    """One selectable model preset."""

    id: str
    label: str
    context_window: int
    max_output_tokens: int
    reasoning: bool = False


@dataclass(frozen=True)
class ProviderPreset:
    """Provider settings and model options (built-in or configured)."""

    name: str
    label: str
    base_url: str
    api_key_env: str
    models: tuple[ModelOption, ...]
    api_key: str | None = field(default=None, repr=False)
    headers: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    include_usage: bool = True
    configured: bool = False
    default_model_id: str = ""

    @property
    def default_model(self) -> str:
        if self.default_model_id:
            return self.default_model_id
        return self.models[0].id if self.models else ""

    @property
    def requires_api_key(self) -> bool:
        if not self.configured:
            return True
        return bool(self.api_key_env or self.api_key)


# Hardcoded model catalog for now. Ordered from lightweight/low-output to
# heavier/higher-output options.
PROVIDER_PRESETS: dict[str, ProviderPreset] = {
    "openai": ProviderPreset(
        name="openai",
        label="OpenAI-compatible",
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        models=(
            ModelOption("gpt-4o-mini", "Fast · low cost", 128_000, 16_384),
            ModelOption("gpt-4o", "General · balanced", 128_000, 16_384),
            ModelOption("gpt-4.1-mini", "Long context · low cost", 1_047_576, 32_768),
            ModelOption("gpt-4.1", "Long context · flagship", 1_047_576, 32_768),
            ModelOption("o3", "Reasoning · high output", 200_000, 100_000),
        ),
    ),
    "openrouter": ProviderPreset(
        name="openrouter",
        label="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        models=(
            ModelOption("meta-llama/llama-3.1-8b-instruct", "Fast · low cost", 131_072, 4_096),
            ModelOption("google/gemini-2.0-flash-001", "Fast · large context", 1_048_576, 8_192),
            ModelOption("openai/gpt-4o-mini", "General · low cost", 128_000, 16_384),
            ModelOption("openai/o3", "Reasoning · high output", 200_000, 100_000),
        ),
    ),
    "opencode-go": ProviderPreset(
        name="opencode-go",
        label="OpenCode Go",
        base_url="https://opencode.ai/inference/go/openai/v1",
        api_key_env="OPENCODE_API_KEY",
        models=(
            ModelOption("deepseek-v4.1-flash", "Balanced · default", 128_000, 16_384),
            ModelOption("deepseek-v4.1-flash-fast", "Fast · low cost", 128_000, 8_192),
            ModelOption("deepseek-v4.1-pro", "Reasoning · high output", 200_000, 64_000),
        ),
    ),
}
PROVIDER_ALIASES = {
    "openai-compatible": "openai",
    "open-router": "openrouter",
    "opencode": "opencode-go",
}
SUPPORTED_PROVIDERS = tuple(PROVIDER_PRESETS)
DEFAULT_PROVIDER = "opencode-go"
DEFAULT_MODEL = PROVIDER_PRESETS[DEFAULT_PROVIDER].default_model
DEFAULT_BASE_URL = PROVIDER_PRESETS[DEFAULT_PROVIDER].base_url
DEFAULT_API_KEY_ENV = PROVIDER_PRESETS[DEFAULT_PROVIDER].api_key_env

USER_CONFIG_PATH = Path.home() / ".config" / "pico" / "config.json"
USER_ENV_PATH = Path.home() / ".config" / "pico" / ".env"
PROJECT_CONFIG_REL = Path(".pico") / "config.json"
WORKSPACE_ENV_NAME = ".env"

_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

REASONING_EFFORTS = ("low", "medium", "high", "max")
APPROVAL_POLICIES = ("ask", "auto")


def normalize_provider(value: str) -> str:
    key = value.strip().lower()
    return PROVIDER_ALIASES.get(key, key)


def _default_key_env(provider_name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", provider_name).strip("_").upper() or "PROVIDER"
    return f"{cleaned}_API_KEY"


_PROVIDER_CONFIG_FIELDS = {
    "name",
    "label",
    "baseUrl",
    "base_url",
    "apiKeyEnv",
    "api_key_env",
    "apiKey",
    "api_key",
    "models",
    "defaultModel",
    "default_model",
    "headers",
    "includeUsage",
    "include_usage",
}
_MODEL_CONFIG_FIELDS = {
    "id",
    "model",
    "name",
    "label",
    "contextWindow",
    "context_window",
    "maxOutputTokens",
    "max_output_tokens",
    "reasoning",
    "supports_reasoning",
    "reasoning_supported",
}
_ENV_REF_RE = re.compile(r"^\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?$")
_HEADER_NAME_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")


def _provider_field(data: Mapping[str, Any], camel: str, snake: str, default: Any = None) -> Any:
    if camel in data:
        return data[camel]
    if snake in data:
        return data[snake]
    return default


def _parse_model_config(raw: Any, provider_name: str) -> ModelOption:
    if isinstance(raw, str):
        model_id = raw.strip()
        if not model_id:
            raise ConfigError(f"Provider {provider_name!r} contains an empty model ID.")
        return ModelOption(model_id, model_id, 128_000, 16_384)
    if not isinstance(raw, Mapping):
        raise ConfigError(
            f"Provider {provider_name!r} models entries must be strings or objects."
        )
    unknown = sorted(set(raw) - _MODEL_CONFIG_FIELDS)
    if unknown:
        raise ConfigError(
            f"Unknown model field(s) for provider {provider_name!r}: {', '.join(unknown)}"
        )
    model_id = raw.get("id", raw.get("model"))
    if not isinstance(model_id, str) or not model_id.strip():
        raise ConfigError(f"Provider {provider_name!r} model requires a non-empty id.")
    label = raw.get("name", raw.get("label", model_id.strip()))
    if not isinstance(label, str) or not label.strip():
        label = model_id.strip()
    context_window = _provider_field(raw, "contextWindow", "context_window", 128_000)
    max_output = _provider_field(raw, "maxOutputTokens", "max_output_tokens", 16_384)
    if not _is_int(context_window) or context_window < 1:
        raise ConfigError(
            f"Provider {provider_name!r} model {model_id!r} contextWindow must be a positive integer."
        )
    if not _is_int(max_output) or max_output < 1:
        raise ConfigError(
            f"Provider {provider_name!r} model {model_id!r} maxOutputTokens must be a positive integer."
        )
    reasoning = raw.get(
        "reasoning",
        raw.get("supports_reasoning", raw.get("reasoning_supported", False)),
    )
    if not isinstance(reasoning, bool):
        raise ConfigError(
            f"Provider {provider_name!r} model {model_id!r} reasoning must be true or false."
        )
    return ModelOption(
        id=model_id.strip(),
        label=label.strip(),
        context_window=context_window,
        max_output_tokens=max_output,
        reasoning=reasoning,
    )


def parse_provider_presets(raw: Any) -> dict[str, ProviderPreset]:
    """Parse configured ``providers`` JSON/YAML-like mappings into presets."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ConfigError("providers must be a mapping of provider names to configuration objects.")
    result: dict[str, ProviderPreset] = {}
    for raw_name, entry in raw.items():
        if isinstance(entry, ProviderPreset):
            name = normalize_provider(str(raw_name))
            result[name] = entry
            continue
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ConfigError("Provider names must be non-empty strings.")
        name = normalize_provider(raw_name)
        if not name:
            raise ConfigError("Provider names must be non-empty strings.")
        if not isinstance(entry, Mapping):
            raise ConfigError(f"Provider {raw_name!r} configuration must be an object.")
        unknown = sorted(set(entry) - _PROVIDER_CONFIG_FIELDS)
        if unknown:
            raise ConfigError(
                f"Unknown field(s) for provider {raw_name!r}: {', '.join(unknown)}"
            )
        builtin = PROVIDER_PRESETS.get(name)
        default_base_url = builtin.base_url if builtin is not None else ""
        base_url = _provider_field(entry, "baseUrl", "base_url", default_base_url)
        if not isinstance(base_url, str) or not base_url.strip():
            raise ConfigError(f"Provider {raw_name!r} requires a non-empty baseUrl.")
        base_url = base_url.strip().rstrip("/")
        parsed_url = urlparse(base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ConfigError(f"Provider {raw_name!r} baseUrl must be an http(s) URL.")
        default_env_name = builtin.api_key_env if builtin is not None else ""
        env_name = _provider_field(entry, "apiKeyEnv", "api_key_env", default_env_name)
        if env_name is None:
            env_name = ""
        if not isinstance(env_name, str):
            raise ConfigError(f"Provider {raw_name!r} apiKeyEnv must be a string.")
        env_name = env_name.strip()
        api_key_value = _provider_field(entry, "apiKey", "api_key", None)
        api_key: str | None = None
        if api_key_value is not None:
            if not isinstance(api_key_value, str):
                raise ConfigError(f"Provider {raw_name!r} apiKey must be a string.")
            key_text = api_key_value.strip()
            ref_match = _ENV_REF_RE.fullmatch(key_text)
            if ref_match:
                ref_name = ref_match.group(1)
                if env_name and env_name != ref_name:
                    raise ConfigError(
                        f"Provider {raw_name!r} apiKey references {ref_name!r} but apiKeyEnv is {env_name!r}."
                    )
                env_name = ref_name
                key_text = ""
            if key_text and not ref_match:
                api_key = key_text
        if env_name and not _ENV_KEY_RE.fullmatch(env_name):
            raise ConfigError(
                f"Provider {raw_name!r} apiKeyEnv must be a valid environment variable name."
            )
        if "models" in entry and entry.get("models") is not None:
            raw_models = entry.get("models")
            if not isinstance(raw_models, (list, tuple)):
                raise ConfigError(f"Provider {raw_name!r} models must be a list.")
            models: list[ModelOption] = []
            seen_models: set[str] = set()
            for item in raw_models:
                option = _parse_model_config(item, raw_name)
                if option.id in seen_models:
                    raise ConfigError(
                        f"Provider {raw_name!r} has duplicate model id {option.id!r}."
                    )
                seen_models.add(option.id)
                models.append(option)
        elif builtin is not None:
            models = list(builtin.models)
            seen_models = {option.id for option in models}
        else:
            models = []
            seen_models = set()
        default_default_model = builtin.default_model if builtin is not None and not builtin.default_model_id else ""
        default_model = _provider_field(entry, "defaultModel", "default_model", default_default_model)
        if default_model is None:
            default_model = ""
        if not isinstance(default_model, str):
            raise ConfigError(f"Provider {raw_name!r} defaultModel must be a string.")
        default_model = default_model.strip()
        if default_model and models and default_model not in seen_models:
            raise ConfigError(
                f"Provider {raw_name!r} defaultModel {default_model!r} is not in its models list."
            )
        headers_raw = entry.get("headers", {})
        if headers_raw is None:
            headers_raw = {}
        if not isinstance(headers_raw, Mapping):
            raise ConfigError(f"Provider {raw_name!r} headers must be an object.")
        headers: dict[str, str] = {}
        for header_name, header_value in headers_raw.items():
            if not isinstance(header_name, str) or not _HEADER_NAME_RE.fullmatch(header_name.strip()):
                raise ConfigError(f"Provider {raw_name!r} has an invalid header name.")
            if not isinstance(header_value, str) or any(ch in header_value for ch in "\r\n"):
                raise ConfigError(
                    f"Provider {raw_name!r} header {header_name!r} value must be a single-line string."
                )
            headers[header_name.strip()] = header_value.strip()
        default_include_usage = builtin.include_usage if builtin is not None else True
        include_usage = _provider_field(entry, "includeUsage", "include_usage", default_include_usage)
        if not isinstance(include_usage, bool):
            raise ConfigError(f"Provider {raw_name!r} includeUsage must be true or false.")
        label = entry.get("label", entry.get("name", builtin.label if builtin is not None else raw_name.strip()))
        if not isinstance(label, str) or not label.strip():
            label = raw_name.strip()
        result[name] = ProviderPreset(
            name=name,
            label=label.strip(),
            base_url=base_url,
            api_key_env=env_name,
            models=tuple(models),
            api_key=api_key,
            headers=tuple(headers.items()),
            include_usage=include_usage,
            configured=True,
            default_model_id=default_model,
        )
    return result


def effective_provider_presets(config: "Config | None" = None) -> dict[str, ProviderPreset]:
    """Return built-in providers plus configured providers (configured override)."""
    presets: dict[str, ProviderPreset] = dict(PROVIDER_PRESETS)
    if config is not None and config.providers:
        configured = config.providers
        if not isinstance(configured, Mapping) or any(
            not isinstance(value, ProviderPreset) for value in configured.values()
        ):
            configured = parse_provider_presets(configured)
        for name, preset in configured.items():
            if isinstance(preset, ProviderPreset):
                presets[normalize_provider(name)] = preset
    return presets


def provider_preset(provider: str, config: "Config | None" = None) -> ProviderPreset:
    name = normalize_provider(provider)
    presets = effective_provider_presets(config)
    preset = presets.get(name)
    if preset is None:
        raise ConfigError(
            f"Unsupported provider {provider!r}. Use one of: {', '.join(presets)}."
        )
    return preset


def apply_provider_preset(
    config: "Config", provider: str, *, model: str | None = None
) -> ProviderPreset:
    """Switch config to a provider preset and its default/base model."""
    preset = provider_preset(provider, config=config)
    config.provider = preset.name
    config.base_url = preset.base_url
    config.api_key_env = preset.api_key_env or _default_key_env(preset.name)
    if model is None:
        config.model = preset.default_model
    else:
        option = model_option(model, preset.name, config=config)
        if preset.configured and preset.models and option is None:
            raise ConfigError(
                f"Model {model!r} is not available for provider {preset.name!r}. "
                f"Available: {', '.join(item.id for item in preset.models)}."
            )
        config.model = option.id if option is not None else model.strip()
    config.api_key = None
    try:
        setattr(config, "_api_key_explicit", False)
    except Exception:
        pass
    return preset


def model_option(
    model_id: str, provider: str | None = None, *, config: "Config | None" = None
) -> ModelOption | None:
    """Find a catalog model by ID, optionally restricted to one provider."""
    presets = effective_provider_presets(config)
    names = (normalize_provider(provider),) if provider else tuple(presets)
    for name in names:
        preset = presets.get(name)
        if preset is None:
            continue
        for option in preset.models:
            if option.id == model_id:
                return option
    return None


def find_model_provider(model_id: str, *, config: "Config | None" = None) -> str | None:
    for provider, preset in effective_provider_presets(config).items():
        if any(option.id == model_id for option in preset.models):
            return provider
    return None


@dataclass
class Config:
    """All tunable settings for one Pico session."""

    provider: str = DEFAULT_PROVIDER
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL
    # Extra OpenAI-compatible provider definitions from config. Credentials
    # never belong here; reference an env var (``${VAR}``) or use auth.json.
    providers: dict[str, ProviderPreset] = field(default_factory=dict)

    # Legacy credential fallback. Prefer the environment variable or
    # .pico/auth.json; inline values remain supported for compatibility.
    api_key_env: str = DEFAULT_API_KEY_ENV
    api_key: str | None = field(default=None, repr=False)

    # Generation
    reasoning_effort: str | None = None
    max_tokens: int = 16384
    temperature: float | None = None

    # Agent loop and transport
    max_steps: int = 30
    max_retries: int = 4
    retry_base_delay: float = 1.0
    timeout: float = 300.0
    shell_timeout: float = 120.0

    # Behaviour
    approval: str = "ask"
    show_reasoning: bool = True
    send_reasoning: bool = True
    max_context_tokens: int = 128_000
    extra_ignore_dirs: tuple[str, ...] = ()

    # Repository intelligence (filesystem-based, optional)
    repository_intelligence: bool = True
    repository_intelligence_auto_init: bool = False
    repository_intelligence_lazy_refresh: bool = False
    repository_intelligence_max_agents: int = 3
    repository_intelligence_ignore_dirs: tuple[str, ...] = ()
    repository_intelligence_ignore_patterns: tuple[str, ...] = ()
    repository_intelligence_context_tokens: int = 1600
    repository_intelligence_use_agents: bool = True

    # End-to-end telemetry (Langfuse credentials live in .pico/auth.json)
    telemetry_enabled: bool = True
    telemetry_provider: str = "langfuse"
    telemetry_environment: str = "development"
    telemetry_capture_input: bool = True
    telemetry_capture_output: bool = True
    telemetry_flush_at_exit: bool = True

    # Markdown skills (discovered from .pico/skills and ~/.pico/skills)
    skills_enabled: bool = True
    extra_skill_dirs: tuple[str, ...] = ()

    # Compaction and durable memory
    compaction_enabled: bool = True
    compaction_trigger_threshold: float = 0.80
    compaction_reserve_tokens: int = 8192
    compaction_keep_recent_tokens: int = 16_000
    memory_enabled: bool = True
    memory_context_tokens: int = 800

    # Release update checks and notifications
    updates_enabled: bool = True
    updates_channel: str = "stable"
    updates_check_on_startup: bool = True
    updates_check_interval_hours: int = 24
    updates_notify_on_new_release: bool = True

    def resolved_api_key(self, env: Mapping[str, str] | None = None) -> str | None:
        source = os.environ if env is None else env
        key = self.api_key or source.get(self.api_key_env) or ""
        key = key.strip()
        return key or None

    def public_dict(self) -> dict[str, Any]:
        """Serializable view that never exposes API keys or auth headers."""
        data: dict[str, Any] = {}
        for field_info in fields(self):
            value = getattr(self, field_info.name)
            if field_info.name == "api_key":
                value = "***" if value else None
            elif field_info.name == "providers":
                raw_providers = getattr(self, "providers", {}) or {}
                if isinstance(raw_providers, Mapping) and any(
                    not isinstance(item, ProviderPreset) for item in raw_providers.values()
                ):
                    raw_providers = parse_provider_presets(raw_providers)
                value = {
                    name: _provider_public_dict(preset)
                    for name, preset in raw_providers.items()
                }
            elif isinstance(value, tuple):
                value = list(value)
            data[field_info.name] = value
        return data


def _provider_public_dict(preset: ProviderPreset) -> dict[str, Any]:
    headers: dict[str, str] = {}
    for name, value in preset.headers:
        lowered = name.lower()
        if lowered in {"authorization", "proxy-authorization", "x-api-key", "api-key"} or any(
            marker in lowered for marker in ("token", "secret", "key", "auth")
        ):
            headers[name] = "***"
        else:
            headers[name] = value
    return {
        "name": preset.name,
        "label": preset.label,
        "baseUrl": preset.base_url,
        "apiKeyEnv": preset.api_key_env,
        "apiKey": "***" if preset.api_key else None,
        "models": [
            {
                "id": option.id,
                "label": option.label,
                "contextWindow": option.context_window,
                "maxOutputTokens": option.max_output_tokens,
                "reasoning": option.reasoning,
            }
            for option in preset.models
        ],
        "defaultModel": preset.default_model,
        "headers": headers,
        "includeUsage": preset.include_usage,
        "configured": preset.configured,
    }


_CONFIG_FIELDS = {field_info.name for field_info in fields(Config)}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _parse_bool(name: str, raw: str) -> bool:
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{name} must be true or false, got {raw!r}.")


def _parse_int(name: str, raw: str) -> int:
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}.") from exc


def _parse_float(name: str, raw: str) -> float:
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}.") from exc


def _parse_optional_float(name: str, raw: str) -> float | None:
    value = raw.strip().lower()
    if value in {"", "none", "null", "off"}:
        return None
    return _parse_float(name, raw)


def _parse_effort(name: str, raw: str) -> str | None:
    value = raw.strip().lower()
    if value in {"", "none", "null", "off", "false"}:
        return None
    return value


def _parse_list(name: str, raw: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def _parse_text(name: str, raw: str) -> str:
    value = raw.strip()
    if not value:
        raise ConfigError(f"{name} cannot be empty.")
    return value


_ENV_SPECS: tuple[tuple[str, str, Callable[[str, str], Any]], ...] = (
    ("PICO_PROVIDER", "provider", _parse_text),
    ("PICO_MODEL", "model", _parse_text),
    ("PICO_BASE_URL", "base_url", _parse_text),
    ("PICO_API_KEY_ENV", "api_key_env", _parse_text),
    ("PICO_REASONING_EFFORT", "reasoning_effort", _parse_effort),
    ("PICO_MAX_TOKENS", "max_tokens", _parse_int),
    ("PICO_TEMPERATURE", "temperature", _parse_optional_float),
    ("PICO_MAX_STEPS", "max_steps", _parse_int),
    ("PICO_MAX_RETRIES", "max_retries", _parse_int),
    ("PICO_RETRY_BASE_DELAY", "retry_base_delay", _parse_float),
    ("PICO_TIMEOUT", "timeout", _parse_float),
    ("PICO_SHELL_TIMEOUT", "shell_timeout", _parse_float),
    ("PICO_APPROVAL", "approval", _parse_text),
    ("PICO_SHOW_REASONING", "show_reasoning", _parse_bool),
    ("PICO_SEND_REASONING", "send_reasoning", _parse_bool),
    ("PICO_MAX_CONTEXT_TOKENS", "max_context_tokens", _parse_int),
    ("PICO_EXTRA_IGNORE_DIRS", "extra_ignore_dirs", _parse_list),
    ("PICO_REPOSITORY_INTELLIGENCE", "repository_intelligence", _parse_bool),
    ("PICO_REPOSITORY_INTELLIGENCE_AUTO_INIT", "repository_intelligence_auto_init", _parse_bool),
    ("PICO_REPOSITORY_INTELLIGENCE_LAZY_REFRESH", "repository_intelligence_lazy_refresh", _parse_bool),
    ("PICO_REPOSITORY_INTELLIGENCE_MAX_AGENTS", "repository_intelligence_max_agents", _parse_int),
    ("PICO_REPOSITORY_INTELLIGENCE_IGNORE_DIRS", "repository_intelligence_ignore_dirs", _parse_list),
    ("PICO_REPOSITORY_INTELLIGENCE_IGNORE_PATTERNS", "repository_intelligence_ignore_patterns", _parse_list),
    ("PICO_REPOSITORY_INTELLIGENCE_CONTEXT_TOKENS", "repository_intelligence_context_tokens", _parse_int),
    ("PICO_REPOSITORY_INTELLIGENCE_USE_AGENTS", "repository_intelligence_use_agents", _parse_bool),
    ("PICO_SKILLS_ENABLED", "skills_enabled", _parse_bool),
    ("PICO_EXTRA_SKILL_DIRS", "extra_skill_dirs", _parse_list),
    ("PICO_COMPACTION_ENABLED", "compaction_enabled", _parse_bool),
    ("PICO_COMPACTION_TRIGGER_THRESHOLD", "compaction_trigger_threshold", _parse_float),
    ("PICO_COMPACTION_RESERVE_TOKENS", "compaction_reserve_tokens", _parse_int),
    ("PICO_COMPACTION_KEEP_RECENT_TOKENS", "compaction_keep_recent_tokens", _parse_int),
    ("PICO_MEMORY_ENABLED", "memory_enabled", _parse_bool),
    ("PICO_MEMORY_CONTEXT_TOKENS", "memory_context_tokens", _parse_int),
    ("PICO_UPDATES_ENABLED", "updates_enabled", _parse_bool),
    ("PICO_UPDATES_CHANNEL", "updates_channel", _parse_text),
    ("PICO_UPDATES_CHECK_ON_STARTUP", "updates_check_on_startup", _parse_bool),
    ("PICO_UPDATES_CHECK_INTERVAL_HOURS", "updates_check_interval_hours", _parse_int),
    ("PICO_UPDATES_NOTIFY_ON_NEW_RELEASE", "updates_notify_on_new_release", _parse_bool),
    ("PICO_TELEMETRY_ENABLED", "telemetry_enabled", _parse_bool),
    ("PICO_TELEMETRY_PROVIDER", "telemetry_provider", _parse_text),
    ("PICO_TELEMETRY_ENVIRONMENT", "telemetry_environment", _parse_text),
    ("PICO_TELEMETRY_CAPTURE_INPUT", "telemetry_capture_input", _parse_bool),
    ("PICO_TELEMETRY_CAPTURE_OUTPUT", "telemetry_capture_output", _parse_bool),
    ("PICO_TELEMETRY_FLUSH_AT_EXIT", "telemetry_flush_at_exit", _parse_bool),
)


def _env_overrides(env: Mapping[str, str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for env_name, field_name, parser in _ENV_SPECS:
        if env_name in env and env[env_name] != "":
            overrides[field_name] = parser(env_name, env[env_name])
    return overrides


_TELEMETRY_BLOCK_ALIASES = {
    "enabled": "telemetry_enabled",
    "provider": "telemetry_provider",
    "environment": "telemetry_environment",
    "capture_input": "telemetry_capture_input",
    "captureInput": "telemetry_capture_input",
    "capture_output": "telemetry_capture_output",
    "captureOutput": "telemetry_capture_output",
    "flush_at_exit": "telemetry_flush_at_exit",
    "flushAtExit": "telemetry_flush_at_exit",
}


def _normalize_telemetry_block(data: dict[str, Any], source: str) -> dict[str, Any]:
    if "telemetry" not in data:
        return data
    normalized = dict(data)
    raw = normalized.pop("telemetry")
    if not isinstance(raw, dict):
        raise ConfigError(f"telemetry in {source} must be an object.")
    unknown = sorted(set(raw) - set(_TELEMETRY_BLOCK_ALIASES))
    if unknown:
        raise ConfigError(f"Unknown telemetry setting(s) in {source}: {', '.join(unknown)}")
    for key, value in raw.items():
        target = _TELEMETRY_BLOCK_ALIASES[key]
        if target not in normalized:
            normalized[target] = value
    return normalized


def _merge_file(target: dict[str, Any], path: Path, *, required: bool) -> None:
    if not path.exists():
        if required:
            raise ConfigError(f"Config file not found: {path}")
        return
    if not path.is_file():
        raise ConfigError(f"Config path is not a file: {path}")
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ConfigError(f"Could not read config file {path}: {exc}") from exc
    if not raw.strip():
        return
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"Invalid JSON in {path} (line {exc.lineno}, column {exc.colno}): {exc.msg}"
        ) from exc
    if not isinstance(data, dict):
        raise ConfigError(f"Config file {path} must contain a JSON object.")
    data = _normalize_telemetry_block(data, str(path))
    unknown = sorted(set(data) - _CONFIG_FIELDS)
    if unknown:
        raise ConfigError(f"Unknown config key(s) in {path}: {', '.join(unknown)}")
    target.update(data)


def validate_config(config: Config) -> Config:
    """Validate and normalize a Config in place, raising ConfigError on problems."""

    def fail(message: str) -> None:
        raise ConfigError(message)

    if not isinstance(config.provider, str) or not config.provider.strip():
        fail("provider must be a non-empty string.")
    if config.providers is None:
        config.providers = {}
    if not isinstance(config.providers, Mapping):
        fail("providers must be a mapping of provider names to configuration objects.")
    if any(not isinstance(value, ProviderPreset) for value in config.providers.values()):
        config.providers = parse_provider_presets(config.providers)
    config.provider = normalize_provider(config.provider)
    available = effective_provider_presets(config)
    if config.provider not in available:
        fail(f"Unsupported provider {config.provider!r}. Use one of: {', '.join(available)}.")

    if not isinstance(config.model, str) or not config.model.strip():
        fail("model must be a non-empty string.")
    config.model = config.model.strip()

    if not isinstance(config.base_url, str) or not config.base_url.strip():
        fail("base_url must be a non-empty URL.")
    config.base_url = config.base_url.strip().rstrip("/")
    parsed_url = urlparse(config.base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        fail(f"base_url must be an http(s) URL, got {config.base_url!r}.")

    if not isinstance(config.api_key_env, str) or not config.api_key_env.strip():
        fail("api_key_env must be a non-empty environment variable name.")
    config.api_key_env = config.api_key_env.strip()
    if config.api_key is not None:
        if not isinstance(config.api_key, str):
            fail("api_key must be a string or null.")
        config.api_key = config.api_key.strip() or None

    if config.reasoning_effort is not None:
        if not isinstance(config.reasoning_effort, str):
            fail("reasoning_effort must be a string or null.")
        effort = config.reasoning_effort.strip().lower()
        if effort in {"", "none", "off", "false"}:
            config.reasoning_effort = None
        elif effort not in REASONING_EFFORTS:
            fail(f"reasoning_effort must be one of {', '.join(REASONING_EFFORTS)}, none, or null.")
        else:
            config.reasoning_effort = effort

    if not _is_int(config.max_tokens) or config.max_tokens < 1:
        fail("max_tokens must be a positive integer.")
    if config.temperature is not None:
        if not _is_number(config.temperature) or not 0 <= config.temperature <= 2:
            fail("temperature must be a number between 0 and 2, or null.")
        config.temperature = float(config.temperature)

    if not _is_int(config.max_steps) or config.max_steps < 1:
        fail("max_steps must be a positive integer.")
    if not _is_int(config.max_retries) or config.max_retries < 0:
        fail("max_retries must be zero or a positive integer.")
    if not _is_number(config.retry_base_delay) or config.retry_base_delay < 0:
        fail("retry_base_delay must be a non-negative number.")
    config.retry_base_delay = float(config.retry_base_delay)
    if not _is_number(config.timeout) or config.timeout <= 0:
        fail("timeout must be a positive number of seconds.")
    config.timeout = float(config.timeout)
    if not _is_number(config.shell_timeout) or config.shell_timeout <= 0:
        fail("shell_timeout must be a positive number of seconds.")
    config.shell_timeout = float(config.shell_timeout)

    if not isinstance(config.approval, str):
        fail("approval must be 'ask' or 'auto'.")
    config.approval = config.approval.strip().lower()
    if config.approval not in APPROVAL_POLICIES:
        fail("approval must be 'ask' or 'auto'.")

    if not isinstance(config.show_reasoning, bool):
        fail("show_reasoning must be true or false.")
    if not isinstance(config.send_reasoning, bool):
        fail("send_reasoning must be true or false.")
    if not _is_int(config.max_context_tokens) or config.max_context_tokens < 1000:
        fail("max_context_tokens must be an integer of at least 1000.")

    if not isinstance(config.extra_ignore_dirs, (list, tuple)):
        fail("extra_ignore_dirs must be a list of directory names.")
    cleaned_dirs: list[str] = []
    for value in config.extra_ignore_dirs:
        if not isinstance(value, str):
            fail("extra_ignore_dirs entries must be non-empty strings.")
        if value.strip():
            cleaned_dirs.append(value.strip())
    config.extra_ignore_dirs = tuple(cleaned_dirs)

    for field_name in (
        "repository_intelligence",
        "repository_intelligence_auto_init",
        "repository_intelligence_lazy_refresh",
        "repository_intelligence_use_agents",
    ):
        if not isinstance(getattr(config, field_name), bool):
            fail(f"{field_name} must be true or false.")
    if (
        not _is_int(config.repository_intelligence_max_agents)
        or not 1 <= config.repository_intelligence_max_agents <= 8
    ):
        fail("repository_intelligence_max_agents must be an integer between 1 and 8.")
    if (
        not _is_int(config.repository_intelligence_context_tokens)
        or not 200 <= config.repository_intelligence_context_tokens <= 20_000
    ):
        fail("repository_intelligence_context_tokens must be an integer between 200 and 20000.")
    for field_name, label in (
        ("repository_intelligence_ignore_dirs", "directory names"),
        ("repository_intelligence_ignore_patterns", "file patterns"),
    ):
        raw_values = getattr(config, field_name)
        if not isinstance(raw_values, (list, tuple)):
            fail(f"{field_name} must be a list of {label}.")
        cleaned: list[str] = []
        for value in raw_values:
            if not isinstance(value, str):
                fail(f"{field_name} entries must be non-empty strings.")
            if value.strip():
                cleaned.append(value.strip())
        setattr(config, field_name, tuple(cleaned))

    if not isinstance(config.skills_enabled, bool):
        fail("skills_enabled must be true or false.")
    if not isinstance(config.extra_skill_dirs, (list, tuple)):
        fail("extra_skill_dirs must be a list of directories.")
    cleaned_skill_dirs: list[str] = []
    for value in config.extra_skill_dirs:
        if not isinstance(value, str):
            fail("extra_skill_dirs entries must be non-empty strings.")
        if value.strip():
            cleaned_skill_dirs.append(value.strip())
    config.extra_skill_dirs = tuple(cleaned_skill_dirs)

    if not isinstance(config.compaction_enabled, bool):
        fail("compaction_enabled must be true or false.")
    if not _is_number(config.compaction_trigger_threshold) or not 0.1 <= config.compaction_trigger_threshold <= 1.0:
        fail("compaction_trigger_threshold must be a number between 0.1 and 1.0.")
    config.compaction_trigger_threshold = float(config.compaction_trigger_threshold)
    if not _is_int(config.compaction_reserve_tokens) or config.compaction_reserve_tokens < 0:
        fail("compaction_reserve_tokens must be a non-negative integer.")
    if (
        not _is_int(config.compaction_keep_recent_tokens)
        or config.compaction_keep_recent_tokens < 0
    ):
        fail("compaction_keep_recent_tokens must be a non-negative integer.")
    if not isinstance(config.memory_enabled, bool):
        fail("memory_enabled must be true or false.")
    if (
        not _is_int(config.memory_context_tokens)
        or not 100 <= config.memory_context_tokens <= 20_000
    ):
        fail("memory_context_tokens must be an integer between 100 and 20000.")

    for field_name in (
        "updates_enabled",
        "updates_check_on_startup",
        "updates_notify_on_new_release",
    ):
        if not isinstance(getattr(config, field_name), bool):
            fail(f"{field_name} must be true or false.")
    if not isinstance(config.updates_channel, str):
        fail("updates_channel must be 'stable' or 'beta'.")
    config.updates_channel = config.updates_channel.strip().lower()
    if config.updates_channel not in {"stable", "beta"}:
        fail("updates_channel must be 'stable' or 'beta'.")
    if (
        not _is_int(config.updates_check_interval_hours)
        or not 1 <= config.updates_check_interval_hours <= 720
    ):
        fail("updates_check_interval_hours must be an integer between 1 and 720.")

    for field_name in (
        "telemetry_enabled",
        "telemetry_capture_input",
        "telemetry_capture_output",
        "telemetry_flush_at_exit",
    ):
        if not isinstance(getattr(config, field_name), bool):
            fail(f"{field_name} must be true or false.")
    if not isinstance(config.telemetry_provider, str) or not config.telemetry_provider.strip():
        fail("telemetry_provider must be a non-empty string.")
    config.telemetry_provider = config.telemetry_provider.strip().lower()
    if config.telemetry_provider != "langfuse":
        fail("telemetry_provider must be 'langfuse'.")
    if not isinstance(config.telemetry_environment, str) or not config.telemetry_environment.strip():
        fail("telemetry_environment must be a non-empty string.")
    config.telemetry_environment = config.telemetry_environment.strip()

    return config


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.expanduser().resolve() == right.expanduser().resolve()
    except OSError:
        return False


def parse_dotenv_text(text: str) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from a .env file.

    Supports comments, blank lines, an ``export`` prefix, single/double quoted
    values, and inline ``#`` comments after unquoted values. Malformed lines are
    ignored. This parser is intentionally small: .env is only read for the API
    key, never for Pico settings or arbitrary environment injection.
    """
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not _ENV_KEY_RE.fullmatch(key):
            continue
        value = _parse_dotenv_value(raw_value.strip())
        values[key] = value
    return values


def _parse_dotenv_value(raw: str) -> str:
    if raw[:1] in {"'", '"'}:
        quote = raw[0]
        chars: list[str] = []
        index = 1
        while index < len(raw):
            char = raw[index]
            if quote == '"' and char == "\\" and index + 1 < len(raw):
                escaped = raw[index + 1]
                mapping = {"n": "\n", "r": "\r", "t": "\t", '"': '"', "\\": "\\"}
                if escaped in mapping:
                    chars.append(mapping[escaped])
                    index += 2
                    continue
            if char == quote:
                return "".join(chars)
            chars.append(char)
            index += 1
    return re.split(r"\s+#", raw, maxsplit=1)[0].rstrip()


def read_dotenv_file(path: Path) -> dict[str, str]:
    """Read a .env file, returning {} if it is missing or unreadable."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        return {}
    return parse_dotenv_text(text)


def resolve_api_key_from_dotenv(workspace: Path, variable_name: str) -> str | None:
    """Look up one API key variable in workspace .env, then ~/.config/pico/.env.

    Empty values are treated as unset so a blank workspace placeholder does not
    hide a user-level key. Only the requested variable is returned; no other
    .env values are applied to Pico or exported to child processes.
    """
    for path in (Path(workspace) / WORKSPACE_ENV_NAME, USER_ENV_PATH):
        value = read_dotenv_file(path).get(variable_name, "").strip()
        if value:
            return value
    return None


def load_config(
    workspace: Path,
    *,
    explicit_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    """Load defaults < user config < project config < explicit file < env < overrides."""
    env_map = os.environ if env is None else env
    merged: dict[str, Any] = {}

    _merge_file(merged, USER_CONFIG_PATH, required=False)

    project_path = Path(workspace) / PROJECT_CONFIG_REL
    explicit = Path(explicit_path).expanduser() if explicit_path is not None else None
    if explicit is None or not _same_path(project_path, explicit):
        _merge_file(merged, project_path, required=False)
    if explicit is not None:
        _merge_file(merged, explicit, required=True)

    merged.update(_env_overrides(env_map))
    if overrides:
        override_map = dict(overrides)
        if "telemetry" in override_map:
            override_map = _normalize_telemetry_block(override_map, "overrides")
        unknown_overrides = sorted(set(override_map) - _CONFIG_FIELDS)
        if unknown_overrides:
            raise ConfigError(f"Unknown configuration override(s): {', '.join(unknown_overrides)}")
        merged.update({key: value for key, value in override_map.items() if value is not None})

    raw_providers = merged.get("providers", {})
    configured = parse_provider_presets(raw_providers)
    merged["providers"] = configured
    effective = dict(PROVIDER_PRESETS)
    effective.update(configured)

    raw_provider = merged.get("provider", DEFAULT_PROVIDER)
    if not isinstance(raw_provider, str) or not raw_provider.strip():
        raise ConfigError("provider must be a non-empty string.")
    provider = normalize_provider(raw_provider)
    preset = effective.get(provider)
    if preset is None:
        raise ConfigError(
            f"Unsupported provider {provider!r}. Use one of: {', '.join(effective)}."
        )
    merged["provider"] = provider
    merged.setdefault("model", preset.default_model)
    merged.setdefault("base_url", preset.base_url)
    if preset.api_key_env:
        merged.setdefault("api_key_env", preset.api_key_env)
    elif not merged.get("api_key_env"):
        merged["api_key_env"] = _default_key_env(preset.name)
    explicit_inline_key = isinstance(merged.get("api_key"), str) and bool(merged["api_key"].strip())

    try:
        config = Config(**merged)
    except TypeError as exc:
        raise ConfigError(str(exc)) from exc
    validate_config(config)
    setattr(config, "_api_key_explicit", explicit_inline_key)

    if config.api_key is None:
        config.api_key = resolve_api_key(config, Path(workspace), env_map)
    return config


def resolve_api_key(
    config: Config,
    workspace: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Resolve the configured provider key: env > workspace .env > user .env."""
    source = os.environ if env is None else env
    env_value = source.get(config.api_key_env)
    env_key = env_value.strip() if isinstance(env_value, str) else ""
    if env_key:
        return env_key
    if workspace is not None:
        return resolve_api_key_from_dotenv(Path(workspace), config.api_key_env)
    return None
