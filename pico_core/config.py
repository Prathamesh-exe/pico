"""Configuration loading, validation, and environment/CLI precedence."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlparse

from .errors import ConfigError

DEFAULT_MODEL = "deepseek-v4.1-flash"
DEFAULT_BASE_URL = "https://opencode.ai/inference/go/openai/v1"

USER_CONFIG_PATH = Path.home() / ".config" / "pico" / "config.json"
PROJECT_CONFIG_REL = Path(".pico") / "config.json"

SUPPORTED_PROVIDERS = ("opencode-go", "openai-compatible")
REASONING_EFFORTS = ("low", "medium", "high", "max")
APPROVAL_POLICIES = ("ask", "auto")


@dataclass
class Config:
    """All tunable settings for one Pico session."""

    provider: str = "opencode-go"
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_BASE_URL

    # Credentials: prefer the environment variable. ``api_key`` is an optional
    # fallback for local configs and should not be committed.
    api_key_env: str = "OPENCODE_API_KEY"
    api_key: str | None = None

    # Generation
    reasoning_effort: str | None = "high"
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

    def resolved_api_key(self, env: Mapping[str, str] | None = None) -> str | None:
        source = os.environ if env is None else env
        key = self.api_key or source.get(self.api_key_env) or ""
        key = key.strip()
        return key or None

    def public_dict(self) -> dict[str, Any]:
        """Serializable view that never exposes the API key."""
        data: dict[str, Any] = {}
        for field_info in fields(self):
            value = getattr(self, field_info.name)
            if field_info.name == "api_key":
                value = "***" if value else None
            elif isinstance(value, tuple):
                value = list(value)
            data[field_info.name] = value
        return data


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
)


def _env_overrides(env: Mapping[str, str]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for env_name, field_name, parser in _ENV_SPECS:
        if env_name in env and env[env_name] != "":
            overrides[field_name] = parser(env_name, env[env_name])
    return overrides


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
    config.provider = config.provider.strip().lower()
    if config.provider not in SUPPORTED_PROVIDERS:
        fail(f"Unsupported provider {config.provider!r}. Use one of: {', '.join(SUPPORTED_PROVIDERS)}.")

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

    return config


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.expanduser().resolve() == right.expanduser().resolve()
    except OSError:
        return False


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
        unknown_overrides = sorted(set(overrides) - _CONFIG_FIELDS)
        if unknown_overrides:
            raise ConfigError(f"Unknown configuration override(s): {', '.join(unknown_overrides)}")
        merged.update({key: value for key, value in overrides.items() if value is not None})

    try:
        config = Config(**merged)
    except TypeError as exc:
        raise ConfigError(str(exc)) from exc
    return validate_config(config)
