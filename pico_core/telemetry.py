"""Langfuse-backed end-to-end telemetry for Pico.

The module owns one optional Langfuse client per process, loads credentials from
``.pico/auth.json``, and exposes small observation/context helpers used at
shared execution boundaries. Telemetry is strictly best-effort: every SDK call
is guarded so observability failures never affect agent behavior.
"""

from __future__ import annotations

import atexit
import contextvars
import json
import logging
import os
import re
import stat
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

logger = logging.getLogger("pico.telemetry")

try:  # Loaded lazily on active initialization as well; kept patchable for tests.
    from langfuse import Langfuse, propagate_attributes
except Exception:  # pragma: no cover - dependency is optional at import time
    Langfuse = None  # type: ignore[assignment]
    propagate_attributes = None  # type: ignore[assignment]

AUTH_FILE_REL = Path(".pico") / "auth.json"
DEFAULT_LANGFUSE_BASE_URL = "https://cloud.langfuse.com"
MAX_CAPTURE_STRING = 12_000
MAX_CAPTURE_ITEMS = 100
MAX_CAPTURE_DEPTH = 8
_UNSET = object()

_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\bsk-lf-[A-Za-z0-9-]{8,}\b"),
)


@dataclass(frozen=True)
class TelemetrySettings:
    enabled: bool = True
    provider: str = "langfuse"
    environment: str = "development"
    capture_input: bool = True
    capture_output: bool = True
    flush_at_exit: bool = True

    @classmethod
    def from_config(cls, config: Any) -> "TelemetrySettings":
        return cls(
            enabled=bool(getattr(config, "telemetry_enabled", True)),
            provider=str(getattr(config, "telemetry_provider", "langfuse") or "langfuse"),
            environment=str(getattr(config, "telemetry_environment", "development") or "development"),
            capture_input=bool(getattr(config, "telemetry_capture_input", True)),
            capture_output=bool(getattr(config, "telemetry_capture_output", True)),
            flush_at_exit=bool(getattr(config, "telemetry_flush_at_exit", True)),
        )


@dataclass(frozen=True)
class LangfuseCredentials:
    public_key: str
    secret_key: str = field(repr=False)
    base_url: str = DEFAULT_LANGFUSE_BASE_URL


def _is_sensitive_key(key: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", key.strip().lower())
    if any(
        marker in normalized
        for marker in (
            "api_key",
            "apikey",
            "authorization",
            "password",
            "passwd",
            "secret",
            "credential",
            "cookie",
            "private_key",
        )
    ):
        return True
    if normalized in {"token", "auth"}:
        return True
    if normalized.endswith("_token"):
        return True
    return False


def _redact_text(
    text: str,
    *,
    known_secrets: Sequence[str] = (),
    limit: int = MAX_CAPTURE_STRING,
) -> str:
    value = str(text)
    for secret in known_secrets:
        if isinstance(secret, str) and len(secret) >= 4:
            value = value.replace(secret, "***")
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub("***", value)
    if len(value) > limit:
        value = value[: max(0, limit - 20)] + "...[truncated]"
    return value


def sanitize_value(
    value: Any,
    *,
    known_secrets: Sequence[str] = (),
    _depth: int = 0,
    _seen: set[int] | None = None,
) -> Any:
    """Return a JSON-safe, redacted, bounded copy of telemetry payload data."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _redact_text(value, known_secrets=known_secrets)
    if _depth >= MAX_CAPTURE_DEPTH:
        return "<max-depth>"
    if _seen is None:
        _seen = set()
    marker = id(value)
    if marker in _seen:
        return "<recursive>"
    _seen.add(marker)
    try:
        if isinstance(value, Mapping):
            result: dict[str, Any] = {}
            items = list(value.items())
            for key, item in items[:MAX_CAPTURE_ITEMS]:
                name = str(key)
                if _is_sensitive_key(name):
                    result[name] = "***"
                else:
                    result[name] = sanitize_value(
                        item,
                        known_secrets=known_secrets,
                        _depth=_depth + 1,
                        _seen=_seen,
                    )
            if len(items) > MAX_CAPTURE_ITEMS:
                result["..."] = f"({len(items) - MAX_CAPTURE_ITEMS} more keys)"
            return result
        if isinstance(value, (list, tuple, set, frozenset)):
            items = list(value)
            result_list = [
                sanitize_value(
                    item,
                    known_secrets=known_secrets,
                    _depth=_depth + 1,
                    _seen=_seen,
                )
                for item in items[:MAX_CAPTURE_ITEMS]
            ]
            if len(items) > MAX_CAPTURE_ITEMS:
                result_list.append(f"... ({len(items) - MAX_CAPTURE_ITEMS} more items)")
            return result_list
        if isinstance(value, (bytes, bytearray)):
            return f"<{len(value)} bytes>"
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, datetime):
            return value.isoformat()
        return _redact_text(
            f"{value.__class__.__name__}: {value}",
            known_secrets=known_secrets,
            limit=1000,
        )
    finally:
        _seen.discard(marker)


def _as_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def normalize_usage(usage: Any) -> dict[str, int] | None:
    """Map OpenAI-style usage fields to Langfuse usage_details keys."""
    if not isinstance(usage, Mapping):
        return None
    result: dict[str, int] = {}
    input_tokens = _as_int(usage.get("prompt_tokens", usage.get("input_tokens", usage.get("input"))))
    output_tokens = _as_int(
        usage.get("completion_tokens", usage.get("output_tokens", usage.get("output")))
    )
    total_tokens = _as_int(usage.get("total_tokens", usage.get("total")))
    if input_tokens is not None:
        result["input"] = input_tokens
    if output_tokens is not None:
        result["output"] = output_tokens
    if total_tokens is not None:
        result["total"] = total_tokens
    if "input" in result and "output" in result and "total" not in result:
        result["total"] = result["input"] + result["output"]
    for details_key in (
        "prompt_tokens_details",
        "input_tokens_details",
        "completion_tokens_details",
        "output_tokens_details",
    ):
        details = usage.get(details_key)
        if not isinstance(details, Mapping):
            continue
        cached = _as_int(details.get("cached_tokens"))
        if cached is not None and "input_cached_tokens" not in result:
            result["input_cached_tokens"] = cached
        reasoning = _as_int(details.get("reasoning_tokens"))
        if reasoning is not None and "output_reasoning_tokens" not in result:
            result["output_reasoning_tokens"] = reasoning
    return result or None


def _safe_model_parameters(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    result: dict[str, Any] = {}
    for key, item in value.items():
        if item is None:
            continue
        if isinstance(item, (str, bool, int, float)):
            result[str(key)] = item
        elif isinstance(item, list) and all(isinstance(entry, str) for entry in item):
            result[str(key)] = list(item)
    return result


def load_langfuse_credentials(
    workspace: Path | str,
) -> tuple[LangfuseCredentials | None, str | None]:
    """Read Langfuse credentials from ``<workspace>/.pico/auth.json`` safely."""
    path = Path(workspace).expanduser() / AUTH_FILE_REL
    if not path.exists():
        return None, "Langfuse credentials not found in .pico/auth.json; telemetry disabled."
    if path.is_symlink():
        return None, "Refusing to read symlinked .pico/auth.json; telemetry disabled."
    try:
        if path.stat().st_size > 256_000:
            return None, ".pico/auth.json is too large; telemetry disabled."
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        return None, (
            f"Could not read .pico/auth.json ({exc.__class__.__name__}); telemetry disabled."
        )
    try:
        if os.name != "nt":
            mode = stat.S_IMODE(path.stat().st_mode)
            if mode & 0o077:
                logger.warning(
                    "Pico telemetry: .pico/auth.json permissions are too open; use chmod 600."
                )
    except OSError:
        pass
    telemetry = data.get("telemetry") if isinstance(data, Mapping) else None
    langfuse = telemetry.get("langfuse") if isinstance(telemetry, Mapping) else None
    if not isinstance(langfuse, Mapping):
        return None, (
            ".pico/auth.json is missing telemetry.langfuse credentials; telemetry disabled."
        )

    def pick(*keys: str) -> str:
        for key in keys:
            value = langfuse.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return ""

    public_key = pick("public_key", "publicKey")
    secret_key = pick("secret_key", "secretKey")
    base_url = pick("base_url", "baseUrl") or DEFAULT_LANGFUSE_BASE_URL
    if not public_key or not secret_key:
        return None, (
            ".pico/auth.json telemetry.langfuse requires public_key and secret_key; "
            "telemetry disabled."
        )
    if not (base_url.startswith("https://") or base_url.startswith("http://")):
        return None, ".pico/auth.json telemetry.langfuse base_url must be http(s); telemetry disabled."
    return LangfuseCredentials(public_key, secret_key, base_url.rstrip("/")), None


class Observation:
    """Small guarded wrapper around a Langfuse observation."""

    def __init__(self, telemetry: "Telemetry", inner: Any | None = None) -> None:
        self._telemetry = telemetry
        self._inner = inner
        self._metadata: dict[str, Any] = {}
        self.trace_id: str | None = None

    @property
    def active(self) -> bool:
        return self._telemetry.active and self._inner is not None

    def _update_kwargs(
        self,
        *,
        input_value: Any = _UNSET,
        output_value: Any = _UNSET,
        metadata: Mapping[str, Any] | Any = _UNSET,
        level: str | None = None,
        status_message: str | None = None,
        model: str | None = None,
        model_parameters: Any = _UNSET,
        usage_details: Mapping[str, int] | None | object = _UNSET,
        completion_start_time: datetime | None = None,
        cost_details: Mapping[str, float] | None = None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if input_value is not _UNSET and self._telemetry.settings.capture_input:
            kwargs["input"] = self._telemetry.prepare_input(input_value)
        if output_value is not _UNSET and self._telemetry.settings.capture_output:
            kwargs["output"] = self._telemetry.prepare_output(output_value)
        if metadata is not _UNSET and isinstance(metadata, Mapping):
            safe = self._telemetry.prepare_metadata(metadata)
            if safe:
                self._metadata.update(safe)
                kwargs["metadata"] = dict(self._metadata)
        if level is not None:
            kwargs["level"] = level
        if status_message is not None:
            kwargs["status_message"] = self._telemetry.sanitize_text(status_message, limit=1200)
        if model is not None:
            kwargs["model"] = self._telemetry.sanitize_text(model, limit=300)
        if model_parameters is not _UNSET:
            safe_params = _safe_model_parameters(model_parameters)
            if safe_params:
                kwargs["model_parameters"] = safe_params
        if usage_details is not _UNSET:
            normalized = normalize_usage(usage_details)
            if normalized:
                kwargs["usage_details"] = normalized
        if completion_start_time is not None:
            kwargs["completion_start_time"] = completion_start_time
        if cost_details:
            kwargs["cost_details"] = {
                str(key): float(value)
                for key, value in cost_details.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
        return kwargs

    def update(
        self,
        *,
        input: Any = _UNSET,
        output: Any = _UNSET,
        metadata: Mapping[str, Any] | Any = _UNSET,
        level: str | None = None,
        status_message: str | None = None,
        model: str | None = None,
        model_parameters: Any = _UNSET,
        usage_details: Mapping[str, int] | None | object = _UNSET,
        completion_start_time: datetime | None = None,
        cost_details: Mapping[str, float] | None = None,
    ) -> None:
        if not self.active:
            if metadata is not _UNSET and isinstance(metadata, Mapping):
                safe = self._telemetry.prepare_metadata(metadata)
                if safe:
                    self._metadata.update(safe)
            return
        kwargs = self._update_kwargs(
            input_value=input,
            output_value=output,
            metadata=metadata,
            level=level,
            status_message=status_message,
            model=model,
            model_parameters=model_parameters,
            usage_details=usage_details,
            completion_start_time=completion_start_time,
            cost_details=cost_details,
        )
        if not kwargs:
            return
        self._telemetry._safe_update(self, kwargs)

    def set_error(self, error: BaseException, *, metadata: Mapping[str, Any] | None = None) -> None:
        cancelled = isinstance(error, KeyboardInterrupt)
        message = getattr(error, "message", None) or str(error) or error.__class__.__name__
        text = self._telemetry.sanitize_text(f"{error.__class__.__name__}: {message}", limit=1200)
        error_meta: dict[str, Any] = {
            "error_type": error.__class__.__name__,
            "error": text,
            "cancelled": cancelled,
        }
        status_code = getattr(error, "status_code", None)
        if isinstance(status_code, int):
            error_meta["status_code"] = status_code
        retryable = getattr(error, "retryable", None)
        if isinstance(retryable, bool):
            error_meta["retryable"] = retryable
        if isinstance(metadata, Mapping):
            error_meta.update(self._telemetry.prepare_metadata(metadata))
        self.update(
            level="WARNING" if cancelled else "ERROR",
            status_message=text,
            metadata=error_meta,
        )


class _NoopObservation(Observation):
    def __init__(self) -> None:
        super().__init__(_DISABLED_TELEMETRY, None)

    def update(self, **kwargs: Any) -> None:
        return None

    def set_error(self, error: BaseException, *, metadata: Mapping[str, Any] | None = None) -> None:
        return None


class Telemetry:
    """Process telemetry facade with best-effort SDK access."""

    def __init__(
        self,
        settings: TelemetrySettings | None = None,
        *,
        client: Any | None = None,
        active: bool = False,
        diagnostic: str | None = None,
        known_secrets: Sequence[str] = (),
        workspace: Path | None = None,
        fingerprint: tuple[Any, ...] | None = None,
    ) -> None:
        self.settings = settings or TelemetrySettings()
        self.client = client if active else None
        self.active = bool(active and client is not None)
        self.diagnostic = diagnostic
        self._known_secrets = tuple(
            str(secret) for secret in known_secrets if isinstance(secret, str) and len(secret) >= 4
        )
        self.workspace = workspace
        self._fingerprint = fingerprint
        self._closed = False
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.active

    def _matches(self, config: Any, workspace: Path, fingerprint: tuple[Any, ...]) -> bool:
        return (
            self.workspace == workspace
            and self._fingerprint == fingerprint
            and self.settings == TelemetrySettings.from_config(config)
        )

    def sanitize_text(self, value: Any, *, limit: int = MAX_CAPTURE_STRING) -> str:
        return _redact_text(str(value), known_secrets=self._known_secrets, limit=limit)

    def sanitize(self, value: Any) -> Any:
        return sanitize_value(value, known_secrets=self._known_secrets)

    def prepare_input(self, value: Any) -> Any:
        if not self.settings.capture_input:
            return None
        return self.sanitize(value)

    def prepare_output(self, value: Any) -> Any:
        if not self.settings.capture_output:
            return None
        return self.sanitize(value)

    def prepare_metadata(self, value: Any) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            return {}
        sanitized = self.sanitize(dict(value))
        return sanitized if isinstance(sanitized, dict) else {}

    def _diagnose(self, message: str, exc: BaseException | None = None, *, warning: bool = True) -> None:
        detail = f"{message} ({exc.__class__.__name__})" if exc is not None else message
        detail = self.sanitize_text(detail, limit=1000)
        if self.diagnostic is None:
            self.diagnostic = detail
        log = logger.warning if warning else logger.debug
        try:
            log("Pico telemetry: %s", detail)
        except Exception:
            pass

    def _safe_update(self, observation: Observation, kwargs: dict[str, Any]) -> None:
        inner = observation._inner
        if inner is None:
            return
        try:
            inner.update(**kwargs)
        except Exception as exc:
            self._diagnose("observation update failed", exc, warning=False)

    @contextmanager
    def observation(
        self,
        name: str,
        *,
        as_type: str = "span",
        input: Any = _UNSET,
        output: Any = _UNSET,
        metadata: Mapping[str, Any] | Any = _UNSET,
        model: str | None = None,
        model_parameters: Any = _UNSET,
        level: str | None = None,
        status_message: str | None = None,
        usage_details: Mapping[str, int] | None | object = _UNSET,
        completion_start_time: datetime | None = None,
    ) -> Iterator[Observation]:
        if not self.active or self.client is None:
            yield _NoopObservation()
            return
        start_kwargs: dict[str, Any] = {"name": self.sanitize_text(name, limit=200), "as_type": as_type}
        initial_meta = self._build_initial_meta(metadata)
        if initial_meta:
            start_kwargs["metadata"] = initial_meta
        if input is not _UNSET and self.settings.capture_input:
            start_kwargs["input"] = self.prepare_input(input)
        if output is not _UNSET and self.settings.capture_output:
            start_kwargs["output"] = self.prepare_output(output)
        if model is not None:
            start_kwargs["model"] = self.sanitize_text(model, limit=300)
        if model_parameters is not _UNSET:
            params = _safe_model_parameters(model_parameters)
            if params:
                start_kwargs["model_parameters"] = params
        if level is not None:
            start_kwargs["level"] = level
        if status_message is not None:
            start_kwargs["status_message"] = self.sanitize_text(status_message, limit=1200)
        if usage_details is not _UNSET:
            normalized = normalize_usage(usage_details)
            if normalized:
                start_kwargs["usage_details"] = normalized
        if completion_start_time is not None:
            start_kwargs["completion_start_time"] = completion_start_time
        try:
            cm = self.client.start_as_current_observation(**start_kwargs)
            inner = cm.__enter__()
        except Exception as exc:
            self._diagnose("observation start failed", exc, warning=False)
            yield _NoopObservation()
            return
        observation = Observation(self, inner)
        observation._metadata.update(initial_meta)
        try:
            yield observation
        except BaseException as exc:
            observation.set_error(exc)
            raise
        finally:
            try:
                cm.__exit__(None, None, None)
            except Exception as exc:
                self._diagnose("observation end failed", exc, warning=False)

    def _build_initial_meta(self, metadata: Any) -> dict[str, Any]:
        if metadata is _UNSET or not isinstance(metadata, Mapping):
            return {}
        return self.prepare_metadata(metadata)

    @contextmanager
    def request_trace(
        self,
        name: str,
        *,
        input: Any = _UNSET,
        metadata: Mapping[str, Any] | Any = _UNSET,
        session_id: str | None = None,
        trace_name: str | None = None,
    ) -> Iterator[Observation]:
        """Create one root trace with Langfuse context attributes."""
        if not self.active or self.client is None:
            yield _NoopObservation()
            return
        with self.observation(name, as_type="span", input=input, metadata=metadata) as observation:
            attributes_cm = None
            try:
                if propagate_attributes is not None:
                    attrs_meta = (
                        self.prepare_metadata(metadata)
                        if metadata is not _UNSET and isinstance(metadata, Mapping)
                        else {}
                    )
                    attrs_kwargs: dict[str, Any] = {
                        "trace_name": trace_name or name,
                        "environment": self.settings.environment,
                        "metadata": attrs_meta,
                    }
                    if session_id:
                        attrs_kwargs["session_id"] = session_id
                    attributes_cm = propagate_attributes(**attrs_kwargs)
                    attributes_cm.__enter__()
            except Exception as exc:
                self._diagnose("trace attribute setup failed", exc, warning=False)
                attributes_cm = None
            try:
                try:
                    trace_id = self.client.get_current_trace_id()
                except Exception:
                    trace_id = None
                if isinstance(trace_id, str) and trace_id:
                    observation.trace_id = trace_id
                yield observation
            finally:
                if attributes_cm is not None:
                    try:
                        attributes_cm.__exit__(None, None, None)
                    except Exception as exc:
                        self._diagnose("trace attribute cleanup failed", exc, warning=False)

    def mark_error(self, observation: Observation, error: BaseException, **metadata: Any) -> None:
        try:
            observation.set_error(error, metadata=metadata or None)
        except Exception:
            pass

    def flush(self) -> None:
        if not self.active or self.client is None:
            return
        try:
            self.client.flush()
        except Exception as exc:
            self._diagnose("flush failed", exc, warning=False)

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            client = self.client
        if client is None:
            return
        try:
            if self.settings.flush_at_exit:
                client.flush()
        except Exception as exc:
            self._diagnose("flush at shutdown failed", exc, warning=False)
        try:
            client.shutdown()
        except Exception as exc:
            self._diagnose("shutdown failed", exc, warning=False)

    def verify_connection(self) -> tuple[bool, str | None]:
        """Check credentials connectivity; returns (ok, diagnostic) without secrets."""
        if not self.active or self.client is None:
            return False, self.diagnostic or "Telemetry is not active."
        try:
            ok = bool(self.client.auth_check())
        except Exception as exc:
            message = self.sanitize_text(
                f"Langfuse connection check failed: {exc.__class__.__name__}: {exc}",
                limit=800,
            )
            self._diagnose(message, warning=True)
            return False, message
        if not ok:
            message = "Langfuse connection check failed: invalid credentials or unreachable endpoint."
            self._diagnose(message, warning=True)
            return False, message
        return True, None


_DISABLED_TELEMETRY = Telemetry(TelemetrySettings(enabled=False), active=False, diagnostic="disabled")
_NOOP_OBSERVATION = _NoopObservation()

_LOCK = threading.Lock()
_ACTIVE_TELEMETRY: Telemetry | None = None
_ATEXIT_REGISTERED = False


def _fingerprint(config: Any, workspace: Path) -> tuple[Any, ...]:
    auth = workspace / AUTH_FILE_REL
    try:
        info = auth.stat()
        auth_sig: tuple[Any, ...] = (info.st_size, info.st_mtime_ns)
    except OSError:
        auth_sig = None
    return (
        TelemetrySettings.from_config(config),
        auth_sig,
    )


def _shutdown_for_atexit() -> None:
    try:
        if _ACTIVE_TELEMETRY is not None:
            _ACTIVE_TELEMETRY.shutdown()
    except Exception:
        pass


def initialize_telemetry(
    config: Any,
    workspace: Path | str,
    *,
    client: Any | None = None,
    client_factory: Callable[[TelemetrySettings, LangfuseCredentials | None], Any] | None = None,
    credentials: LangfuseCredentials | None = None,
    force: bool = False,
) -> Telemetry:
    """Initialize the process-wide Langfuse client once (or reuse it)."""
    global _ACTIVE_TELEMETRY, _ATEXIT_REGISTERED
    workspace_path = Path(workspace).expanduser().resolve()
    settings = TelemetrySettings.from_config(config)
    fingerprint = _fingerprint(config, workspace_path)
    with _LOCK:
        existing = _ACTIVE_TELEMETRY
        if existing is not None and not force:
            try:
                if existing._matches(config, workspace_path, fingerprint):
                    return existing
            except Exception:
                pass
        closer = existing if existing is not None and existing.active else None
        telemetry: Telemetry
        if not settings.enabled:
            telemetry = Telemetry(
                settings,
                active=False,
                diagnostic="Telemetry disabled by configuration.",
                workspace=workspace_path,
                fingerprint=fingerprint,
            )
        elif settings.provider.strip().lower() != "langfuse":
            telemetry = Telemetry(
                settings,
                active=False,
                diagnostic=f"Unsupported telemetry provider {settings.provider!r}; telemetry disabled.",
                workspace=workspace_path,
                fingerprint=fingerprint,
            )
        else:
            creds = credentials
            diagnostic: str | None = None
            if client is None:
                if creds is None:
                    creds, diagnostic = load_langfuse_credentials(workspace_path)
                if creds is None:
                    telemetry = Telemetry(
                        settings,
                        active=False,
                        diagnostic=diagnostic,
                        workspace=workspace_path,
                        fingerprint=fingerprint,
                    )
            if client is not None or creds is not None:
                known_secrets: list[str] = []
                if creds is not None:
                    known_secrets.append(creds.secret_key)
                try:
                    resolved_key = config.resolved_api_key() if hasattr(config, "resolved_api_key") else None
                    if isinstance(resolved_key, str) and resolved_key.strip():
                        known_secrets.append(resolved_key.strip())
                except Exception:
                    pass
                try:
                    from .credentials import stored_provider_keys

                    known_secrets.extend(stored_provider_keys(workspace_path))
                except Exception:
                    pass
                try:
                    from .config import effective_provider_presets

                    selected = effective_provider_presets(config).get(str(config.provider))
                    inline_key = getattr(selected, "api_key", None) if selected is not None else None
                    if isinstance(inline_key, str) and inline_key.strip():
                        known_secrets.append(inline_key.strip())
                except Exception:
                    pass
                try:
                    if client is not None:
                        created = client
                    elif client_factory is not None:
                        created = client_factory(settings, creds)
                    else:
                        sdk_client = Langfuse
                        if sdk_client is None:
                            from langfuse import Langfuse as sdk_client  # type: ignore[no-redef]
                        assert creds is not None
                        created = sdk_client(
                            public_key=creds.public_key,
                            secret_key=creds.secret_key,
                            base_url=creds.base_url,
                            environment=settings.environment,
                        )
                except Exception as exc:
                    telemetry = Telemetry(
                        settings,
                        active=False,
                        diagnostic=(
                            "Langfuse initialization failed: "
                            f"{exc.__class__.__name__}: {_redact_text(str(exc), known_secrets=known_secrets, limit=600)}"
                        ),
                        known_secrets=known_secrets,
                        workspace=workspace_path,
                        fingerprint=fingerprint,
                    )
                    logger.warning("Pico telemetry: %s", telemetry.diagnostic)
                else:
                    telemetry = Telemetry(
                        settings,
                        client=created,
                        active=True,
                        diagnostic=diagnostic,
                        known_secrets=known_secrets,
                        workspace=workspace_path,
                        fingerprint=fingerprint,
                    )
                    if diagnostic:
                        logger.info("Pico telemetry: %s", diagnostic)
        _ACTIVE_TELEMETRY = telemetry
        if closer is not None and closer is not telemetry:
            try:
                closer.shutdown()
            except Exception:
                pass
        if not _ATEXIT_REGISTERED:
            try:
                atexit.register(_shutdown_for_atexit)
            except Exception:
                pass
            _ATEXIT_REGISTERED = True
        return telemetry


def ensure_telemetry(config: Any, workspace: Path | str) -> Telemetry:
    """Return the active telemetry, initializing it when needed."""
    active = _ACTIVE_TELEMETRY
    if active is not None and active.active:
        try:
            if active._matches(config, Path(workspace).expanduser().resolve(), _fingerprint(config, Path(workspace).expanduser().resolve())):
                return active
        except Exception:
            pass
    return initialize_telemetry(config, workspace)


def get_telemetry() -> Telemetry:
    active = _ACTIVE_TELEMETRY
    return active if active is not None else _DISABLED_TELEMETRY


def set_active_telemetry(telemetry: Telemetry | None) -> None:
    """Set/replace the process telemetry (used by startup and focused tests)."""
    global _ACTIVE_TELEMETRY
    _ACTIVE_TELEMETRY = telemetry


def reset_telemetry() -> None:
    """Close the active client and clear process telemetry state (tests)."""
    global _ACTIVE_TELEMETRY
    with _LOCK:
        existing = _ACTIVE_TELEMETRY
        _ACTIVE_TELEMETRY = None
    if existing is not None and existing.active:
        try:
            existing.shutdown()
        except Exception:
            pass


def shutdown_telemetry() -> None:
    """Flush and shut down the process telemetry client safely."""
    global _ACTIVE_TELEMETRY
    with _LOCK:
        existing = _ACTIVE_TELEMETRY
        _ACTIVE_TELEMETRY = None
    if existing is not None:
        try:
            existing.shutdown()
        except Exception:
            pass


def copy_telemetry_context() -> contextvars.Context:
    """Capture the current SDK/OTel context for a worker thread."""
    return contextvars.copy_context()


def run_in_telemetry_context(
    context: contextvars.Context,
    func: Callable[..., Any],
    /,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Run a worker callable under a captured Langfuse/OTel context."""
    return context.run(func, *args, **kwargs)


__all__ = [
    "AUTH_FILE_REL",
    "DEFAULT_LANGFUSE_BASE_URL",
    "LangfuseCredentials",
    "Observation",
    "Telemetry",
    "TelemetrySettings",
    "copy_telemetry_context",
    "ensure_telemetry",
    "get_telemetry",
    "initialize_telemetry",
    "load_langfuse_credentials",
    "normalize_usage",
    "reset_telemetry",
    "run_in_telemetry_context",
    "sanitize_value",
    "set_active_telemetry",
    "shutdown_telemetry",
]
