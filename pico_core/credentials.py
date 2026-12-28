"""Provider credential storage (``.pico/auth.json``) and resolution."""

from __future__ import annotations

import json
import logging
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .config import resolve_api_key_from_dotenv
from .errors import PicoError

logger = logging.getLogger("pico.credentials")

AUTH_FILE_REL = Path(".pico") / "auth.json"
GITIGNORE_ENTRY = ".pico/auth.json"
_RESERVED_SECTIONS = frozenset({"telemetry"})
_MAX_AUTH_BYTES = 1_000_000


class CredentialStoreError(PicoError):
    """Stored credentials are malformed, inaccessible, or unsafe."""


@dataclass(frozen=True)
class ResolvedCredential:
    """Resolved provider credential; repr never includes the key."""

    api_key: str | None = field(repr=False)
    source: str = "none"  # explicit_config | env | dotenv | auth_file | config | none

    @property
    def found(self) -> bool:
        return bool(self.api_key)


def _workspace_root(workspace: Path | str) -> Path:
    root = Path(workspace).expanduser()
    try:
        root = root.resolve()
    except OSError as exc:
        raise CredentialStoreError(f"Could not resolve workspace {workspace}: {exc}") from exc
    return root


def _pico_dir(root: Path, *, create: bool) -> Path:
    pico_dir = root / ".pico"
    if pico_dir.exists():
        if pico_dir.is_symlink() or not pico_dir.is_dir():
            raise CredentialStoreError(
                "Refusing to use .pico: it exists but is not a regular directory."
            )
    elif create:
        try:
            pico_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError as exc:
            raise CredentialStoreError(f"Could not create .pico directory: {exc}") from exc
        if os.name != "nt":
            try:
                os.chmod(pico_dir, 0o700)
            except OSError:
                pass
    return pico_dir


def auth_file_path(workspace: Path | str, *, create_dir: bool = False) -> Path:
    root = _workspace_root(workspace)
    pico_dir = _pico_dir(root, create=create_dir)
    path = pico_dir / "auth.json"
    if path.exists() and (path.is_symlink() or not path.is_file()):
        raise CredentialStoreError(
            "Refusing to use .pico/auth.json: it is not a regular file."
        )
    try:
        path.resolve().relative_to(pico_dir.resolve())
    except (OSError, ValueError) as exc:
        raise CredentialStoreError("Refusing to use .pico/auth.json outside the workspace.") from exc
    return path


def read_auth_data(workspace: Path | str) -> dict[str, Any]:
    """Read the auth JSON object; return {} when the file does not exist."""
    path = auth_file_path(workspace, create_dir=False)
    if not path.exists():
        return {}
    try:
        size = path.stat().st_size
        if size > _MAX_AUTH_BYTES:
            raise CredentialStoreError(".pico/auth.json is too large to read safely.")
        text = path.read_text(encoding="utf-8-sig")
    except CredentialStoreError:
        raise
    except (OSError, UnicodeDecodeError) as exc:
        raise CredentialStoreError(
            f"Could not read .pico/auth.json ({exc.__class__.__name__})."
        ) from exc
    if os.name != "nt":
        try:
            mode = os.stat(path).st_mode & 0o777
            if mode & 0o077:
                logger.warning(
                    "Pico credentials: .pico/auth.json permissions are too open; use chmod 600."
                )
        except OSError:
            pass
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CredentialStoreError(
            f"Invalid JSON in .pico/auth.json (line {exc.lineno}, column {exc.colno})."
        ) from exc
    if not isinstance(data, dict):
        raise CredentialStoreError(".pico/auth.json must contain a JSON object.")
    return data


def _atomic_write_auth(workspace: Path | str, data: Mapping[str, Any]) -> Path:
    path = auth_file_path(workspace, create_dir=True)
    try:
        payload = (json.dumps(dict(data), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise CredentialStoreError(f"Could not serialize credentials: {exc}") from exc
    temp_path = path.with_name(f".auth.json.tmp-{secrets.token_hex(8)}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd: int | None = None
    try:
        fd = os.open(str(temp_path), flags, 0o600)
        with os.fdopen(fd, "wb") as handle:
            fd = None
            handle.write(payload)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass
        try:
            os.chmod(temp_path, 0o600)
        except OSError:
            pass
        os.replace(temp_path, path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    except CredentialStoreError:
        raise
    except OSError as exc:
        raise CredentialStoreError(f"Could not write .pico/auth.json: {exc}") from exc
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            if temp_path.exists():
                temp_path.unlink()
        except OSError:
            pass
    return path


def ensure_auth_gitignored(workspace: Path | str) -> bool:
    """Append ``.pico/auth.json`` to the workspace .gitignore without clobbering."""
    root = _workspace_root(workspace)
    target = root / ".gitignore"
    if target.exists():
        if target.is_symlink() or not target.is_file():
            raise CredentialStoreError(
                "Refusing to update .gitignore: it is not a regular file."
            )
        try:
            existing = target.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise CredentialStoreError(
                f"Could not read .gitignore ({exc.__class__.__name__})."
            ) from exc
        lines = [line.strip() for line in existing.splitlines()]
        if GITIGNORE_ENTRY in lines or "/" + GITIGNORE_ENTRY in lines:
            return False
        try:
            with target.open("a", encoding="utf-8", newline="") as handle:
                if existing and not existing.endswith(("\n", "\r")):
                    handle.write("\n")
                handle.write(GITIGNORE_ENTRY + "\n")
        except OSError as exc:
            raise CredentialStoreError(f"Could not update .gitignore: {exc}") from exc
        return True
    try:
        target.write_text(GITIGNORE_ENTRY + "\n", encoding="utf-8", newline="\n")
    except OSError as exc:
        raise CredentialStoreError(f"Could not create .gitignore: {exc}") from exc
    return True


def _provider_entry_name(data: Mapping[str, Any], provider: str) -> str | None:
    normalized = str(provider or "").strip().lower()
    if not normalized:
        return None
    for key in data:
        if not isinstance(key, str) or key.strip().lower() in _RESERVED_SECTIONS:
            continue
        if key.strip().lower() == normalized:
            return key
    return None


def _provider_key_from_entry(entry: Any) -> str | None:
    if isinstance(entry, str):
        value = entry.strip()
        return value or None
    if not isinstance(entry, Mapping):
        return None
    entry_type = entry.get("type", "api_key")
    if isinstance(entry_type, str) and entry_type.strip().lower() not in {"api_key", "api-key"}:
        return None
    for field_name in ("key", "api_key", "apiKey"):
        value = entry.get(field_name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def get_stored_provider_key(workspace: Path | str, provider: str) -> str | None:
    """Return the stored provider key or None; raises on malformed storage."""
    data = read_auth_data(workspace)
    entry_name = _provider_entry_name(data, provider)
    if entry_name is None:
        return None
    return _provider_key_from_entry(data.get(entry_name))


def stored_provider_keys(workspace: Path | str) -> tuple[str, ...]:
    """Return all stored provider keys for redaction only; never log them."""
    try:
        data = read_auth_data(workspace)
    except CredentialStoreError:
        return ()
    keys: list[str] = []
    for name, entry in data.items():
        if not isinstance(name, str) or name.strip().lower() in _RESERVED_SECTIONS:
            continue
        key = _provider_key_from_entry(entry)
        if key:
            keys.append(key)
    return tuple(keys)


def stored_provider_names(workspace: Path | str) -> list[str]:
    data = read_auth_data(workspace)
    names: list[str] = []
    for key, value in data.items():
        if not isinstance(key, str) or key.strip().lower() in _RESERVED_SECTIONS:
            continue
        if _provider_key_from_entry(value) is not None or key.strip():
            names.append(key)
    return sorted(names, key=str.lower)


def store_provider_key(workspace: Path | str, provider: str, key: str) -> str:
    """Store one provider key atomically while preserving all other entries."""
    name = str(provider or "").strip().lower()
    if not name:
        raise CredentialStoreError("Provider name must be a non-empty string.")
    if name in _RESERVED_SECTIONS:
        raise CredentialStoreError(f"Provider name {name!r} is reserved.")
    if not isinstance(key, str) or not key.strip():
        raise CredentialStoreError("API key cannot be empty.")
    cleaned = key.strip()
    data = read_auth_data(workspace)
    existing = _provider_entry_name(data, name)
    target_name = existing if existing is not None else name
    updated = dict(data)
    updated[target_name] = {"type": "api_key", "key": cleaned}
    _atomic_write_auth(workspace, updated)
    ensure_auth_gitignored(workspace)
    return target_name


def remove_provider_key(workspace: Path | str, provider: str) -> bool:
    """Remove one stored provider key while preserving all other entries."""
    name = str(provider or "").strip().lower()
    if not name:
        raise CredentialStoreError("Provider name must be a non-empty string.")
    path = auth_file_path(workspace, create_dir=False)
    if not path.exists():
        return False
    data = read_auth_data(workspace)
    existing = _provider_entry_name(data, name)
    if existing is None:
        return False
    updated = dict(data)
    updated.pop(existing, None)
    _atomic_write_auth(workspace, updated)
    return True


def resolve_provider_credential(
    *,
    provider: str,
    provider_label: str,
    api_key_env: str = "",
    workspace: Path | str | None = None,
    config_api_key: str | None = None,
    explicit_config_key: bool = False,
    env: Mapping[str, str] | None = None,
) -> ResolvedCredential:
    """Resolve provider key: explicit config/session > env > dotenv > auth.json > config fallback."""
    if explicit_config_key and isinstance(config_api_key, str) and config_api_key.strip():
        return ResolvedCredential(config_api_key.strip(), "explicit_config")
    source_env = os.environ if env is None else env
    env_name = api_key_env.strip() if isinstance(api_key_env, str) else ""
    if env_name:
        value = source_env.get(env_name)
        if isinstance(value, str) and value.strip():
            return ResolvedCredential(value.strip(), "env")
        if workspace is not None:
            try:
                dotenv_value = resolve_api_key_from_dotenv(Path(workspace), env_name)
            except Exception:
                dotenv_value = None
            if dotenv_value and dotenv_value.strip():
                return ResolvedCredential(dotenv_value.strip(), "dotenv")
    if workspace is not None:
        stored = get_stored_provider_key(Path(workspace), provider)
        if stored:
            return ResolvedCredential(stored, "auth_file")
    if isinstance(config_api_key, str) and config_api_key.strip():
        return ResolvedCredential(config_api_key.strip(), "config")
    return ResolvedCredential(None, "none")


def resolve_config_credential(
    config: Any,
    workspace: Path | str | None,
    *,
    env: Mapping[str, str] | None = None,
) -> ResolvedCredential:
    """Resolve credentials for the selected configured provider.

    Precedence: explicit inline/session key (legacy) -> environment/.env ->
    ``.pico/auth.json``. Keys loaded from the environment during config loading
    are not treated as explicit overrides, so later environment/auth changes are
    honored and the environment always beats stored credentials.
    """
    from .config import provider_preset

    provider = str(getattr(config, "provider", "") or "").strip().lower()
    preset = provider_preset(provider, config=config)
    explicit = getattr(config, "_api_key_explicit", None)
    inline_key = getattr(config, "api_key", None)
    if explicit is None:
        explicit = bool(inline_key)
    env_name = str(getattr(config, "api_key_env", "") or preset.api_key_env or "").strip()
    if explicit and isinstance(inline_key, str) and inline_key.strip():
        return ResolvedCredential(inline_key.strip(), "explicit_config")
    # Legacy inline provider ``apiKey`` (if present) is explicit config, not
    # stored auth.json credentials. New configurations should prefer env refs
    # or ``.pico/auth.json``.
    if isinstance(preset.api_key, str) and preset.api_key.strip():
        return ResolvedCredential(preset.api_key.strip(), "explicit_config")
    return resolve_provider_credential(
        provider=provider,
        provider_label=preset.label,
        api_key_env=env_name,
        workspace=workspace,
        config_api_key=None,
        explicit_config_key=False,
        env=env,
    )


def missing_credential_error_message(
    *, provider: str, provider_label: str, api_key_env: str
) -> tuple[str, str]:
    """Return (message, hint) for missing provider credentials without secrets."""
    env_name = (api_key_env or "").strip()
    if env_name:
        setup = f"Set {env_name} or run:\npico auth set {provider}"
    else:
        setup = f"Run:\npico auth set {provider}"
    message = f"{provider_label} API key is not configured.\n\n{setup}"
    hint = f"Set {env_name} or run: pico auth set {provider}" if env_name else f"Run: pico auth set {provider}"
    return message, hint


__all__ = [
    "AUTH_FILE_REL",
    "CredentialStoreError",
    "GITIGNORE_ENTRY",
    "ResolvedCredential",
    "auth_file_path",
    "ensure_auth_gitignored",
    "get_stored_provider_key",
    "missing_credential_error_message",
    "read_auth_data",
    "remove_provider_key",
    "resolve_config_credential",
    "resolve_provider_credential",
    "store_provider_key",
    "stored_provider_keys",
    "stored_provider_names",
]
