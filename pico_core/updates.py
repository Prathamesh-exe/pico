"""Version discovery, installation detection, updates, notifications, and uninstall."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import total_ordering
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence

import httpx

from . import __version__
from .config import Config, validate_config
from .errors import ConfigError, PicoError

PICO_REPOSITORY = "Prathamesh-exe/pico"
GITHUB_API_URL = "https://api.github.com"
RELEASES_PER_PAGE = 30
UPDATE_NOTIFICATION_TEXT = "Update available! Run /update to upgrade PICO."
CHECKSUMS_ASSET = "checksums.txt"
MAX_RELEASE_JSON_BYTES = 2_000_000
MAX_CHECKSUM_FILE_BYTES = 500_000
MAX_ARCHIVE_BYTES = 200_000_000

SEMVER_RE = re.compile(
    r"^[vV]?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?(?:\+[0-9A-Za-z.-]+)?$"
)
PROJECT_NAME = "pico-agent"


class UpdateError(PicoError):
    """Base error for update, installation, and uninstall operations."""


class UpdateNetworkError(UpdateError):
    """Network/API failure while checking or downloading an update."""


class UpdateChecksumError(UpdateError):
    """Downloaded update artifact failed checksum validation."""


class UpdateInstallError(UpdateError):
    """An update could not be installed safely."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse_iso_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


@total_ordering
@dataclass(frozen=True)
class SemVer:
    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    @classmethod
    def parse(cls, value: str | "SemVer") -> "SemVer":
        if isinstance(value, SemVer):
            return value
        if not isinstance(value, str):
            raise UpdateError(f"Invalid semantic version: {value!r}")
        match = SEMVER_RE.fullmatch(value.strip())
        if match is None:
            raise UpdateError(f"Invalid semantic version: {value!r}")
        prerelease = tuple(match.group(4).split(".")) if match.group(4) else ()
        return cls(int(match.group(1)), int(match.group(2)), int(match.group(3)), prerelease)

    def __str__(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        return f"{base}-{'.'.join(self.prerelease)}" if self.prerelease else base

    def _compare(self, other: "SemVer") -> int:
        left = (self.major, self.minor, self.patch)
        right = (other.major, other.minor, other.patch)
        if left != right:
            return -1 if left < right else 1
        if self.prerelease == other.prerelease:
            return 0
        if not self.prerelease:
            return 1  # release > prerelease
        if not other.prerelease:
            return -1
        for a, b in zip(self.prerelease, other.prerelease):
            if a == b:
                continue
            a_num = a.isdigit()
            b_num = b.isdigit()
            if a_num and b_num:
                return -1 if int(a) < int(b) else 1
            if a_num != b_num:
                return -1 if a_num else 1  # numeric identifiers sort lower than strings
            return -1 if a < b else 1
        if len(self.prerelease) == len(other.prerelease):
            return 0
        return -1 if len(self.prerelease) < len(other.prerelease) else 1

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._compare(other) == 0

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._compare(other) < 0


def parse_version(value: str | SemVer) -> SemVer:
    return SemVer.parse(value)


def compare_versions(left: str | SemVer, right: str | SemVer) -> int:
    a = SemVer.parse(left)
    b = SemVer.parse(right)
    if a == b:
        return 0
    return -1 if a < b else 1


def is_newer_version(candidate: str | SemVer, current: str | SemVer) -> bool:
    return SemVer.parse(candidate) > SemVer.parse(current)


def version_channel(version: str | SemVer) -> str:
    return "beta" if SemVer.parse(version).prerelease else "stable"


def normalize_channel(channel: str | None) -> str:
    value = str(channel or "stable").strip().lower()
    if value not in {"stable", "beta"}:
        raise UpdateError("Update channel must be 'stable' or 'beta'.")
    return value


def release_matches_channel(version: str | SemVer, channel: str) -> bool:
    requested = normalize_channel(channel)
    parsed = SemVer.parse(version)
    if requested == "stable":
        return not parsed.prerelease
    return True  # beta accepts prerelease and stable; caller picks highest SemVer


SUPPORTED_PLATFORMS = (
    "linux-x86_64",
    "linux-arm64",
    "darwin-x86_64",
    "darwin-arm64",
    "windows-x86_64",
)


def normalize_os_name(system: str | None = None) -> str:
    value = str(system if system is not None else platform.system()).strip().lower()
    if value.startswith("linux"):
        return "linux"
    if value in {"darwin", "macos", "mac", "macosx"} or value.startswith("darwin"):
        return "darwin"
    if value.startswith("win"):
        return "windows"
    raise UpdateError(f"Unsupported operating system: {system or platform.system()!r}.")


def normalize_arch_name(machine: str | None = None) -> str:
    value = str(machine if machine is not None else platform.machine()).strip().lower()
    if value in {"x86_64", "x64", "amd64"}:
        return "x86_64"
    if value in {"arm64", "aarch64", "armv8", "armv8l"}:
        return "arm64"
    raise UpdateError(f"Unsupported CPU architecture: {machine or platform.machine()!r}.")


def platform_tag(system: str | None = None, machine: str | None = None) -> str:
    tag = f"{normalize_os_name(system)}-{normalize_arch_name(machine)}"
    if tag not in SUPPORTED_PLATFORMS:
        raise UpdateError(
            f"Unsupported platform {tag!r}. Supported platforms: {', '.join(SUPPORTED_PLATFORMS)}."
        )
    return tag


def asset_filename(version: str | SemVer, platform_name: str | None = None) -> str:
    clean = str(SemVer.parse(version))
    tag = platform_name or platform_tag()
    return f"pico-{clean}-{tag}.tar.gz"


@dataclass(frozen=True)
class ReleaseInfo:
    repository: str
    tag_name: str
    version: str
    semver: SemVer
    prerelease: bool = False
    draft: bool = False
    name: str = ""
    notes: str = ""
    published_at: str | None = None
    html_url: str | None = None
    assets: Mapping[str, str] = field(default_factory=dict)

    @property
    def channel(self) -> str:
        return "beta" if self.prerelease or self.semver.prerelease else "stable"

    def asset_url(self, name: str) -> str:
        existing = self.assets.get(name)
        if isinstance(existing, str) and existing:
            return existing
        return f"https://github.com/{self.repository}/releases/download/{self.tag_name}/{name}"

    def asset_names(self) -> list[str]:
        return sorted(self.assets)


def _parse_release(data: Mapping[str, Any], repository: str) -> ReleaseInfo:
    if not isinstance(data, Mapping):
        raise UpdateError("GitHub release response is not an object.")
    tag = data.get("tag_name")
    if not isinstance(tag, str) or not tag.strip():
        raise UpdateError("GitHub release response is missing tag_name.")
    tag = tag.strip()
    semver = SemVer.parse(tag)
    prerelease_flag = data.get("prerelease")
    prerelease = bool(prerelease_flag) if isinstance(prerelease_flag, bool) else bool(semver.prerelease)
    draft = bool(data.get("draft")) if isinstance(data.get("draft"), bool) else False
    assets: dict[str, str] = {}
    raw_assets = data.get("assets")
    if isinstance(raw_assets, list):
        for item in raw_assets:
            if not isinstance(item, Mapping):
                continue
            name = item.get("name")
            url = item.get("browser_download_url") or item.get("url")
            if isinstance(name, str) and isinstance(url, str) and url.startswith(("http://", "https://")):
                assets[name] = url
    return ReleaseInfo(
        repository=repository,
        tag_name=tag,
        version=str(semver),
        semver=semver,
        prerelease=prerelease,
        draft=draft,
        name=str(data.get("name") or tag),
        notes=str(data.get("body") or ""),
        published_at=str(data.get("published_at")) if data.get("published_at") else None,
        html_url=str(data.get("html_url")) if data.get("html_url") else None,
        assets=assets,
    )


def parse_checksums(text: str) -> dict[str, str]:
    checksums: dict[str, str] = {}
    if not isinstance(text, str):
        raise UpdateChecksumError("Checksum file is not text.")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, name = parts[0].strip().lower(), parts[1].strip()
        if name.startswith("*"):
            name = name[1:]
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            continue
        if name:
            checksums[name] = digest
    return checksums


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path | str, expected: str) -> None:
    actual = file_sha256(path)
    if actual.lower() != str(expected).strip().lower():
        raise UpdateChecksumError(
            f"Checksum verification failed for {Path(path).name}: expected {expected}, got {actual}."
        )


class UpdateClient:
    """Small GitHub Releases API/download client using existing httpx."""

    def __init__(
        self,
        repository: str = PICO_REPOSITORY,
        *,
        api_base: str = GITHUB_API_URL,
        timeout: float = 10.0,
        transport: httpx.BaseTransport | None = None,
        user_agent: str | None = None,
    ) -> None:
        self.repository = repository.strip("/")
        self.api_base = api_base.rstrip("/")
        self.timeout = float(timeout)
        self.user_agent = user_agent or f"pico/{__version__}"
        self._client = httpx.Client(
            timeout=self.timeout,
            follow_redirects=True,
            transport=transport,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "UpdateClient":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def _raise_http(self, response: httpx.Response, what: str) -> None:
        status = response.status_code
        body = ""
        try:
            body = response.text[:500]
        except Exception:
            body = ""
        lower = body.lower()
        remaining = str(response.headers.get("x-ratelimit-remaining", "")).strip()
        if status in {403, 429} and (
            "rate limit" in lower or remaining == "0" or status == 429
        ):
            raise UpdateNetworkError(
                "GitHub API rate limit reached. Try again later or check manually from github.com."
            )
        detail = ""
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict) and isinstance(parsed.get("message"), str):
                detail = f": {parsed['message'][:200]}"
        except Exception:
            pass
        if status == 404:
            raise UpdateNetworkError(f"GitHub resource not found for {what} (HTTP 404).")
        raise UpdateNetworkError(f"GitHub {what} failed (HTTP {status}){detail}.")

    def _get_json(self, path: str) -> Any:
        url = f"{self.api_base}{path}"
        try:
            response = self._client.get(url, headers={"Accept": "application/vnd.github+json"})
        except httpx.HTTPError as exc:
            raise UpdateNetworkError(f"Could not reach GitHub: {exc}") from exc
        if response.status_code >= 400:
            self._raise_http(response, "API request")
        if len(response.content) > MAX_RELEASE_JSON_BYTES:
            raise UpdateError("GitHub API response is unexpectedly large.")
        try:
            return response.json()
        except ValueError as exc:
            raise UpdateError("GitHub API returned invalid JSON.") from exc

    def _list_releases(self) -> list[ReleaseInfo]:
        data = self._get_json(
            f"/repos/{self.repository}/releases?per_page={RELEASES_PER_PAGE}"
        )
        if not isinstance(data, list):
            raise UpdateError("GitHub releases response is not a list.")
        releases: list[ReleaseInfo] = []
        for item in data:
            if not isinstance(item, Mapping):
                continue
            try:
                release = _parse_release(item, self.repository)
            except UpdateError:
                continue
            if not release.draft:
                releases.append(release)
        return releases

    def fetch_latest_release(self, channel: str = "stable") -> ReleaseInfo:
        requested = normalize_channel(channel)
        if requested == "stable":
            try:
                data = self._get_json(f"/repos/{self.repository}/releases/latest")
                release = _parse_release(data, self.repository)
                if not release.draft and not release.prerelease and not release.semver.prerelease:
                    return release
            except UpdateNetworkError as exc:
                if "rate limit" not in str(exc).lower() and "HTTP 404" not in str(exc):
                    raise
            except UpdateError:
                pass
            releases = self._list_releases()
            candidates = [
                release
                for release in releases
                if not release.draft and release_matches_channel(release.version, "stable")
            ]
            if not candidates:
                raise UpdateError(f"No stable release was found for {self.repository}.")
            return max(candidates, key=lambda release: release.semver)

        releases = self._list_releases()
        candidates = [
            release
            for release in releases
            if not release.draft and release_matches_channel(release.version, requested)
        ]
        if not candidates:
            raise UpdateError(f"No {requested} release was found for {self.repository}.")
        return max(candidates, key=lambda release: release.semver)

    def download_text(self, url: str, *, max_bytes: int = MAX_CHECKSUM_FILE_BYTES) -> str:
        try:
            response = self._client.get(url, headers={"Accept": "application/octet-stream"})
        except httpx.HTTPError as exc:
            raise UpdateNetworkError(f"Could not download {url}: {exc}") from exc
        if response.status_code >= 400:
            self._raise_http(response, "download")
        content = response.content
        if len(content) > max_bytes:
            raise UpdateError("Downloaded text file is unexpectedly large.")
        return content.decode("utf-8", errors="replace")

    def download_asset(
        self,
        release: ReleaseInfo,
        asset_name: str,
        dest_dir: Path | str,
        *,
        max_bytes: int = MAX_ARCHIVE_BYTES,
    ) -> Path:
        url = release.asset_url(asset_name)
        destination_dir = Path(dest_dir)
        destination_dir.mkdir(parents=True, exist_ok=True)
        target = destination_dir / asset_name
        temp = destination_dir / f".{asset_name}.part-{uuid.uuid4().hex[:8]}"
        total = 0
        try:
            with self._client.stream(
                "GET",
                url,
                headers={"Accept": "application/octet-stream", "User-Agent": self.user_agent},
            ) as response:
                if response.status_code >= 400:
                    self._raise_http(response, "download")
                with temp.open("wb") as handle:
                    for chunk in response.iter_bytes():
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > max_bytes:
                            raise UpdateError(
                                f"Download for {asset_name} exceeds the {max_bytes} byte safety limit."
                            )
                        handle.write(chunk)
            if total == 0:
                raise UpdateError(f"Downloaded asset {asset_name} is empty.")
            os.replace(temp, target)
            return target
        except UpdateError:
            raise
        except httpx.HTTPError as exc:
            raise UpdateNetworkError(f"Could not download {asset_name}: {exc}") from exc
        except OSError as exc:
            raise UpdateError(f"Could not save downloaded {asset_name}: {exc}") from exc
        finally:
            if temp.exists():
                try:
                    temp.unlink()
                except OSError:
                    pass


# ----------------------------------------------------------------------- metadata


@dataclass
class UpdateMetadata:
    last_check: str | None = None
    latest_version: str | None = None
    last_notified_version: str | None = None
    dismissed_version: str | None = None
    channel: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "last_check": self.last_check,
            "latest_version": self.latest_version,
            "last_notified_version": self.last_notified_version,
            "dismissed_version": self.dismissed_version,
            "channel": self.channel,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "UpdateMetadata":
        if not isinstance(data, Mapping):
            return cls()
        def clean(key: str) -> str | None:
            value = data.get(key)
            return value.strip() if isinstance(value, str) and value.strip() else None
        channel = clean("channel")
        if channel not in {"stable", "beta"}:
            channel = None
        return cls(
            last_check=clean("last_check"),
            latest_version=clean("latest_version"),
            last_notified_version=clean("last_notified_version"),
            dismissed_version=clean("dismissed_version"),
            channel=channel,
        )


def default_update_metadata_path(home: Path | str | None = None) -> Path:
    root = Path(home).expanduser() if home is not None else Path.home()
    return root / ".config" / "pico" / "update-metadata.json"


class UpdateMetadataStore:
    """Small crash-safe store for non-sensitive update state."""

    def __init__(self, path: Path | str | None = None, *, home: Path | str | None = None) -> None:
        self.path = Path(path).expanduser() if path is not None else default_update_metadata_path(home)
        self._lock = threading.RLock()

    def load(self) -> UpdateMetadata:
        with self._lock:
            try:
                if not self.path.is_file() or self.path.is_symlink():
                    return UpdateMetadata()
                raw = self.path.read_text(encoding="utf-8")
                data = json.loads(raw)
            except (OSError, ValueError, UnicodeDecodeError):
                return UpdateMetadata()
            return UpdateMetadata.from_dict(data)

    def save(self, metadata: UpdateMetadata) -> bool:
        """Atomically save only when the minimal metadata object actually changed."""
        with self._lock:
            new_data = metadata.to_dict()
            if self.path.is_file() and not self.path.is_symlink():
                try:
                    existing = json.loads(self.path.read_text(encoding="utf-8"))
                except (OSError, ValueError, UnicodeDecodeError):
                    existing = None
                if isinstance(existing, dict) and UpdateMetadata.from_dict(existing).to_dict() == new_data:
                    return False
            if self.path.is_symlink():
                raise UpdateError("Refusing to write update metadata through a symbolic link.")
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temp = self.path.with_name(f"{self.path.name}.tmp-{uuid.uuid4().hex[:8]}")
                try:
                    temp.write_text(
                        json.dumps(new_data, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                        newline="\n",
                    )
                    os.replace(temp, self.path)
                finally:
                    if temp.exists():
                        try:
                            temp.unlink()
                        except OSError:
                            pass
                return True
            except OSError as exc:
                raise UpdateError(f"Could not save update metadata: {exc}") from exc


def update_check_due(
    metadata: UpdateMetadata,
    interval_hours: int,
    *,
    now: datetime | None = None,
) -> bool:
    last = _parse_iso_timestamp(metadata.last_check)
    if last is None:
        return True
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    elapsed = (current.astimezone(timezone.utc) - last).total_seconds()
    if elapsed < 0:
        return False
    return elapsed >= max(1, int(interval_hours)) * 3600


# --------------------------------------------------------------- installation info


@dataclass(frozen=True)
class Installation:
    method: str  # standalone | uv | pipx | development | unknown
    version: str
    app_root: Path
    launcher: Path | None = None
    install_root: Path | None = None
    install_info_path: Path | None = None
    bin_dir: Path | None = None
    platform: str | None = None
    python: str | None = None
    shell_rc_files: tuple[str, ...] = ()
    raw_info: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_standalone(self) -> bool:
        return self.method == "standalone"


def default_install_root(home: Path | str | None = None) -> Path:
    root = Path(home).expanduser() if home is not None else Path.home()
    return root / ".local" / "share" / "pico"


def default_bin_dir(home: Path | str | None = None) -> Path:
    root = Path(home).expanduser() if home is not None else Path.home()
    return root / ".local" / "bin"


def read_install_info(path: Path | str) -> dict[str, Any] | None:
    file_path = Path(path)
    try:
        if not file_path.is_file() or file_path.is_symlink():
            return None
        data = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    return data if isinstance(data, dict) else None


def detect_installation(
    *,
    app_root: Path | str | None = None,
    executable: Path | str | None = None,
    prefix: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    current_version: str | None = None,
) -> Installation:
    """Detect how the currently running PICO was installed."""
    app = Path(app_root).expanduser().resolve() if app_root is not None else Path(__file__).resolve().parents[1]
    env_map = os.environ if env is None else env
    version = str(current_version or __version__)
    executable_path = Path(executable).expanduser() if executable is not None else Path(sys.executable)
    prefix_path = Path(prefix).expanduser() if prefix is not None else Path(sys.prefix)

    roots: list[Path] = []
    env_root = env_map.get("PICO_INSTALL_ROOT")
    if isinstance(env_root, str) and env_root.strip():
        roots.append(Path(env_root).expanduser().resolve())
    roots.append(app.parent)
    if app.name.lower() == "application":
        roots.append(app.parent)
    seen_roots: set[Path] = set()
    for root in roots:
        try:
            root_resolved = root.resolve()
        except OSError:
            continue
        if root_resolved in seen_roots:
            continue
        seen_roots.add(root_resolved)
        info_path = root_resolved / "install.json"
        info = read_install_info(info_path)
        if not info or str(info.get("method") or "") != "standalone":
            continue
        raw_app_dir = info.get("application_dir")
        app_dir = Path(str(raw_app_dir)).expanduser() if isinstance(raw_app_dir, str) and raw_app_dir else root_resolved / "application"
        try:
            matches = app_dir.resolve() == app
        except OSError:
            matches = False
        if not matches:
            continue
        launcher = None
        if isinstance(info.get("launcher"), str) and info["launcher"].strip():
            launcher = Path(info["launcher"]).expanduser()
        bin_dir = None
        if isinstance(info.get("bin_dir"), str) and info["bin_dir"].strip():
            bin_dir = Path(info["bin_dir"]).expanduser()
        elif launcher is not None:
            bin_dir = launcher.parent
        shell_rc_files: list[str] = []
        raw_rc = info.get("shell_rc_files")
        if isinstance(raw_rc, list):
            shell_rc_files = [str(item) for item in raw_rc if isinstance(item, str) and item.strip()]
        platform_value = info.get("platform")
        return Installation(
            method="standalone",
            version=version,
            app_root=app,
            launcher=launcher,
            install_root=root_resolved,
            install_info_path=info_path,
            bin_dir=bin_dir,
            platform=str(platform_value) if isinstance(platform_value, str) and platform_value.strip() else None,
            python=str(info["python"]) if isinstance(info.get("python"), str) and info["python"].strip() else None,
            shell_rc_files=tuple(shell_rc_files),
            raw_info=info,
        )

    combined = f"{prefix_path}\n{executable_path}".lower()
    parts = [part.lower() for part in (*prefix_path.parts, *executable_path.parts)]
    if "pipx" in combined or any("pipx" in part for part in parts):
        return Installation("pipx", version, app)
    if ("uv" in parts and ("tools" in parts or "tool" in parts)) or "uv/tools" in combined or "uv\\tools" in combined:
        return Installation("uv", version, app)
    if (app / "pyproject.toml").is_file() and (app / "pico.py").is_file():
        return Installation("development", version, app)
    return Installation("unknown", version, app)


# ----------------------------------------------------------------------- results


@dataclass
class UpdateCheckResult:
    current_version: str
    latest_version: str
    update_available: bool
    channel: str
    checked_at: str
    release: ReleaseInfo | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "currentVersion": self.current_version,
            "latestVersion": self.latest_version,
            "updateAvailable": self.update_available,
            "channel": self.channel,
            "checkedAt": self.checked_at,
            "releaseTag": self.release.tag_name if self.release else None,
        }


@dataclass
class UpdateResult:
    ok: bool
    status: str  # updated | up-to-date | development | failed | confirmation-required | uninstalled
    message: str
    current_version: str = __version__
    latest_version: str | None = None
    method: str | None = None
    restart_required: bool = False
    removed_paths: list[str] = field(default_factory=list)
    preserved_paths: list[str] = field(default_factory=list)
    shell_files_updated: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "message": self.message,
            "currentVersion": self.current_version,
            "latestVersion": self.latest_version,
            "method": self.method,
            "restartRequired": self.restart_required,
            "removedPaths": list(self.removed_paths),
            "preservedPaths": list(self.preserved_paths),
            "shellFilesUpdated": list(self.shell_files_updated),
        }


@dataclass
class BackgroundUpdateCheck:
    service: "UpdateService"
    thread: threading.Thread
    done: threading.Event = field(default_factory=threading.Event)
    result: UpdateCheckResult | None = None
    error: Exception | None = None

    def wait(self, timeout: float | None = None) -> UpdateCheckResult | None:
        self.done.wait(timeout)
        return self.result


# ----------------------------------------------------------------------- helpers


def _default_runner(
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
    capture_output: bool = True,
    text: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command),
        capture_output=capture_output,
        text=text,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=dict(env) if env is not None else None,
        check=False,
    )


def _run_version_check(
    command: Sequence[str],
    expected_version: str,
    runner: Callable[..., Any],
    *,
    env: Mapping[str, str] | None = None,
    timeout: float = 20.0,
) -> tuple[bool, str]:
    try:
        completed = runner(list(command), env=env, timeout=timeout, capture_output=True, text=True)
    except Exception as exc:
        return False, f"{exc.__class__.__name__}: {exc}"
    stdout = str(getattr(completed, "stdout", "") or "")
    stderr = str(getattr(completed, "stderr", "") or "")
    code = getattr(completed, "returncode", 1)
    output = (stdout + "\n" + stderr).strip()
    expected = f"pico {SemVer.parse(expected_version)}"
    if code != 0:
        return False, f"command exited {code}: {output[:300]}"
    if expected not in output:
        return False, f"expected {expected!r}, got {output[:300]!r}"
    return True, output[:300]


def _safe_extract_tar(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    dest_resolved = destination.resolve()

    def validate_path(raw: str, label: str) -> PurePosixPath:
        normalized = raw.replace("\\", "/")
        if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
            raise UpdateInstallError(f"Unsafe absolute path in update archive: {label!r}")
        pure = PurePosixPath(normalized)
        if any(part in {"..", ""} for part in pure.parts):
            raise UpdateInstallError(f"Unsafe path in update archive: {label!r}")
        target = (destination / normalized).resolve()
        try:
            target.relative_to(dest_resolved)
        except ValueError as exc:
            raise UpdateInstallError(
                f"Update archive entry escapes extraction directory: {label!r}"
            ) from exc
        return pure

    try:
        with tarfile.open(archive, "r:gz") as tar:
            members = tar.getmembers()
            if not members:
                raise UpdateInstallError("Update archive is empty.")
            for member in members:
                validate_path(member.name, member.name)
                if member.islnk():
                    validate_path(member.linkname, member.linkname)
                elif not (member.isfile() or member.isdir()):
                    raise UpdateInstallError(
                        f"Unsupported entry type in update archive: {member.name!r}"
                    )
            for member in members:
                if member.isfile():
                    source = tar.extractfile(member)
                    if source is None:
                        raise UpdateInstallError(f"Could not read archive entry {member.name!r}.")
                    target = destination / member.name.replace("\\", "/")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with source, target.open("wb") as handle:
                        shutil.copyfileobj(source, handle)
                    try:
                        os.chmod(target, stat.S_IMODE(member.mode) or 0o644)
                    except OSError:
                        pass
                elif member.isdir():
                    (destination / member.name.replace("\\", "/")).mkdir(parents=True, exist_ok=True)
            for member in members:
                if not member.islnk():
                    continue
                link_target = destination / member.linkname.replace("\\", "/")
                if not link_target.is_file():
                    raise UpdateInstallError(
                        f"Hard link target is missing in update archive: {member.linkname!r}"
                    )
                target = destination / member.name.replace("\\", "/")
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(link_target, target)
                try:
                    os.chmod(target, stat.S_IMODE(member.mode) or 0o644)
                except OSError:
                    pass
    except UpdateInstallError:
        raise
    except (tarfile.TarError, OSError) as exc:
        raise UpdateInstallError(f"Could not extract update archive: {exc}") from exc


def _locate_bundle_root(extracted: Path) -> Path:
    def looks_like_app(path: Path) -> bool:
        return (path / "pico.py").is_file() and (path / "pico_core").is_dir()

    if looks_like_app(extracted):
        return extracted
    try:
        entries = [entry for entry in extracted.iterdir() if entry.is_dir()]
    except OSError as exc:
        raise UpdateInstallError(f"Could not inspect extracted update: {exc}") from exc
    candidates = [entry for entry in entries if looks_like_app(entry)]
    if len(candidates) == 1:
        return candidates[0]
    raise UpdateInstallError("Update archive does not contain a valid PICO application bundle.")


def _bundle_env(app_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    vendor = app_dir / "vendor"
    paths = [str(vendor), str(app_dir)]
    existing = env.get("PYTHONPATH")
    if existing:
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _write_json_atomic(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.tmp-{uuid.uuid4().hex[:8]}")
    try:
        temp.write_text(json.dumps(dict(data), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        os.replace(temp, path)
    finally:
        if temp.exists():
            try:
                temp.unlink()
            except OSError:
                pass


# ----------------------------------------------------------------------- updater


class UpdateService:
    """Coordinates checks, metadata, interactive notification, and update execution."""

    def __init__(
        self,
        config: Config,
        *,
        current_version: str | None = None,
        client: UpdateClient | None = None,
        store: UpdateMetadataStore | None = None,
        installation: Installation | None = None,
        ui: Any = None,
        now_fn: Callable[[], datetime] | None = None,
        runner: Callable[..., Any] | None = None,
        platform_name: str | None = None,
    ) -> None:
        self.config = config
        self.current_version = str(current_version or __version__)
        self.channel = normalize_channel(getattr(config, "updates_channel", "stable"))
        self.client = client or UpdateClient()
        self._owns_client = client is None
        self.store = store or UpdateMetadataStore()
        self._installation = installation
        self.ui = ui
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self.runner = runner or _default_runner
        self.platform_name = platform_name
        self._lock = threading.RLock()
        self._background: BackgroundUpdateCheck | None = None
        self._background_started = False
        self._closed = False

    def _now(self) -> datetime:
        value = self._now_fn()
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    def _now_iso(self) -> str:
        return self._now().isoformat(timespec="seconds").replace("+00:00", "Z")

    @property
    def automatic_enabled(self) -> bool:
        return bool(getattr(self.config, "updates_enabled", True))

    @property
    def interval_hours(self) -> int:
        try:
            return max(1, int(getattr(self.config, "updates_check_interval_hours", 24)))
        except (TypeError, ValueError):
            return 24

    def close(self) -> None:
        with self._lock:
            self._closed = True
            handle = self._background
        if handle is not None and handle.thread.is_alive() and handle.thread is not threading.current_thread():
            handle.thread.join(timeout=0.5)
        if self._owns_client:
            try:
                self.client.close()
            except Exception:
                pass

    def installation(self) -> Installation:
        if self._installation is None:
            self._installation = detect_installation(current_version=self.current_version)
        return self._installation

    def _check_network(self) -> UpdateCheckResult:
        release = self.client.fetch_latest_release(self.channel)
        checked_at = self._now_iso()
        metadata = self.store.load()
        metadata.last_check = checked_at
        metadata.latest_version = release.version
        metadata.channel = self.channel
        self.store.save(metadata)
        return UpdateCheckResult(
            current_version=self.current_version,
            latest_version=release.version,
            update_available=is_newer_version(release.version, self.current_version),
            channel=self.channel,
            checked_at=checked_at,
            release=release,
        )

    def check(self, *, force: bool = True) -> UpdateCheckResult:
        """Check GitHub for the latest compatible release and persist successful checks."""
        if not force:
            metadata = self.store.load()
            if not update_check_due(metadata, self.interval_hours, now=self._now()):
                cached = metadata.latest_version
                available = False
                latest = self.current_version
                if cached:
                    latest = cached
                    try:
                        available = is_newer_version(cached, self.current_version)
                    except UpdateError:
                        available = False
                return UpdateCheckResult(
                    current_version=self.current_version,
                    latest_version=latest,
                    update_available=available,
                    channel=self.channel,
                    checked_at=metadata.last_check or self._now_iso(),
                    release=None,
                )
        return self._check_network()

    def start_background_check(self) -> BackgroundUpdateCheck | None:
        """Start one non-blocking check per process if due and enabled."""
        with self._lock:
            if self._closed or not self.automatic_enabled:
                return None
            if not bool(getattr(self.config, "updates_check_on_startup", True)):
                return None
            if self._background_started:
                return None
            if not update_check_due(self.store.load(), self.interval_hours, now=self._now()):
                return None
            self._background_started = True
            handle = BackgroundUpdateCheck(
                service=self,
                thread=threading.Thread(target=self._background_main, name="pico-update-check", daemon=True),
            )
            self._background = handle
        handle.thread.start()
        return handle

    def _background_main(self) -> None:
        handle = self._background
        if handle is None:
            return
        try:
            result = self._check_network()
            handle.result = result
        except Exception as exc:  # background failures are silent; retry next startup
            handle.error = exc
            try:
                metadata = self.store.load()
                metadata.last_check = self._now_iso()
                metadata.channel = self.channel
                self.store.save(metadata)
            except Exception:
                pass
        finally:
            handle.done.set()

    def poll_notification(self) -> str | None:
        """Deliver a pending update notice from the UI thread (never the worker)."""
        handle = self._background
        if handle is not None and not handle.done.is_set():
            return None
        return self.notify_if_available()

    def notify_if_available(self) -> str | None:
        """Show the one-line notification once for a newly discovered eligible release."""
        if not self.automatic_enabled:
            return None
        if not bool(getattr(self.config, "updates_notify_on_new_release", True)):
            return None
        metadata = self.store.load()
        latest = metadata.latest_version
        if not latest:
            return None
        try:
            if not is_newer_version(latest, self.current_version):
                return None
        except UpdateError:
            return None
        if not release_matches_channel(latest, self.channel):
            return None
        if metadata.dismissed_version == latest:
            return None
        if metadata.last_notified_version == latest:
            return None
        updated = copy.deepcopy(metadata)
        updated.last_notified_version = latest
        updated.channel = self.channel
        try:
            self.store.save(updated)
        except UpdateError:
            return None
        callback = getattr(self.ui, "update_notification", None)
        if callable(callback):
            try:
                callback()
            except Exception:
                pass
        return UPDATE_NOTIFICATION_TEXT

    def dismiss(self) -> str | None:
        metadata = self.store.load()
        version = metadata.latest_version
        if not version:
            return None
        metadata.dismissed_version = version
        self.store.save(metadata)
        return version

    def update(self) -> UpdateResult:
        """Fetch the latest release and update the detected installation if available."""
        try:
            check = self.check(force=True)
        except UpdateError as exc:
            return UpdateResult(
                ok=False,
                status="failed",
                message=str(exc),
                current_version=self.current_version,
                method=self.installation().method,
            )
        if not check.update_available:
            return UpdateResult(
                ok=True,
                status="up-to-date",
                message=f"Pico {self.current_version} is already up to date.",
                current_version=self.current_version,
                latest_version=check.latest_version,
                method=self.installation().method,
            )
        installation = self.installation()
        assert check.release is not None
        if installation.method == "standalone":
            try:
                result = perform_standalone_update(
                    installation,
                    check.release,
                    self.client,
                    platform_name=self.platform_name or platform_tag(),
                    current_version=self.current_version,
                    runner=self.runner,
                )
            except UpdateError as exc:
                return UpdateResult(
                    ok=False,
                    status="failed",
                    message=str(exc),
                    current_version=self.current_version,
                    latest_version=check.latest_version,
                    method=installation.method,
                )
        elif installation.method == "uv":
            result = self._package_manager_update(
                ["uv", "tool", "upgrade", PROJECT_NAME],
                installation,
                check,
                label="uv",
            )
        elif installation.method == "pipx":
            result = self._package_manager_update(
                ["pipx", "upgrade", PROJECT_NAME],
                installation,
                check,
                label="pipx",
            )
        elif installation.method == "development":
            result = UpdateResult(
                ok=True,
                status="development",
                message=(
                    "Development installation detected. Update the checkout with `git pull` and "
                    "`uv sync`; use the installer for managed global updates."
                ),
                current_version=self.current_version,
                latest_version=check.latest_version,
                method=installation.method,
            )
        else:
            result = UpdateResult(
                ok=False,
                status="failed",
                message=(
                    "Could not determine how Pico was installed. Reinstall with the official "
                    "install script to enable managed updates."
                ),
                current_version=self.current_version,
                latest_version=check.latest_version,
                method=installation.method,
            )
        if result.ok and result.status == "updated":
            metadata = self.store.load()
            metadata.last_check = check.checked_at
            metadata.latest_version = check.latest_version
            metadata.last_notified_version = check.latest_version
            metadata.dismissed_version = None
            metadata.channel = self.channel
            try:
                self.store.save(metadata)
            except UpdateError:
                pass
        return result

    def _package_manager_update(
        self,
        command: Sequence[str],
        installation: Installation,
        check: UpdateCheckResult,
        *,
        label: str,
    ) -> UpdateResult:
        try:
            completed = self.runner(list(command), env=None, timeout=300, capture_output=True, text=True)
        except Exception as exc:
            return UpdateResult(
                ok=False,
                status="failed",
                message=(
                    f"{label} update failed: {exc}. Run `{' '.join(command)}` manually."
                ),
                current_version=self.current_version,
                latest_version=check.latest_version,
                method=installation.method,
            )
        code = getattr(completed, "returncode", 1)
        if code != 0:
            output = (str(getattr(completed, "stdout", "") or "") + "\n" + str(getattr(completed, "stderr", "") or "")).strip()
            return UpdateResult(
                ok=False,
                status="failed",
                message=(
                    f"{label} update failed (exit {code}). Run `{' '.join(command)}` manually."
                    + (f" Output: {output[-300:]}" if output else "")
                ),
                current_version=self.current_version,
                latest_version=check.latest_version,
                method=installation.method,
            )
        return UpdateResult(
            ok=True,
            status="updated",
            message=(
                f"Pico updated through {label} ({self.current_version} -> {check.latest_version}). "
                "Restart Pico to use the new version."
            ),
            current_version=self.current_version,
            latest_version=check.latest_version,
            method=installation.method,
            restart_required=True,
        )


def perform_standalone_update(
    installation: Installation,
    release: ReleaseInfo,
    client: UpdateClient,
    *,
    platform_name: str | None = None,
    current_version: str | None = None,
    runner: Callable[..., Any] | None = None,
    now: str | None = None,
) -> UpdateResult:
    """Download, verify, atomically replace, and verify a standalone installation."""
    launch_runner = runner or _default_runner
    current = str(current_version or installation.version or __version__)
    if not installation.is_standalone or installation.install_root is None:
        raise UpdateInstallError("Standalone update requires a standalone installation.")
    install_root = installation.install_root.resolve()
    app_dir = installation.app_root.resolve()
    info_path = installation.install_info_path or (install_root / "install.json")
    info_before = read_install_info(info_path) or dict(installation.raw_info)
    if not info_before:
        raise UpdateInstallError("Standalone installation metadata is missing; cannot update safely.")
    if app_dir.parent != install_root:
        raise UpdateInstallError(
            f"Application directory {app_dir} is outside the installation root {install_root}."
        )
    try:
        install_root.mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix=".update-", dir=install_root))
    except OSError as exc:
        raise UpdateInstallError(f"Could not create update staging directory: {exc}") from exc

    platform_value = platform_name or platform_tag()
    asset_name = asset_filename(release.version, platform_value)
    backup_app = install_root / f".application.backup-{uuid.uuid4().hex[:8]}"
    moved_old = False
    moved_new = False
    info_touched = False
    try:
        checksums_text = client.download_text(release.asset_url(CHECKSUMS_ASSET))
        checksums = parse_checksums(checksums_text)
        expected = checksums.get(asset_name)
        if not expected:
            raise UpdateChecksumError(
                f"Checksums file does not contain an entry for {asset_name}."
            )
        archive = client.download_asset(release, asset_name, work_dir)
        verify_sha256(archive, expected)
        extracted = work_dir / "extracted"
        _safe_extract_tar(archive, extracted)
        bundle_root = _locate_bundle_root(extracted)
        runtime_python = installation.python or sys.executable
        # Verify the staged application and its dependencies before touching the installation.
        ok, detail = _run_version_check(
            [runtime_python, str(bundle_root / "pico.py"), "--version"],
            release.version,
            launch_runner,
            env=_bundle_env(bundle_root),
        )
        if not ok:
            raise UpdateInstallError(f"Update verification failed before installation: {detail}")

        # Swap the application directory, keeping a backup until all checks pass.
        try:
            os.replace(app_dir, backup_app)
            moved_old = True
            os.replace(bundle_root, app_dir)
            moved_new = True
        except OSError as exc:
            raise UpdateInstallError(f"Could not replace application files: {exc}") from exc

        new_info = copy.deepcopy(info_before)
        new_info.update(
            {
                "method": "standalone",
                "version": release.version,
                "install_root": str(install_root),
                "application_dir": str(app_dir),
                "bin_dir": str(installation.bin_dir) if installation.bin_dir else new_info.get("bin_dir", ""),
                "launcher": str(installation.launcher) if installation.launcher else new_info.get("launcher", ""),
                "platform": platform_value,
                "python": runtime_python,
                "updated_at": now or utc_now_iso(),
            }
        )
        _write_json_atomic(info_path, new_info)
        info_touched = True

        # Verify the installed copy (and launcher when present) before committing the swap.
        ok, detail = _run_version_check(
            [runtime_python, str(app_dir / "pico.py"), "--version"],
            release.version,
            launch_runner,
            env=_bundle_env(app_dir),
        )
        if not ok:
            raise UpdateInstallError(f"Installed update verification failed: {detail}")
        if installation.launcher is not None and installation.launcher.exists():
            ok, detail = _run_version_check(
                [str(installation.launcher), "--version"],
                release.version,
                launch_runner,
                env=None,
            )
            if not ok:
                raise UpdateInstallError(f"Updated launcher verification failed: {detail}")
    except Exception as exc:
        # Roll back any change made to the live installation.
        if info_touched:
            try:
                _write_json_atomic(info_path, info_before)
            except Exception:
                pass
        if moved_new:
            try:
                if app_dir.exists():
                    shutil.rmtree(app_dir)
            except OSError:
                pass
        if moved_old and backup_app.exists():
            try:
                os.replace(backup_app, app_dir)
            except OSError:
                pass
        shutil.rmtree(work_dir, ignore_errors=True)
        if isinstance(exc, UpdateError):
            raise
        raise UpdateInstallError(f"Update failed and was rolled back: {exc}") from exc

    shutil.rmtree(work_dir, ignore_errors=True)
    shutil.rmtree(backup_app, ignore_errors=True)
    return UpdateResult(
        ok=True,
        status="updated",
        message=(
            f"Pico updated from {current} to {release.version}. "
            "Restart Pico to use the new version."
        ),
        current_version=current,
        latest_version=release.version,
        method="standalone",
        restart_required=True,
        metadata=new_info,
    )


# ----------------------------------------------------------------------- uninstall


SHELL_BLOCK_START = "# >>> pico installer >>>"
SHELL_BLOCK_END = "# <<< pico installer <<<"
LAUNCHER_MARKER = "# pico managed launcher"


def remove_shell_path_block(path: Path | str, bin_dir: Path | str | None = None) -> bool:
    """Remove only the managed PICO PATH block from a shell rc file."""
    rc = Path(path).expanduser()
    if not rc.is_file() or rc.is_symlink():
        return False
    try:
        text = rc.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    lines = text.splitlines(keepends=True)
    output: list[str] = []
    index = 0
    changed = False
    while index < len(lines):
        if lines[index].strip() == SHELL_BLOCK_START:
            end = None
            for probe in range(index + 1, len(lines)):
                if lines[probe].strip() == SHELL_BLOCK_END:
                    end = probe
                    break
            if end is not None:
                # Remove trailing blank line left by the block when it directly precedes it.
                index = end + 1
                changed = True
                continue
        output.append(lines[index])
        index += 1
    if not changed:
        return False
    try:
        temp = rc.with_name(f"{rc.name}.tmp-{uuid.uuid4().hex[:8]}")
        try:
            temp.write_text("".join(output), encoding="utf-8", newline="")
            os.replace(temp, rc)
        finally:
            if temp.exists():
                try:
                    temp.unlink()
                except OSError:
                    pass
    except OSError:
        return False
    return True


def _remove_owned_launcher(launcher: Path | None) -> list[str]:
    removed: list[str] = []
    if launcher is None:
        return removed
    path = Path(launcher)
    try:
        if not path.is_file() or path.is_symlink():
            return removed
        text = path.read_text(encoding="utf-8", errors="replace")
        if LAUNCHER_MARKER not in text:
            return removed
        path.unlink()
        removed.append(str(path))
    except OSError:
        pass
    return removed


def _safe_remove_tree(path: Path, *, root: Path) -> bool:
    try:
        resolved = path.resolve()
        root_resolved = root.resolve()
        resolved.relative_to(root_resolved)
    except (OSError, ValueError):
        return False
    if path.is_symlink() or not path.exists():
        return False
    try:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        return True
    except OSError:
        return False


def uninstall_pico(
    *,
    installation: Installation | None = None,
    config: Config | None = None,
    purge: bool = False,
    confirm_purge: Callable[[Sequence[Path]], bool] | None = None,
    home: Path | str | None = None,
    runner: Callable[..., Any] | None = None,
) -> UpdateResult:
    """Remove global PICO application files while preserving user data unless purged."""
    install = installation or detect_installation(current_version=__version__)
    home_root = Path(home).expanduser() if home is not None else Path.home()
    config_root = home_root / ".config" / "pico"
    pico_home = home_root / ".pico"
    data_candidates = [config_root, pico_home]
    if purge:
        confirmed = False
        if confirm_purge is not None:
            try:
                confirmed = bool(confirm_purge([config_root, pico_home]))
            except Exception:
                confirmed = False
        if not confirmed:
            return UpdateResult(
                ok=False,
                status="confirmation-required",
                message=(
                    "Nothing was removed. Purging Pico user data requires explicit confirmation; "
                    "run `pico uninstall --purge` interactively and type yes."
                ),
                current_version=install.version,
                method=install.method,
                preserved_paths=[str(path) for path in data_candidates],
            )

    removed: list[str] = []
    preserved: list[str] = []
    shell_files_updated: list[str] = []
    if install.method == "standalone":
        root = install.install_root
        if root is None:
            return UpdateResult(
                ok=False,
                status="failed",
                message="Standalone installation root is unknown; cannot uninstall safely.",
                current_version=install.version,
                method=install.method,
            )
        root = root.resolve()
        app_dir = install.app_root
        try:
            app_dir.resolve().relative_to(root)
        except (OSError, ValueError):
            return UpdateResult(
                ok=False,
                status="failed",
                message="Installation metadata points outside the install root; refusing to delete.",
                current_version=install.version,
                method=install.method,
                preserved_paths=[str(path) for path in data_candidates if path.exists()],
            )
        launcher = install.launcher
        removed.extend(_remove_owned_launcher(launcher))
        info = read_install_info(install.install_info_path or (root / "install.json")) or dict(install.raw_info)
        shell_rc_files = install.shell_rc_files
        if not shell_rc_files and isinstance(info.get("shell_rc_files"), list):
            shell_rc_files = tuple(str(item) for item in info["shell_rc_files"] if isinstance(item, str))
        for rc in shell_rc_files:
            if remove_shell_path_block(rc, install.bin_dir):
                shell_files_updated.append(rc)
        info_path = Path(install.install_info_path) if install.install_info_path else root / "install.json"
        if _safe_remove_tree(app_dir, root=root):
            removed.append(str(app_dir))
        if _safe_remove_tree(info_path, root=root):
            removed.append(str(info_path))
        # Remove only known PICO-created leftovers; never touch unrelated files.
        try:
            for entry in list(root.iterdir()):
                if entry.name.startswith(
                    (".application.backup-", ".update-", ".install-staging-")
                ):
                    if _safe_remove_tree(entry, root=root):
                        removed.append(str(entry))
            if root.is_dir() and not any(root.iterdir()):
                root.rmdir()
                removed.append(str(root))
        except OSError:
            pass
        preserved = [str(path) for path in data_candidates if path.exists()]
        preserved.append("Project-level .pico/ directories in your workspaces")
        message = (
            f"Uninstalled Pico {install.version} from {root}. "
            "Application files and the managed launcher were removed."
        )
    elif install.method in {"uv", "pipx"}:
        command = (
            ["uv", "tool", "uninstall", PROJECT_NAME]
            if install.method == "uv"
            else ["pipx", "uninstall", PROJECT_NAME]
        )
        run = runner or _default_runner
        try:
            completed = run(command, env=None, timeout=300, capture_output=True, text=True)
        except Exception as exc:
            return UpdateResult(
                ok=False,
                status="failed",
                message=f"Could not uninstall via {install.method}: {exc}. Run `{' '.join(command)}` manually.",
                current_version=install.version,
                method=install.method,
            )
        if getattr(completed, "returncode", 1) != 0:
            return UpdateResult(
                ok=False,
                status="failed",
                message=f"Could not uninstall via {install.method}. Run `{' '.join(command)}` manually.",
                current_version=install.version,
                method=install.method,
            )
        preserved = [str(path) for path in data_candidates if path.exists()]
        preserved.append("Project-level .pico/ directories in your workspaces")
        message = f"Uninstalled Pico through {install.method}. User data was preserved."
    else:
        return UpdateResult(
            ok=False,
            status="failed",
            message=(
                "Pico is running from a development or unknown installation. Remove the checkout "
                "manually or uninstall it with the package manager you used."
            ),
            current_version=install.version,
            method=install.method,
            preserved_paths=[str(path) for path in data_candidates if path.exists()],
        )

    if purge:
        for path in data_candidates:
            if path.exists() and _safe_remove_tree(path, root=home_root):
                removed.append(str(path))
            elif path.exists():
                preserved.append(str(path))
        preserved = ["Project-level .pico/ directories in your workspaces"]
        message += " User configuration, credentials, sessions, skills, and memory were deleted after confirmation."
    else:
        message += (
            " Preserved user configuration, credentials, sessions, skills, memory, and project .pico/ files."
        )
    return UpdateResult(
        ok=True,
        status="uninstalled",
        message=message,
        current_version=install.version,
        method=install.method,
        removed_paths=removed,
        preserved_paths=preserved,
        shell_files_updated=shell_files_updated,
    )


__all__ = [
    "BackgroundUpdateCheck",
    "CHECKSUMS_ASSET",
    "GITHUB_API_URL",
    "Installation",
    "LAUNCHER_MARKER",
    "PICO_REPOSITORY",
    "PROJECT_NAME",
    "ReleaseInfo",
    "SHELL_BLOCK_END",
    "SHELL_BLOCK_START",
    "SUPPORTED_PLATFORMS",
    "SemVer",
    "UPDATE_NOTIFICATION_TEXT",
    "UpdateCheckResult",
    "UpdateChecksumError",
    "UpdateClient",
    "UpdateError",
    "UpdateInstallError",
    "UpdateMetadata",
    "UpdateMetadataStore",
    "UpdateNetworkError",
    "UpdateResult",
    "UpdateService",
    "asset_filename",
    "compare_versions",
    "default_bin_dir",
    "default_install_root",
    "default_update_metadata_path",
    "detect_installation",
    "file_sha256",
    "is_newer_version",
    "normalize_arch_name",
    "normalize_channel",
    "normalize_os_name",
    "parse_checksums",
    "parse_version",
    "perform_standalone_update",
    "platform_tag",
    "release_matches_channel",
    "remove_shell_path_block",
    "uninstall_pico",
    "update_check_due",
    "utc_now_iso",
    "verify_sha256",
    "version_channel",
]
