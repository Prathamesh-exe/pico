"""Offline tests for installation detection, updates, notifications, and uninstall."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from pico_core.config import Config, load_config, validate_config
from pico_core.errors import ConfigError
from pico_core.tui.repl import _handle_command, run_repl
from pico_core.tui.ui import NullUI, RichUI
from pico_core.updates import (
    UPDATE_NOTIFICATION_TEXT,
    CHECKSUMS_ASSET,
    GITHUB_API_URL,
    PICO_REPOSITORY,
    PROJECT_NAME,
    SHELL_BLOCK_END,
    SHELL_BLOCK_START,
    SUPPORTED_PLATFORMS,
    Installation,
    ReleaseInfo,
    SemVer,
    UpdateCheckResult,
    UpdateChecksumError,
    UpdateClient,
    UpdateError,
    UpdateInstallError,
    UpdateMetadata,
    UpdateMetadataStore,
    UpdateNetworkError,
    UpdateResult,
    UpdateService,
    _safe_extract_tar,
    asset_filename,
    compare_versions,
    default_update_metadata_path,
    detect_installation,
    file_sha256,
    is_newer_version,
    normalize_arch_name,
    normalize_channel,
    normalize_os_name,
    parse_checksums,
    parse_version,
    perform_standalone_update,
    platform_tag,
    remove_shell_path_block,
    uninstall_pico,
    update_check_due,
    verify_sha256,
)
from tests.helpers import FakeUI, make_config


REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- helpers


class FakeClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = start or datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs: Any) -> None:
        self.now = self.now + timedelta(**kwargs)


class RecordingRunner:
    """Stand-in for subprocess.run used by update/uninstall subprocess calls."""

    def __init__(self, results: list[tuple[int, str, str]] | None = None) -> None:
        self.results = list(results or [])
        self.commands: list[list[str]] = []
        self.kwargs: list[dict[str, Any]] = []

    def __call__(self, command: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.commands.append(list(command))
        self.kwargs.append(kwargs)
        code, out, err = self.results.pop(0) if self.results else (0, "", "")
        return subprocess.CompletedProcess(list(command), code, out, err)


class StubUpdateClient:
    """Small in-memory client for service-level tests (no HTTP)."""

    def __init__(
        self,
        version: str = "0.2.0",
        *,
        error: Exception | None = None,
        block: threading.Event | None = None,
    ) -> None:
        self.release = make_release(version)
        self.error = error
        self.block = block
        self.started = threading.Event()
        self.calls = 0
        self.checksums_text = ""
        self.archives: dict[str, bytes] = {}
        self.downloads: list[str] = []
        self.closed = False

    def fetch_latest_release(self, channel: str = "stable") -> ReleaseInfo:
        self.calls += 1
        self.started.set()
        if self.block is not None and not self.block.wait(timeout=10):
            raise UpdateNetworkError("test block timed out")
        if self.error is not None:
            raise self.error
        return self.release

    def download_text(self, url: str, *, max_bytes: int = 500_000) -> str:
        self.downloads.append(url)
        return self.checksums_text

    def download_asset(
        self,
        release: ReleaseInfo,
        asset_name: str,
        dest_dir: Path | str,
        *,
        max_bytes: int = 200_000_000,
    ) -> Path:
        self.downloads.append(asset_name)
        target = Path(dest_dir) / asset_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.archives[asset_name])
        return target

    def close(self) -> None:
        self.closed = True


class FailingReplService:
    def check(self, *, force: bool = True) -> UpdateCheckResult:
        raise UpdateError("offline test")

    def update(self) -> UpdateResult:
        raise RuntimeError("boom test")


def make_fake_app(path: Path, version: str, marker: str) -> None:
    (path / "pico_core").mkdir(parents=True, exist_ok=True)
    (path / "vendor").mkdir(parents=True, exist_ok=True)
    (path / "pico_core" / "__init__.py").write_text(
        f'__version__ = "{version}"\n', encoding="utf-8"
    )
    (path / "pico_core" / "marker.txt").write_text(marker, encoding="utf-8")
    (path / "pico.py").write_text(
        "import sys\n"
        'if "--version" in sys.argv:\n'
        f'    print("pico {version}")\n',
        encoding="utf-8",
    )


def build_archive(
    base_dir: Path, version: str, marker: str, platform_name: str = "linux-x86_64"
) -> tuple[bytes, str]:
    base = base_dir / f"build-{version}-{marker}-{platform_name}"
    bundle = base / f"pico-{version}-{platform_name}"
    make_fake_app(bundle, version, marker)
    archive_path = base / f"pico-{version}-{platform_name}.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(bundle, arcname=bundle.name)
    return archive_path.read_bytes(), archive_path.name


def release_payload(
    version: str,
    asset_names: tuple[str, ...] | list[str] = (),
    *,
    prerelease: bool | None = None,
    draft: bool = False,
    body: str = "Release notes",
) -> dict[str, Any]:
    tag = f"v{version}"
    parsed_prerelease = bool(SemVer.parse(version).prerelease)
    return {
        "tag_name": tag,
        "name": f"Pico {version}",
        "body": body,
        "draft": draft,
        "prerelease": parsed_prerelease if prerelease is None else prerelease,
        "published_at": "2026-01-02T00:00:00Z",
        "html_url": f"https://github.com/{PICO_REPOSITORY}/releases/tag/{tag}",
        "assets": [
            {
                "name": name,
                "browser_download_url": (
                    f"https://github.com/{PICO_REPOSITORY}/releases/download/{tag}/{name}"
                ),
            }
            for name in asset_names
        ],
    }


def make_release(
    version: str, *, prerelease: bool | None = None, assets: tuple[str, ...] | None = None
) -> ReleaseInfo:
    parsed = SemVer.parse(version)
    names = assets or (f"pico-{version}-linux-x86_64.tar.gz", CHECKSUMS_ASSET)
    info = ReleaseInfo(
        repository=PICO_REPOSITORY,
        tag_name=f"v{version}",
        version=version,
        semver=parsed,
        prerelease=bool(parsed.prerelease) if prerelease is None else prerelease,
        draft=False,
        name=f"Pico {version}",
        notes="Release notes",
        published_at="2026-01-02T00:00:00Z",
        html_url=f"https://github.com/{PICO_REPOSITORY}/releases/tag/v{version}",
        assets={
            name: f"https://github.com/{PICO_REPOSITORY}/releases/download/v{version}/{name}"
            for name in names
        },
    )
    return info


def make_standalone_installation(
    home: Path,
    *,
    version: str = "0.1.0",
    marker: str = "old",
    with_launcher: bool = False,
    extra_info: dict[str, Any] | None = None,
) -> tuple[Installation, Path]:
    home = home.resolve()
    root = home / ".local" / "share" / "pico"
    app_dir = root / "application"
    make_fake_app(app_dir, version, marker)
    bin_dir = home / ".local" / "bin"
    info: dict[str, Any] = {
        "method": "standalone",
        "version": version,
        "install_root": str(root),
        "application_dir": str(app_dir),
        "launcher": str(bin_dir / "pico"),
        "bin_dir": str(bin_dir),
        "platform": "linux-x86_64",
        "python": sys.executable,
        "channel": "stable",
        "installed_at": "2026-01-01T00:00:00Z",
        "shell_rc_files": [str(home / ".bashrc")],
        "custom": "keep",
    }
    info.update(extra_info or {})
    (root / "install.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if with_launcher:
        bin_dir.mkdir(parents=True, exist_ok=True)
        launcher = bin_dir / "pico"
        launcher.write_text("#!/bin/sh\n# pico managed launcher\nexit 0\n", encoding="utf-8")
        launcher.chmod(0o755)
    installation = detect_installation(
        app_root=app_dir,
        env={"PICO_INSTALL_ROOT": str(root)},
        current_version=version,
    )
    assert installation.method == "standalone"
    return installation, root


def make_service(
    tmp_path: Path,
    client: Any,
    *,
    version: str = "0.1.0",
    installation: Installation | None = None,
    clock: FakeClock | None = None,
    runner: Any = None,
    config: Config | None = None,
    ui: FakeUI | None = None,
    store: UpdateMetadataStore | None = None,
) -> tuple[UpdateService, UpdateMetadataStore]:
    home = (tmp_path / "home").resolve()
    metadata_store = store or UpdateMetadataStore(
        home / ".config" / "pico" / "update-metadata.json"
    )
    cfg = config or make_config()
    service = UpdateService(
        cfg,
        current_version=version,
        client=client,
        store=metadata_store,
        installation=installation or Installation("development", version, tmp_path),
        ui=ui if ui is not None else FakeUI(),
        now_fn=clock,
        runner=runner,
        platform_name="linux-x86_64",
    )
    return service, metadata_store


def standalone_mock_transport(
    *,
    version: str = "0.2.0",
    archive: bytes,
    asset_name: str,
    checksums: str | None = None,
    requests: list[str] | None = None,
) -> httpx.MockTransport:
    payload = release_payload(version, (asset_name, CHECKSUMS_ASSET))
    checksum_text = (
        checksums
        if checksums is not None
        else f"{hashlib.sha256(archive).hexdigest()}  {asset_name}\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(str(request.url))
        path = request.url.path
        if path == f"/repos/{PICO_REPOSITORY}/releases/latest":
            return httpx.Response(200, json=payload)
        if path == f"/repos/{PICO_REPOSITORY}/releases":
            return httpx.Response(200, json=[payload])
        if path.endswith(f"/{CHECKSUMS_ASSET}"):
            return httpx.Response(200, text=checksum_text)
        if path.endswith(f"/{asset_name}"):
            return httpx.Response(200, content=archive)
        return httpx.Response(404, json={"message": "Not Found"})

    return httpx.MockTransport(handler)


# --------------------------------------------------------------------------- versions


def test_semver_parsing_ordering_and_channels() -> None:
    assert str(parse_version("v1.2.3")) == "1.2.3"
    assert str(parse_version("1.2.3-beta.1+build.7")) == "1.2.3-beta.1"
    assert parse_version("v2.0.0") == SemVer(2, 0, 0)
    assert compare_versions("1.2.3", "v1.2.3") == 0
    assert compare_versions("1.2.4", "1.2.3") == 1
    assert compare_versions("1.2.3", "1.2.4") == -1
    assert compare_versions("1.10.0", "1.9.9") == 1
    assert compare_versions("2.0.0", "2.0.0-beta.1") == 1
    assert compare_versions("1.0.0-alpha.1", "1.0.0-alpha.2") == -1
    assert compare_versions("1.0.0-alpha.2", "1.0.0-alpha.10") == -1
    assert compare_versions("1.0.0-1", "1.0.0-alpha") == -1
    assert compare_versions("1.0.0-alpha", "1.0.0-alpha.1") == -1
    assert is_newer_version("0.2.0", "0.1.0")
    assert not is_newer_version("0.1.0", "0.1.0")
    assert not is_newer_version("0.1.0", "0.2.0")
    assert not is_newer_version("0.2.0-beta.1", "0.2.0")
    for bad in ("", "1.2", "1.2.3.4", "v1.2.x", "release"):
        with pytest.raises(UpdateError):
            parse_version(bad)
    assert normalize_channel(" Stable ") == "stable"
    assert normalize_channel("beta") == "beta"
    with pytest.raises(UpdateError):
        normalize_channel("nightly")


def test_platform_detection_and_asset_names() -> None:
    assert normalize_os_name("Linux") == "linux"
    assert normalize_os_name("Darwin") == "darwin"
    assert normalize_os_name("Windows") == "windows"
    with pytest.raises(UpdateError):
        normalize_os_name("Plan9")
    assert normalize_arch_name("AMD64") == "x86_64"
    assert normalize_arch_name("x86_64") == "x86_64"
    assert normalize_arch_name("arm64") == "arm64"
    assert normalize_arch_name("aarch64") == "arm64"
    with pytest.raises(UpdateError):
        normalize_arch_name("riscv64")
    assert platform_tag("Linux", "x86_64") == "linux-x86_64"
    assert platform_tag("Darwin", "aarch64") == "darwin-arm64"
    assert platform_tag("Windows", "amd64") == "windows-x86_64"
    assert "linux-arm64" in SUPPORTED_PLATFORMS
    with pytest.raises(UpdateError):
        platform_tag("Linux", "mips")
    assert asset_filename("v0.2.0", "linux-x86_64") == "pico-0.2.0-linux-x86_64.tar.gz"
    assert asset_filename("0.2.0-beta.1", "darwin-arm64") == (
        "pico-0.2.0-beta.1-darwin-arm64.tar.gz"
    )


def test_checksum_parsing() -> None:
    digest_a = "a" * 64
    digest_b = "b" * 64
    text = (
        f"# comment\n{digest_a}  pico-0.2.0-linux-x86_64.tar.gz\n"
        f"{digest_b.upper()} *pico-0.3.0-darwin-arm64.tar.gz\n"
        "not-a-digest  ignored.tar.gz\n"
        "short line\n\n"
        f"{digest_a} checksums.txt\n"
    )
    assert parse_checksums(text) == {
        "pico-0.2.0-linux-x86_64.tar.gz": digest_a,
        "pico-0.3.0-darwin-arm64.tar.gz": digest_b,
        "checksums.txt": digest_a,
    }
    assert parse_checksums("") == {}


# --------------------------------------------------------------------------- GitHub client


def test_client_fetches_latest_stable_release_and_assets() -> None:
    asset = "pico-0.3.0-linux-x86_64.tar.gz"
    payload = release_payload("0.3.0", (asset, CHECKSUMS_ASSET), body="## Changes\n- Fixed")
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == f"/repos/{PICO_REPOSITORY}/releases/latest":
            return httpx.Response(200, json=payload)
        return httpx.Response(404, json={"message": "Not Found"})

    with UpdateClient(transport=httpx.MockTransport(handler)) as client:
        release = client.fetch_latest_release("stable")

    assert requests[0].headers["accept"] == "application/vnd.github+json"
    assert str(requests[0].url) == f"{GITHUB_API_URL}/repos/{PICO_REPOSITORY}/releases/latest"
    assert release.version == "0.3.0" and release.tag_name == "v0.3.0"
    assert release.channel == "stable"
    assert release.notes == "## Changes\n- Fixed"
    assert release.asset_names() == [CHECKSUMS_ASSET, asset]
    assert release.asset_url(asset) == (
        f"https://github.com/{PICO_REPOSITORY}/releases/download/v0.3.0/{asset}"
    )
    assert release.asset_url("missing.tar.gz").endswith("/v0.3.0/missing.tar.gz")


def test_client_stable_falls_back_when_latest_is_prerelease_and_skips_drafts() -> None:
    requested: list[str] = []
    stable_payload = release_payload("0.3.0")
    beta_payload = release_payload("0.4.0-beta.1", prerelease=True)
    draft_payload = release_payload("9.9.9", draft=True)

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        if request.url.path.endswith("/releases/latest"):
            return httpx.Response(200, json=beta_payload)
        if request.url.path.endswith("/releases"):
            return httpx.Response(200, json=[beta_payload, draft_payload, stable_payload])
        return httpx.Response(404, json={"message": "Not Found"})

    with UpdateClient(transport=httpx.MockTransport(handler)) as client:
        stable = client.fetch_latest_release("stable")
    assert stable.version == "0.3.0"
    assert requested[-1].endswith("/releases")
    assert requested[0].endswith("/releases/latest")

    requested.clear()

    def list_handler(request: httpx.Request) -> httpx.Response:
        requested.append(request.url.path)
        if request.url.path.endswith("/releases"):
            # GitHub may return releases out of semver order.
            return httpx.Response(
                200,
                json=[
                    release_payload("0.3.0"),
                    draft_payload,
                    release_payload("0.4.0-beta.1", prerelease=True),
                    release_payload("0.4.0-beta.2", prerelease=True),
                ],
            )
        return httpx.Response(404, json={"message": "Not Found"})

    with UpdateClient(transport=httpx.MockTransport(list_handler)) as client:
        beta = client.fetch_latest_release("beta")
    assert beta.version == "0.4.0-beta.2"
    assert beta.channel == "beta"
    assert all(path.endswith("/releases") for path in requested)


def test_client_reports_rate_limit_not_found_and_server_errors() -> None:
    responses = {
        "rate": httpx.Response(
            403,
            json={"message": "API rate limit exceeded"},
            headers={"x-ratelimit-remaining": "0"},
        ),
        "missing": httpx.Response(404, json={"message": "Not Found"}),
        "server": httpx.Response(500, json={"message": "Internal error"}),
    }
    state = {"mode": "rate"}

    def handler(request: httpx.Request) -> httpx.Response:
        mode = state["mode"]
        path = request.url.path
        if mode == "rate":
            return responses["rate"]
        if mode == "server":
            return responses["server"]
        if mode == "missing-list":
            if path.endswith("/releases/latest"):
                return responses["missing"]
            return httpx.Response(200, json=[])
        return responses["missing"]  # repo itself is missing (list endpoint 404s)

    with UpdateClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(UpdateNetworkError, match="rate limit"):
            client.fetch_latest_release("beta")
        state["mode"] = "missing-list"
        with pytest.raises(UpdateError, match="No stable release"):
            client.fetch_latest_release("stable")
        with pytest.raises(UpdateError, match="No beta release"):
            client.fetch_latest_release("beta")
        state["mode"] = "missing"
        with pytest.raises(UpdateNetworkError, match="HTTP 404"):
            client.fetch_latest_release("beta")
        state["mode"] = "server"
        with pytest.raises(UpdateNetworkError, match="HTTP 500"):
            client.fetch_latest_release("beta")
        with pytest.raises(UpdateNetworkError, match="HTTP 500"):
            client.download_text("https://example.test/checksums.txt")


def test_client_download_streaming_limits_and_checksum_verification(tmp_path: Path) -> None:
    payload = b"p" * 256
    asset_name = "pico-0.2.0-linux-x86_64.tar.gz"
    release = make_release("0.2.0")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("checksums.txt"):
            return httpx.Response(200, content=b"checksums")
        return httpx.Response(200, content=payload)

    with UpdateClient(transport=httpx.MockTransport(handler)) as client:
        saved = client.download_asset(release, asset_name, tmp_path / "download", max_bytes=512)
        assert saved.read_bytes() == payload
        assert saved.name == asset_name
        assert not list((tmp_path / "download").glob(".*.part-*"))

        with pytest.raises(UpdateError, match="safety limit"):
            client.download_asset(release, asset_name, tmp_path / "too-big", max_bytes=10)
        assert not list((tmp_path / "too-big").iterdir())

        assert client.download_text("https://example.test/checksums.txt", max_bytes=64) == "checksums"
        with pytest.raises(UpdateError, match="unexpectedly large"):
            client.download_text("https://example.test/checksums.txt", max_bytes=4)

    expected = hashlib.sha256(payload).hexdigest()
    assert file_sha256(saved) == expected
    verify_sha256(saved, expected.upper())
    with pytest.raises(UpdateChecksumError, match="Checksum verification failed"):
        verify_sha256(saved, "0" * 64)


# --------------------------------------------------------------------------- metadata/background


def test_metadata_store_is_minimal_atomic_and_corruption_tolerant(tmp_path: Path) -> None:
    home = tmp_path / "home"
    path = default_update_metadata_path(home)
    assert path == home / ".config" / "pico" / "update-metadata.json"
    store = UpdateMetadataStore(home=home)
    assert store.path == path
    assert store.load() == UpdateMetadata()

    metadata = UpdateMetadata(
        last_check="2026-01-01T00:00:00Z",
        latest_version="0.2.0-beta.1",
        last_notified_version="0.2.0-beta.1",
        dismissed_version="0.2.0-beta.1",
        channel="beta",
    )
    assert store.save(metadata) is True
    assert path.is_file()
    assert store.load() == metadata
    assert store.save(metadata) is False  # unchanged objects are not rewritten
    assert not list(path.parent.glob("*.tmp-*"))

    metadata.dismissed_version = "0.1.0"
    assert store.save(metadata) is True
    assert store.load().dismissed_version == "0.1.0"
    assert set(json.loads(path.read_text(encoding="utf-8"))) == {
        "last_check",
        "latest_version",
        "last_notified_version",
        "dismissed_version",
        "channel",
    }

    path.write_text("{not json", encoding="utf-8")
    assert store.load() == UpdateMetadata()
    path.write_text(json.dumps({"channel": "nightly", "latest_version": 5}), encoding="utf-8")
    loaded = store.load()
    assert loaded.channel is None and loaded.latest_version is None

    workspace = tmp_path / "project"
    workspace.mkdir()
    store_for_workspace = UpdateMetadataStore(home=home)
    metadata.latest_version = "0.3.0"
    assert store_for_workspace.save(metadata) is True
    assert not (workspace / ".pico").exists()


def test_metadata_store_refuses_symlinks(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text('{"latest_version": "0.2.0"}\n', encoding="utf-8")
    link = tmp_path / "update-metadata.json"
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available on this platform")
    store = UpdateMetadataStore(link)
    assert store.load() == UpdateMetadata()
    with pytest.raises(UpdateError, match="symbolic link"):
        store.save(UpdateMetadata(latest_version="0.3.0"))
    assert target.read_text(encoding="utf-8") == '{"latest_version": "0.2.0"}\n'


def test_update_check_due_and_metadata_roundtrip() -> None:
    now = datetime(2026, 1, 2, 12, 0, 0, tzinfo=timezone.utc)
    assert update_check_due(UpdateMetadata(), 24, now=now)
    # An unparseable timestamp is treated as "never checked" and retried.
    assert update_check_due(UpdateMetadata(last_check="garbage"), 24, now=now)
    fresh = UpdateMetadata(last_check="2026-01-02T00:00:00Z")
    assert not update_check_due(fresh, 24, now=now)
    assert update_check_due(fresh, 12, now=now)
    assert not update_check_due(
        UpdateMetadata(last_check="2026-01-03T00:00:00Z"), 24, now=now
    )
    roundtrip = UpdateMetadata.from_dict(UpdateMetadata(last_check="x", latest_version="0.2.0").to_dict())
    assert roundtrip.last_check == "x" and roundtrip.latest_version == "0.2.0"


def test_background_check_is_throttled_cached_and_delivered_on_poll(tmp_path: Path) -> None:
    clock = FakeClock()
    ui = FakeUI()
    stub = StubUpdateClient("0.2.0")
    service, store = make_service(tmp_path, stub, clock=clock, ui=ui)
    service._installation = Installation("development", "0.1.0", tmp_path)

    handle = service.start_background_check()
    assert handle is not None and handle.thread.daemon
    assert handle.wait(5) is not None
    assert handle.error is None and handle.result is not None
    assert handle.result.update_available is True
    assert handle.result.latest_version == "0.2.0"
    assert stub.calls == 1

    # The worker never prints; the UI receives the single-line notice on poll.
    assert ui.update_notifications == []
    assert service.poll_notification() == UPDATE_NOTIFICATION_TEXT
    assert ui.update_notifications == [UPDATE_NOTIFICATION_TEXT]
    assert service.poll_notification() is None
    metadata = store.load()
    assert metadata.latest_version == "0.2.0"
    assert metadata.last_notified_version == "0.2.0"
    assert metadata.last_check == "2026-01-01T00:00:00Z"

    # A second service within the interval uses cached state and makes no request.
    second = UpdateService(
        make_config(),
        current_version="0.1.0",
        client=stub,
        store=store,
        installation=service._installation,
        ui=ui,
        now_fn=clock,
        platform_name="linux-x86_64",
    )
    assert second.start_background_check() is None
    cached = second.check(force=False)
    assert cached.update_available is True
    assert cached.latest_version == "0.2.0"
    assert cached.release is None
    assert stub.calls == 1

    clock.advance(hours=23)
    assert second.start_background_check() is None
    assert stub.calls == 1

    clock.advance(hours=1)
    handle2 = second.start_background_check()
    assert handle2 is not None
    handle2.wait(5)
    assert stub.calls == 2
    # Repeated checks for the same version never produce a second notice.
    assert second.poll_notification() is None
    assert ui.update_notifications == [UPDATE_NOTIFICATION_TEXT]

    # Interval and enable flags are configurable.
    clock.advance(hours=24)
    disabled = UpdateService(
        make_config(updates_enabled=False),
        current_version="0.1.0",
        client=stub,
        store=store,
        installation=service._installation,
        ui=ui,
        now_fn=clock,
        platform_name="linux-x86_64",
    )
    assert disabled.start_background_check() is None
    assert disabled.poll_notification() is None
    assert disabled.notify_if_available() is None
    assert stub.calls == 2

    no_startup = UpdateService(
        make_config(updates_check_on_startup=False),
        current_version="0.1.0",
        client=stub,
        store=store,
        installation=service._installation,
        ui=ui,
        now_fn=clock,
        platform_name="linux-x86_64",
    )
    assert no_startup.start_background_check() is None
    assert stub.calls == 2

    custom_interval = UpdateService(
        make_config(updates_check_interval_hours=1),
        current_version="0.1.0",
        client=stub,
        store=store,
        installation=service._installation,
        ui=ui,
        now_fn=clock,
        platform_name="linux-x86_64",
    )
    handle3 = custom_interval.start_background_check()
    assert handle3 is not None
    handle3.wait(5)
    assert stub.calls == 3


def test_background_check_is_non_blocking(tmp_path: Path) -> None:
    clock = FakeClock()
    block = threading.Event()
    stub = StubUpdateClient("0.2.0", block=block)
    service, _store = make_service(tmp_path, stub, clock=clock)
    started = time.monotonic()
    handle = service.start_background_check()
    elapsed = time.monotonic() - started
    try:
        assert handle is not None
        assert elapsed < 0.5
        assert stub.started.wait(2.0)
        assert not handle.done.is_set()
        # No notice is emitted until the check finishes and the UI thread polls.
        assert service.poll_notification() is None
        block.set()
        assert handle.wait(5) is not None
        assert handle.error is None
        assert handle.result is not None and handle.result.latest_version == "0.2.0"
        assert service.poll_notification() == UPDATE_NOTIFICATION_TEXT
    finally:
        block.set()
        service.close()


def test_background_check_failure_is_silent_and_throttled(tmp_path: Path) -> None:
    clock = FakeClock()
    ui = FakeUI()
    stub = StubUpdateClient("0.2.0", error=UpdateNetworkError("network down"))
    service, store = make_service(tmp_path, stub, clock=clock, ui=ui)
    handle = service.start_background_check()
    assert handle is not None
    handle.wait(5)
    assert isinstance(handle.error, UpdateNetworkError)
    assert handle.result is None
    assert ui.update_notifications == []
    assert ui.infos == [] and ui.warnings == [] and ui.errors == []
    metadata = store.load()
    assert metadata.last_check == "2026-01-01T00:00:00Z"
    assert metadata.latest_version is None
    assert stub.calls == 1

    # Failed attempts also count toward the interval: no hot retry loops.
    retry = UpdateService(
        make_config(),
        current_version="0.1.0",
        client=stub,
        store=store,
        installation=Installation("development", "0.1.0", tmp_path),
        ui=ui,
        now_fn=clock,
        platform_name="linux-x86_64",
    )
    assert retry.start_background_check() is None
    assert stub.calls == 1
    cached_after_failure = retry.check(force=False)
    assert cached_after_failure.update_available is False
    assert cached_after_failure.latest_version == "0.1.0"
    assert cached_after_failure.release is None
    assert stub.calls == 1

    # Manual checks still work immediately, even while automatic checks are off.
    stub.error = None
    manual = UpdateService(
        make_config(updates_enabled=False),
        current_version="0.1.0",
        client=stub,
        store=store,
        installation=Installation("development", "0.1.0", tmp_path),
        ui=ui,
        now_fn=clock,
        platform_name="linux-x86_64",
        runner=RecordingRunner(),
    )
    manual.update()
    assert stub.calls == 2


def test_notifications_dedupe_dismiss_and_reappear_for_newer_version(tmp_path: Path) -> None:
    clock = FakeClock()
    ui = FakeUI()
    stub = StubUpdateClient("0.2.0")
    service, store = make_service(tmp_path, stub, clock=clock, ui=ui)

    metadata = store.load()
    metadata.last_check = "2026-01-01T00:00:00Z"
    metadata.latest_version = "0.2.0"
    metadata.channel = "stable"
    store.save(metadata)

    assert service.notify_if_available() == UPDATE_NOTIFICATION_TEXT
    assert service.notify_if_available() is None
    assert ui.update_notifications == [UPDATE_NOTIFICATION_TEXT]
    assert store.load().last_notified_version == "0.2.0"

    assert service.dismiss() == "0.2.0"
    assert store.load().dismissed_version == "0.2.0"
    assert service.notify_if_available() is None
    assert ui.update_notifications == [UPDATE_NOTIFICATION_TEXT]

    metadata = store.load()
    metadata.latest_version = "0.3.0"
    store.save(metadata)
    assert service.notify_if_available() == UPDATE_NOTIFICATION_TEXT
    assert ui.update_notifications == [UPDATE_NOTIFICATION_TEXT, UPDATE_NOTIFICATION_TEXT]
    assert store.load().last_notified_version == "0.3.0"
    assert store.load().dismissed_version == "0.2.0"
    assert service.dismiss() == "0.3.0"
    assert service.notify_if_available() is None


def test_notifications_ignore_older_invalid_and_wrong_channel_versions(tmp_path: Path) -> None:
    clock = FakeClock()
    ui = FakeUI()
    stub = StubUpdateClient("0.2.0")
    service, store = make_service(tmp_path, stub, clock=clock, ui=ui)
    for latest in ("0.0.9", "not-a-version", "0.3.0-beta.1", None):
        metadata = store.load()
        metadata.latest_version = latest
        metadata.dismissed_version = None
        store.save(metadata)
        assert service.notify_if_available() is None
    assert ui.update_notifications == []

    beta_ui = FakeUI()
    beta_service, beta_store = make_service(
        tmp_path / "beta", stub, clock=clock, ui=beta_ui,
        config=make_config(updates_channel="beta"),
    )
    metadata = beta_store.load()
    metadata.latest_version = "0.3.0-beta.1"
    metadata.channel = "beta"
    beta_store.save(metadata)
    assert beta_service.notify_if_available() == UPDATE_NOTIFICATION_TEXT
    assert beta_ui.update_notifications == [UPDATE_NOTIFICATION_TEXT]

    quiet_ui = FakeUI()
    quiet_service, quiet_store = make_service(
        tmp_path / "quiet", stub, clock=clock, ui=quiet_ui,
        config=make_config(updates_notify_on_new_release=False),
    )
    metadata = quiet_store.load()
    metadata.latest_version = "0.2.0"
    quiet_store.save(metadata)
    assert quiet_service.notify_if_available() is None
    assert quiet_ui.update_notifications == []


# --------------------------------------------------------------------------- standalone update


def test_standalone_update_downloads_verifies_replaces_and_preserves_user_data(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    installation, root = make_standalone_installation(home, version="0.1.0", marker="old")
    workspace = tmp_path / "project"
    project_memory = workspace / ".pico" / "memory" / "notes.md"
    project_memory.parent.mkdir(parents=True)
    project_memory.write_text("project memory", encoding="utf-8")
    config_file = home / ".config" / "pico" / "config.json"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text('{"api_key": "secret"}', encoding="utf-8")
    session_file = home / ".pico" / "sessions" / "s1.jsonl"
    session_file.parent.mkdir(parents=True)
    session_file.write_text('{"type": "session"}\n', encoding="utf-8")
    skill_file = home / ".pico" / "skills" / "custom" / "SKILL.md"
    skill_file.parent.mkdir(parents=True)
    skill_file.write_text("# Custom skill\n", encoding="utf-8")

    archive, asset_name = build_archive(tmp_path / "artifacts", "0.3.0", "new")
    requests: list[str] = []
    transport = standalone_mock_transport(
        version="0.3.0", archive=archive, asset_name=asset_name, requests=requests
    )
    ui = FakeUI()
    store = UpdateMetadataStore(home / ".config" / "pico" / "update-metadata.json")
    with UpdateClient(transport=transport) as client:
        service = UpdateService(
            make_config(),
            current_version="0.1.0",
            client=client,
            store=store,
            installation=installation,
            ui=ui,
            platform_name="linux-x86_64",
        )
        result = service.update()

    assert result.ok is True
    assert result.status == "updated"
    assert result.current_version == "0.1.0"
    assert result.latest_version == "0.3.0"
    assert result.restart_required is True
    assert result.method == "standalone"
    assert "0.1.0" in result.message and "0.3.0" in result.message

    assert (installation.app_root / "pico_core" / "marker.txt").read_text(encoding="utf-8") == "new"
    info = json.loads(installation.install_info_path.read_text(encoding="utf-8"))
    assert info["version"] == "0.3.0"
    assert info["method"] == "standalone"
    assert info["platform"] == "linux-x86_64"
    assert info["application_dir"] == str(installation.app_root)
    assert info["custom"] == "keep"
    assert info["shell_rc_files"] == [str(home / ".bashrc")]
    assert info["updated_at"].endswith("Z")

    assert config_file.read_text(encoding="utf-8") == '{"api_key": "secret"}'
    assert session_file.read_text(encoding="utf-8") == '{"type": "session"}\n'
    assert skill_file.read_text(encoding="utf-8") == "# Custom skill\n"
    assert project_memory.read_text(encoding="utf-8") == "project memory"
    assert not (workspace / ".pico" / "update-metadata.json").exists()
    assert not list(root.glob(".update-*"))
    assert not list(root.glob(".application.backup-*"))

    metadata = store.load()
    assert metadata.latest_version == "0.3.0"
    assert metadata.last_notified_version == "0.3.0"
    assert metadata.dismissed_version is None
    assert metadata.channel == "stable"

    assert any(f"/releases/download/v0.3.0/{CHECKSUMS_ASSET}" in url for url in requests)
    assert any(f"/releases/download/v0.3.0/{asset_name}" in url for url in requests)


def test_standalone_update_rejects_bad_checksum_and_keeps_old_install(tmp_path: Path) -> None:
    home = tmp_path / "home"
    installation, root = make_standalone_installation(home, version="0.1.0", marker="old")
    data_file = home / ".config" / "pico" / ".env"
    data_file.parent.mkdir(parents=True, exist_ok=True)
    data_file.write_text("OPENCODE_API_KEY=secret\n", encoding="utf-8")

    archive, asset_name = build_archive(tmp_path / "artifacts", "0.2.0", "corrupt")
    bad_checksums = f"{'0' * 64}  {asset_name}\n"
    transport = standalone_mock_transport(
        version="0.2.0", archive=archive, asset_name=asset_name, checksums=bad_checksums
    )
    with UpdateClient(transport=transport) as client:
        service = UpdateService(
            make_config(),
            current_version="0.1.0",
            client=client,
            store=UpdateMetadataStore(home / ".config" / "pico" / "update-metadata.json"),
            installation=installation,
            ui=FakeUI(),
            platform_name="linux-x86_64",
        )
        result = service.update()

    assert result.ok is False
    assert result.status == "failed"
    assert "checksum" in result.message.lower()
    assert (installation.app_root / "pico_core" / "marker.txt").read_text(encoding="utf-8") == "old"
    info = json.loads(installation.install_info_path.read_text(encoding="utf-8"))
    assert info["version"] == "0.1.0"
    assert data_file.read_text(encoding="utf-8") == "OPENCODE_API_KEY=secret\n"
    assert not list(root.glob(".update-*"))
    assert not list(root.glob(".application.backup-*"))


def test_standalone_update_missing_checksum_entry_fails_before_download(tmp_path: Path) -> None:
    home = tmp_path / "home"
    installation, root = make_standalone_installation(home, version="0.1.0", marker="old")
    archive, asset_name = build_archive(tmp_path / "artifacts", "0.2.0", "new")
    requests: list[str] = []
    transport = standalone_mock_transport(
        version="0.2.0",
        archive=archive,
        asset_name=asset_name,
        checksums=f"{'a' * 64}  some-other-asset.tar.gz\n",
        requests=requests,
    )
    release = make_release("0.2.0")
    with UpdateClient(transport=transport) as client:
        with pytest.raises(UpdateChecksumError, match="does not contain an entry"):
            perform_standalone_update(
                installation,
                release,
                client,
                platform_name="linux-x86_64",
                current_version="0.1.0",
            )
    assert any(CHECKSUMS_ASSET in url for url in requests)
    assert not any(asset_name in url for url in requests)
    assert (installation.app_root / "pico_core" / "marker.txt").read_text(encoding="utf-8") == "old"
    assert not list(root.glob(".update-*"))


def test_standalone_update_rolls_back_when_installed_verification_fails(tmp_path: Path) -> None:
    home = tmp_path / "home"
    installation, root = make_standalone_installation(home, version="0.1.0", marker="old")
    archive, asset_name = build_archive(tmp_path / "artifacts", "0.2.0", "new")
    transport = standalone_mock_transport(version="0.2.0", archive=archive, asset_name=asset_name)
    runner = RecordingRunner([(0, "pico 0.2.0", ""), (1, "", "installed copy is broken")])
    with UpdateClient(transport=transport) as client:
        with pytest.raises(UpdateInstallError, match="Installed update verification failed"):
            perform_standalone_update(
                installation,
                make_release("0.2.0"),
                client,
                platform_name="linux-x86_64",
                current_version="0.1.0",
                runner=runner,
            )
    assert (installation.app_root / "pico_core" / "marker.txt").read_text(encoding="utf-8") == "old"
    info = json.loads(installation.install_info_path.read_text(encoding="utf-8"))
    assert info["version"] == "0.1.0"
    assert len(runner.commands) == 2
    assert runner.commands[0][1].endswith("pico.py")
    assert ".update-" in runner.commands[0][1]
    assert runner.commands[1][1] == str(installation.app_root / "pico.py")
    assert not list(root.glob(".update-*"))
    assert not list(root.glob(".application.backup-*"))


def test_standalone_update_preflight_failure_leaves_install_untouched(tmp_path: Path) -> None:
    home = tmp_path / "home"
    installation, root = make_standalone_installation(home, version="0.1.0", marker="old")
    archive, asset_name = build_archive(tmp_path / "artifacts", "0.2.0", "new")
    transport = standalone_mock_transport(version="0.2.0", archive=archive, asset_name=asset_name)
    runner = RecordingRunner([(0, "pico 0.1.9", "")])
    with UpdateClient(transport=transport) as client:
        with pytest.raises(UpdateInstallError, match="before installation"):
            perform_standalone_update(
                installation,
                make_release("0.2.0"),
                client,
                platform_name="linux-x86_64",
                current_version="0.1.0",
                runner=runner,
            )
    assert len(runner.commands) == 1
    assert (installation.app_root / "pico_core" / "marker.txt").read_text(encoding="utf-8") == "old"
    assert json.loads(installation.install_info_path.read_text(encoding="utf-8"))["version"] == "0.1.0"
    assert not list(root.glob(".update-*"))
    assert not list(root.glob(".application.backup-*"))


def test_standalone_update_rolls_back_when_launcher_verification_fails(tmp_path: Path) -> None:
    home = tmp_path / "home"
    installation, root = make_standalone_installation(
        home, version="0.1.0", marker="old", with_launcher=True
    )
    archive, asset_name = build_archive(tmp_path / "artifacts", "0.2.0", "new")
    transport = standalone_mock_transport(version="0.2.0", archive=archive, asset_name=asset_name)
    runner = RecordingRunner(
        [
            (0, "pico 0.2.0", ""),
            (0, "pico 0.2.0", ""),
            (0, "pico 0.1.0", "launcher still runs old code"),
        ]
    )
    with UpdateClient(transport=transport) as client:
        with pytest.raises(UpdateInstallError, match="launcher verification failed"):
            perform_standalone_update(
                installation,
                make_release("0.2.0"),
                client,
                platform_name="linux-x86_64",
                current_version="0.1.0",
                runner=runner,
            )
    assert len(runner.commands) == 3
    assert (installation.app_root / "pico_core" / "marker.txt").read_text(encoding="utf-8") == "old"
    assert json.loads(installation.install_info_path.read_text(encoding="utf-8"))["version"] == "0.1.0"
    assert not list(root.glob(".update-*"))
    assert not list(root.glob(".application.backup-*"))


def test_safe_extract_rejects_traversal_absolute_paths_and_links(tmp_path: Path) -> None:
    def archive_with(member: tarfile.TarInfo, data: bytes = b"") -> Path:
        path = tmp_path / f"bad-{member.name.replace('/', '_').replace(':', '_')}.tar.gz"
        with tarfile.open(path, "w:gz") as tar:
            tar.addfile(member, io.BytesIO(data) if member.isfile() else None)
        return path

    traversal = tarfile.TarInfo("../escape.txt")
    traversal.size = 4
    with pytest.raises(UpdateInstallError, match="Unsafe path"):
        _safe_extract_tar(archive_with(traversal, b"evil"), tmp_path / "out1")
    assert not (tmp_path / "escape.txt").exists()

    absolute = tarfile.TarInfo("/tmp/pico-absolute-escape.txt")
    absolute.size = 4
    with pytest.raises(UpdateInstallError, match="absolute path"):
        _safe_extract_tar(archive_with(absolute, b"evil"), tmp_path / "out2")

    drive = tarfile.TarInfo("C:/escape.txt")
    drive.size = 4
    with pytest.raises(UpdateInstallError, match="absolute path"):
        _safe_extract_tar(archive_with(drive, b"evil"), tmp_path / "out3")

    link = tarfile.TarInfo("pico.py")
    link.type = tarfile.SYMTYPE
    link.linkname = "/etc/passwd"
    with pytest.raises(UpdateInstallError, match="Unsupported entry type"):
        _safe_extract_tar(archive_with(link), tmp_path / "out4")

    # A well-formed archive still extracts.
    good = tarfile.TarInfo("pico-0.2.0/pico.py")
    good.size = 4
    good.mode = 0o755
    dest = tmp_path / "out5"
    _safe_extract_tar(archive_with(good, b"pass"), dest)
    assert (dest / "pico-0.2.0" / "pico.py").read_bytes() == b"pass"

    # Hard links from dependency caches extract as regular file copies.
    hardlink_archive = tmp_path / "hardlink.tar.gz"
    with tarfile.open(hardlink_archive, "w:gz") as tar:
        tar.addfile(good, io.BytesIO(b"pass"))
        hardlink = tarfile.TarInfo("pico-0.2.0/hardlink.txt")
        hardlink.type = tarfile.LNKTYPE
        hardlink.linkname = "pico-0.2.0/pico.py"
        tar.addfile(hardlink)
    hardlink_dest = tmp_path / "out6"
    _safe_extract_tar(hardlink_archive, hardlink_dest)
    assert (hardlink_dest / "pico-0.2.0" / "hardlink.txt").read_bytes() == b"pass"


# --------------------------------------------------------------------------- update service methods


def test_update_service_package_manager_and_development_methods(tmp_path: Path) -> None:
    stub = StubUpdateClient("0.2.0")
    ui = FakeUI()

    uv_install = Installation("uv", "0.1.0", tmp_path / "app")
    uv_runner = RecordingRunner([(0, "upgraded", "")])
    service, store = make_service(
        tmp_path / "uv", stub, installation=uv_install, runner=uv_runner, ui=ui
    )
    result = service.update()
    assert result.ok and result.status == "updated" and result.method == "uv"
    assert uv_runner.commands == [["uv", "tool", "upgrade", PROJECT_NAME]]
    assert "restart" in result.message.lower()
    assert store.load().latest_version == "0.2.0"
    assert store.load().last_notified_version == "0.2.0"

    pipx_install = Installation("pipx", "0.1.0", tmp_path / "app")
    pipx_fail = RecordingRunner([(1, "", "pipx exploded")])
    service, _store = make_service(
        tmp_path / "pipx", stub, installation=pipx_install, runner=pipx_fail
    )
    result = service.update()
    assert not result.ok and result.status == "failed"
    assert "pipx update failed" in result.message
    assert "pipx upgrade pico-agent" in result.message
    assert "pipx exploded" in result.message
    assert pipx_fail.commands == [["pipx", "upgrade", PROJECT_NAME]]

    def raising_runner(command: Any, **kwargs: Any) -> Any:
        raise OSError("binary missing")

    service, _store = make_service(
        tmp_path / "pipx2", stub, installation=pipx_install, runner=raising_runner
    )
    result = service.update()
    assert not result.ok and "pipx update failed" in result.message

    dev_install = Installation("development", "0.1.0", REPO_ROOT)
    dev_runner = RecordingRunner()
    service, _store = make_service(
        tmp_path / "dev", stub, installation=dev_install, runner=dev_runner
    )
    result = service.update()
    assert result.ok and result.status == "development"
    assert "git pull" in result.message
    assert dev_runner.commands == []

    unknown_install = Installation("unknown", "0.1.0", tmp_path / "unknown")
    service, _store = make_service(
        tmp_path / "unknown", stub, installation=unknown_install, runner=RecordingRunner()
    )
    result = service.update()
    assert not result.ok and result.status == "failed"
    assert "Could not determine how Pico was installed" in result.message

    network_down = StubUpdateClient("0.2.0", error=UpdateNetworkError("offline"))
    service, _store = make_service(tmp_path / "offline", network_down, installation=uv_install)
    result = service.update()
    assert not result.ok and result.status == "failed" and "offline" in result.message


def test_update_service_reports_up_to_date_without_downloading(tmp_path: Path) -> None:
    stub = StubUpdateClient("0.1.0")
    runner = RecordingRunner()
    service, store = make_service(
        tmp_path, stub, installation=Installation("uv", "0.1.0", tmp_path),
        runner=runner, ui=FakeUI(),
    )
    result = service.update()
    assert result.ok and result.status == "up-to-date"
    assert "already up to date" in result.message
    assert runner.commands == [] and stub.downloads == []
    assert store.load().latest_version == "0.1.0"


def test_manual_update_works_when_automatic_updates_are_disabled(tmp_path: Path) -> None:
    stub = StubUpdateClient("0.2.0")
    runner = RecordingRunner()
    config = make_config(updates_enabled=False)
    service, _store = make_service(
        tmp_path, stub, installation=Installation("uv", "0.1.0", tmp_path),
        runner=runner, config=config, ui=FakeUI(),
    )
    assert service.start_background_check() is None
    assert stub.calls == 0
    result = service.update()
    assert result.ok and result.status == "updated"
    assert stub.calls == 1


# --------------------------------------------------------------------------- installation detection


def test_detect_installation_standalone_uv_pipx_development_and_unknown(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    standalone, root = make_standalone_installation(
        home,
        version="0.4.0",
        with_launcher=True,
        extra_info={"shell_rc_files": [str(home / ".zshrc")]},
    )
    assert standalone.method == "standalone"
    assert standalone.version == "0.4.0"
    assert standalone.install_root == root
    assert standalone.launcher == home.resolve() / ".local" / "bin" / "pico"
    assert standalone.bin_dir == home.resolve() / ".local" / "bin"
    assert standalone.install_info_path == root / "install.json"
    assert standalone.shell_rc_files == (str(home.resolve() / ".zshrc"),)
    assert standalone.platform == "linux-x86_64"
    assert standalone.is_standalone is True

    other_home = tmp_path / "other-home"
    _, other_root = make_standalone_installation(other_home)
    # Without an install marker, the same tree is not misdetected as standalone.
    (other_root / "install.json").unlink()
    orphan = detect_installation(
        app_root=other_root / "application", env={}, prefix=tmp_path / "prefix",
        executable=tmp_path / "python",
    )
    assert orphan.method == "unknown"

    uv_prefix = tmp_path / "uv" / "tools" / "pico-agent"
    uv = detect_installation(
        app_root=tmp_path / "site-packages",
        prefix=uv_prefix,
        executable=uv_prefix / "bin" / "python",
        env={},
    )
    assert uv.method == "uv"

    pipx_prefix = tmp_path / "pipx" / "venvs" / "pico-agent"
    pipx = detect_installation(
        app_root=tmp_path / "site-packages",
        prefix=pipx_prefix,
        executable=pipx_prefix / "bin" / "python",
        env={},
    )
    assert pipx.method == "pipx"

    development = detect_installation(
        app_root=REPO_ROOT,
        prefix=tmp_path / "plain-prefix",
        executable=tmp_path / "plain-prefix" / "bin" / "python",
        env={},
    )
    assert development.method == "development"

    unknown = detect_installation(
        app_root=tmp_path / "random-app",
        prefix=tmp_path / "plain-prefix",
        executable=tmp_path / "plain-prefix" / "bin" / "python",
        env={},
    )
    assert unknown.method == "unknown"


def test_detect_installation_ignores_mismatched_or_symlinked_install_info(tmp_path: Path) -> None:
    home = tmp_path / "home"
    installation, root = make_standalone_installation(home)
    info = json.loads(installation.install_info_path.read_text(encoding="utf-8"))
    info["application_dir"] = str(tmp_path / "somewhere-else")
    installation.install_info_path.write_text(json.dumps(info), encoding="utf-8")
    mismatched = detect_installation(
        app_root=installation.app_root, env={"PICO_INSTALL_ROOT": str(root)},
        prefix=tmp_path / "prefix", executable=tmp_path / "python",
    )
    assert mismatched.method != "standalone"

    target = tmp_path / "real-info.json"
    target.write_text(json.dumps(info), encoding="utf-8")
    link = root / "linked-root" / "install.json"
    link.parent.mkdir()
    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available on this platform")
    linked = detect_installation(
        app_root=root / "linked-root" / "application",
        env={"PICO_INSTALL_ROOT": str(root / "linked-root")},
        prefix=tmp_path / "prefix",
        executable=tmp_path / "python",
    )
    assert linked.method != "standalone"


# --------------------------------------------------------------------------- uninstall


def make_uninstall_fixture(tmp_path: Path) -> dict[str, Any]:
    home = (tmp_path / "home").resolve()
    installation, root = make_standalone_installation(
        home, version="0.3.0", marker="installed", with_launcher=True
    )
    bin_dir = home / ".local" / "bin"
    launcher = bin_dir / "pico"
    other_tool = bin_dir / "other-tool"
    other_tool.write_text("#!/bin/sh\necho keep\n", encoding="utf-8")
    rc = home / ".bashrc"
    rc.write_text(
        "# user config\n"
        "export FOO=bar\n"
        "\n"
        f"{SHELL_BLOCK_START}\n"
        f"PICO_BIN_DIR={str(bin_dir)!r}\n"
        'case ":$PATH:" in\n'
        '  *":$PICO_BIN_DIR:"*) ;;\n'
        '  *) export PATH="$PICO_BIN_DIR:$PATH" ;;\n'
        "esac\n"
        "unset PICO_BIN_DIR\n"
        f"{SHELL_BLOCK_END}\n"
        "\n"
        "# trailing user config\n"
        "export BAZ=1\n",
        encoding="utf-8",
    )
    info = json.loads(installation.install_info_path.read_text(encoding="utf-8"))
    info["shell_rc_files"] = [str(rc)]
    installation.install_info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    config_file = home / ".config" / "pico" / "config.json"
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_file.write_text('{"api_key": "secret"}', encoding="utf-8")
    credentials = home / ".config" / "pico" / ".env"
    credentials.write_text("OPENCODE_API_KEY=secret\n", encoding="utf-8")
    sessions = home / ".pico" / "sessions" / "abc.jsonl"
    sessions.parent.mkdir(parents=True)
    sessions.write_text('{"type": "session"}\n', encoding="utf-8")
    skills = home / ".pico" / "skills" / "custom" / "SKILL.md"
    skills.parent.mkdir(parents=True)
    skills.write_text("# Custom\n", encoding="utf-8")
    memory = home / ".pico" / "memory" / "notes.md"
    memory.parent.mkdir(parents=True)
    memory.write_text("remember this\n", encoding="utf-8")
    workspace = tmp_path / "project"
    project_memory = workspace / ".pico" / "memory" / "memo.md"
    project_memory.parent.mkdir(parents=True)
    project_memory.write_text("project notes\n", encoding="utf-8")
    project_auth = workspace / ".pico" / "auth.json"
    project_auth.write_text(
        '{"openrouter": {"type": "api_key", "key": "project-stored-key"}}\n',
        encoding="utf-8",
    )
    installation = detect_installation(
        app_root=installation.app_root,
        env={"PICO_INSTALL_ROOT": str(root)},
        current_version="0.3.0",
    )
    return {
        "home": home,
        "installation": installation,
        "root": root,
        "app_dir": installation.app_root,
        "launcher": launcher,
        "other_tool": other_tool,
        "bin_dir": bin_dir,
        "rc": rc,
        "info_path": installation.install_info_path,
        "config_file": config_file,
        "credentials": credentials,
        "sessions": sessions,
        "skills": skills,
        "memory": memory,
        "workspace": workspace,
        "project_memory": project_memory,
        "project_auth": project_auth,
    }


def test_uninstall_removes_only_application_and_preserves_all_user_data(tmp_path: Path) -> None:
    fx = make_uninstall_fixture(tmp_path)
    (fx["root"] / ".install-staging-123").mkdir()
    (fx["root"] / ".update-old").mkdir()
    result = uninstall_pico(installation=fx["installation"], home=fx["home"])

    assert result.ok is True
    assert result.status == "uninstalled"
    assert result.method == "standalone"
    assert not fx["app_dir"].exists()
    assert not fx["info_path"].exists()
    assert not fx["launcher"].exists()
    assert not fx["root"].exists()
    assert str(fx["app_dir"]) in result.removed_paths
    assert str(fx["launcher"]) in result.removed_paths
    assert str(fx["root"]) in result.removed_paths
    assert result.shell_files_updated == [str(fx["rc"])]
    assert "Preserved user configuration" in result.message

    # Shell config keeps unrelated content and loses only the managed block.
    rc_text = fx["rc"].read_text(encoding="utf-8")
    assert SHELL_BLOCK_START not in rc_text and SHELL_BLOCK_END not in rc_text
    assert "PICO_BIN_DIR" not in rc_text
    for line in ("# user config", "export FOO=bar", "# trailing user config", "export BAZ=1"):
        assert line in rc_text

    # Unrelated tools and all user data survive byte-for-byte.
    assert fx["other_tool"].read_text(encoding="utf-8") == "#!/bin/sh\necho keep\n"
    assert fx["config_file"].read_text(encoding="utf-8") == '{"api_key": "secret"}'
    assert fx["credentials"].read_text(encoding="utf-8") == "OPENCODE_API_KEY=secret\n"
    assert fx["sessions"].read_text(encoding="utf-8") == '{"type": "session"}\n'
    assert fx["skills"].read_text(encoding="utf-8") == "# Custom\n"
    assert fx["memory"].read_text(encoding="utf-8") == "remember this\n"
    assert fx["project_memory"].read_text(encoding="utf-8") == "project notes\n"
    assert (
        fx["project_auth"].read_text(encoding="utf-8")
        == '{"openrouter": {"type": "api_key", "key": "project-stored-key"}}\n'
    )
    preserved = " ".join(result.preserved_paths)
    assert str(fx["home"] / ".config" / "pico") in preserved
    assert str(fx["home"] / ".pico") in preserved
    assert "Project-level .pico/" in preserved


def test_uninstall_does_not_delete_foreign_launcher_or_unrelated_install_root_files(
    tmp_path: Path,
) -> None:
    fx = make_uninstall_fixture(tmp_path)
    fx["launcher"].write_text("#!/bin/sh\necho my own pico wrapper\n", encoding="utf-8")
    unrelated = fx["root"] / "notes.txt"
    unrelated.write_text("keep me\n", encoding="utf-8")

    result = uninstall_pico(installation=fx["installation"], home=fx["home"])
    assert result.ok is True
    assert fx["launcher"].read_text(encoding="utf-8") == "#!/bin/sh\necho my own pico wrapper\n"
    assert unrelated.read_text(encoding="utf-8") == "keep me\n"
    assert fx["root"].is_dir()
    assert not fx["app_dir"].exists() and not fx["info_path"].exists()
    assert str(fx["root"]) not in result.removed_paths
    assert SHELL_BLOCK_START not in fx["rc"].read_text(encoding="utf-8")


def test_uninstall_purge_requires_explicit_confirmation(tmp_path: Path) -> None:
    fx = make_uninstall_fixture(tmp_path)

    result = uninstall_pico(
        installation=fx["installation"],
        home=fx["home"],
        purge=True,
        confirm_purge=lambda _paths: False,
    )
    assert not result.ok and result.status == "confirmation-required"
    assert "Nothing was removed" in result.message
    assert fx["app_dir"].exists() and fx["launcher"].exists()
    assert fx["config_file"].exists() and fx["sessions"].exists()

    def refuser(_paths: Any) -> bool:
        raise RuntimeError("no terminal available")

    result = uninstall_pico(
        installation=fx["installation"],
        home=fx["home"],
        purge=True,
        confirm_purge=refuser,
    )
    assert not result.ok and result.status == "confirmation-required"
    assert fx["app_dir"].exists() and fx["config_file"].exists()

    result = uninstall_pico(
        installation=fx["installation"], home=fx["home"], purge=True, confirm_purge=None
    )
    assert not result.ok and result.status == "confirmation-required"
    assert fx["app_dir"].exists() and fx["config_file"].exists()

    seen: dict[str, list[Path]] = {}

    def confirm(paths: Any) -> bool:
        seen["paths"] = list(paths)
        return True

    result = uninstall_pico(
        installation=fx["installation"],
        home=fx["home"],
        purge=True,
        confirm_purge=confirm,
    )
    assert result.ok is True and result.status == "uninstalled"
    assert seen["paths"] == [fx["home"] / ".config" / "pico", fx["home"] / ".pico"]
    assert not fx["app_dir"].exists() and not fx["launcher"].exists()
    assert not (fx["home"] / ".config" / "pico").exists()
    assert not (fx["home"] / ".pico").exists()
    # The project workspace is outside the purge scope and stays intact.
    assert fx["project_memory"].read_text(encoding="utf-8") == "project notes\n"
    assert "deleted after confirmation" in result.message
    assert str(fx["root"]) in result.removed_paths


def test_uninstall_package_manager_methods_development_and_safety_guards(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    config_dir = home / ".config" / "pico"
    config_dir.mkdir(parents=True)
    (config_dir / "config.json").write_text("{}", encoding="utf-8")
    pico_home = home / ".pico"
    pico_home.mkdir()
    (pico_home / "keep.txt").write_text("data", encoding="utf-8")

    uv_runner = RecordingRunner([(0, "uninstalled", "")])
    result = uninstall_pico(
        installation=Installation("uv", "0.1.0", tmp_path / "site"),
        home=home,
        runner=uv_runner,
    )
    assert result.ok and result.status == "uninstalled"
    assert uv_runner.commands == [["uv", "tool", "uninstall", PROJECT_NAME]]
    assert "preserved" in result.message.lower()
    assert (config_dir / "config.json").exists() and (pico_home / "keep.txt").exists()
    assert str(config_dir) in result.preserved_paths and str(pico_home) in result.preserved_paths

    pipx_runner = RecordingRunner([(1, "", "not installed")])
    result = uninstall_pico(
        installation=Installation("pipx", "0.1.0", tmp_path / "site"),
        home=home,
        runner=pipx_runner,
    )
    assert not result.ok and result.status == "failed"
    assert "pipx uninstall pico-agent" in result.message
    assert pipx_runner.commands == [["pipx", "uninstall", PROJECT_NAME]]
    assert (config_dir / "config.json").exists()

    def raising_runner(command: Any, **kwargs: Any) -> Any:
        raise OSError("uv missing")

    result = uninstall_pico(
        installation=Installation("uv", "0.1.0", tmp_path / "site"),
        home=home,
        runner=raising_runner,
    )
    assert not result.ok and "uv missing" in result.message

    dev_app = tmp_path / "dev-app"
    dev_app.mkdir()
    (dev_app / "pico.py").write_text("# dev checkout\n", encoding="utf-8")
    dev_runner = RecordingRunner()
    result = uninstall_pico(
        installation=Installation("development", "0.1.0", dev_app),
        home=home,
        runner=dev_runner,
    )
    assert not result.ok and result.status == "failed"
    assert "development or unknown installation" in result.message
    assert dev_runner.commands == []
    assert (dev_app / "pico.py").exists() and (config_dir / "config.json").exists()

    unknown_app = tmp_path / "unknown-app"
    unknown_app.mkdir()
    result = uninstall_pico(
        installation=Installation("unknown", "0.1.0", unknown_app), home=home
    )
    assert not result.ok and (unknown_app).exists()

    # Standalone metadata pointing outside the install root is never deleted.
    root = tmp_path / "safe-root"
    root.mkdir()
    outside = tmp_path / "outside-app"
    make_fake_app(outside, "0.1.0", "outside")
    rc = home / ".bashrc"
    rc.write_text(f"{SHELL_BLOCK_START}\nexport PATH=oops\n{SHELL_BLOCK_END}\n", encoding="utf-8")
    launcher = home / ".local" / "bin" / "pico"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\n# pico managed launcher\nexit 0\n", encoding="utf-8")
    evil = Installation(
        method="standalone",
        version="0.1.0",
        app_root=outside,
        launcher=launcher,
        install_root=root,
        install_info_path=root / "install.json",
        bin_dir=launcher.parent,
        shell_rc_files=(str(rc),),
        raw_info={"method": "standalone", "application_dir": str(outside)},
    )
    result = uninstall_pico(installation=evil, home=home)
    assert not result.ok and result.status == "failed"
    assert "outside the install root" in result.message
    assert outside.exists() and launcher.exists()
    assert SHELL_BLOCK_START in rc.read_text(encoding="utf-8")


def test_remove_shell_path_block_preserves_other_blocks_and_file(tmp_path: Path) -> None:
    rc = tmp_path / ".zshrc"
    original = (
        "export A=1\n"
        "# >>> other tool >>>\n"
        "export B=2\n"
        "# <<< other tool <<<\n"
        f"{SHELL_BLOCK_START}\n"
        "export PATH=/x:$PATH\n"
        f"{SHELL_BLOCK_END}\n"
        "export C=3\n"
    )
    rc.write_text(original, encoding="utf-8")
    assert remove_shell_path_block(rc, "/x") is True
    text = rc.read_text(encoding="utf-8")
    assert SHELL_BLOCK_START not in text and SHELL_BLOCK_END not in text
    assert "# >>> other tool >>>" in text and "export A=1" in text and "export C=3" in text
    assert remove_shell_path_block(rc, "/x") is False


# --------------------------------------------------------------------------- config and REPL/CLI


def test_update_config_defaults_validation_env_and_project_layering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pico_core.config as config_module

    monkeypatch.setattr(config_module, "USER_CONFIG_PATH", tmp_path / "user-config.json")
    monkeypatch.setattr(config_module, "USER_ENV_PATH", tmp_path / "user.env")
    defaults = Config()
    assert defaults.updates_enabled is True
    assert defaults.updates_channel == "stable"
    assert defaults.updates_check_on_startup is True
    assert defaults.updates_check_interval_hours == 24
    assert defaults.updates_notify_on_new_release is True

    workspace = tmp_path / "workspace"
    (workspace / ".pico").mkdir(parents=True)
    (workspace / ".pico" / "config.json").write_text(
        json.dumps(
            {
                "updates_enabled": False,
                "updates_channel": "BETA",
                "updates_check_on_startup": False,
                "updates_check_interval_hours": 6,
                "updates_notify_on_new_release": False,
            }
        ),
        encoding="utf-8",
    )
    project = load_config(workspace, env={})
    assert project.updates_enabled is False
    assert project.updates_channel == "beta"
    assert project.updates_check_on_startup is False
    assert project.updates_check_interval_hours == 6
    assert project.updates_notify_on_new_release is False

    overridden = load_config(
        workspace,
        env={
            "PICO_UPDATES_ENABLED": "true",
            "PICO_UPDATES_CHANNEL": "stable",
            "PICO_UPDATES_CHECK_INTERVAL_HOURS": "12",
            "PICO_UPDATES_CHECK_ON_STARTUP": "true",
            "PICO_UPDATES_NOTIFY_ON_NEW_RELEASE": "true",
        },
    )
    assert overridden.updates_enabled is True
    assert overridden.updates_channel == "stable"
    assert overridden.updates_check_on_startup is True
    assert overridden.updates_check_interval_hours == 12
    assert overridden.updates_notify_on_new_release is True

    with pytest.raises(ConfigError):
        load_config(workspace, env={"PICO_UPDATES_ENABLED": "sometimes"})
    for bad in (
        {"updates_channel": "nightly"},
        {"updates_check_interval_hours": 0},
        {"updates_check_interval_hours": 721},
        {"updates_enabled": "yes"},
        {"updates_check_on_startup": 1},
        {"updates_notify_on_new_release": "no"},
    ):
        with pytest.raises(ConfigError):
            validate_config(Config(**bad))


def test_ui_update_notification_is_one_exact_line() -> None:
    from rich.console import Console

    stream = io.StringIO()
    console = Console(
        file=stream,
        width=200,
        force_terminal=False,
        color_system=None,
        highlight=False,
    )
    ui = RichUI(console=console, show_reasoning=False)
    ui.update_notification()
    output = stream.getvalue().strip()
    assert output == UPDATE_NOTIFICATION_TEXT
    assert len(output.splitlines()) == 1
    assert NullUI().update_notification() is None


def test_repl_update_command_check_dismiss_and_notifications(tmp_path: Path) -> None:
    clock = FakeClock()
    ui = FakeUI()
    stub = StubUpdateClient("0.2.0")
    service, store = make_service(
        tmp_path,
        stub,
        clock=clock,
        ui=ui,
        installation=Installation("development", "0.1.0", REPO_ROOT),
    )
    agent = SimpleNamespace()

    assert _handle_command(agent, ui, "/update check", update_service=service) == (
        "handled",
        None,
    )
    assert "Update available: Pico 0.2.0" in ui.infos[-1]
    assert "Run /update" in ui.infos[-1]
    assert stub.calls == 1
    assert store.load().latest_version == "0.2.0"
    assert ui.update_notifications == []

    assert _handle_command(agent, ui, "/update dismiss", update_service=service) == (
        "handled",
        None,
    )
    assert "Dismissed update notification for Pico 0.2.0." in ui.infos[-1]
    assert store.load().dismissed_version == "0.2.0"

    assert _handle_command(agent, ui, "/update", update_service=service) == (
        "handled",
        None,
    )
    assert "Development installation detected" in ui.infos[-1]
    assert "git pull" in ui.infos[-1]

    assert _handle_command(agent, ui, "/update nonsense", update_service=service) == (
        "handled",
        None,
    )
    assert "Usage: /update [check|dismiss]" in ui.warnings[-1]

    # A newly discovered release is delivered once as the minimal TUI notice.
    stub.release = make_release("0.3.0")
    assert _handle_command(agent, ui, "/update check", update_service=service) == (
        "handled",
        None,
    )
    assert "Update available: Pico 0.3.0" in ui.infos[-1]
    assert service.poll_notification() == UPDATE_NOTIFICATION_TEXT
    assert ui.update_notifications == [UPDATE_NOTIFICATION_TEXT]
    assert service.poll_notification() is None

    dismiss_without_metadata = FakeUI()
    empty_service, _ = make_service(
        tmp_path / "empty", StubUpdateClient("0.2.0"), ui=dismiss_without_metadata
    )
    assert _handle_command(
        agent, dismiss_without_metadata, "/update dismiss", update_service=empty_service
    ) == ("handled", None)
    assert "No update notification to dismiss." in dismiss_without_metadata.infos[-1]

    failing_ui = FakeUI()
    failing = FailingReplService()
    assert _handle_command(agent, failing_ui, "/update check", update_service=failing) == (
        "handled",
        None,
    )
    assert "Update check failed: offline test" in failing_ui.warnings[-1]
    assert _handle_command(agent, failing_ui, "/update", update_service=failing) == (
        "handled",
        None,
    )
    assert "Update failed: boom test" not in failing_ui.warnings[-1]
    assert failing_ui.warnings[-1].startswith("Update failed:")
    assert "boom test" in failing_ui.warnings[-1]


def test_repl_polls_for_update_notification_before_each_prompt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import pico_core.tui.repl as repl_module

    monkeypatch.setenv("PICO_HISTORY", str(tmp_path / "history"))
    polls: list[int] = []
    prompts: list[int] = []

    class FakeService:
        def poll_notification(self) -> None:
            polls.append(len(prompts))
            return None

    class FakePromptSession:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def prompt(self, *args: Any, **kwargs: Any) -> str:
            prompts.append(1)
            if len(prompts) == 1:
                return "/help"
            return "/exit"

    monkeypatch.setattr(repl_module, "PromptSession", FakePromptSession)
    ui = FakeUI()
    agent = SimpleNamespace(
        plan_mode=False,
        config=SimpleNamespace(model="m"),
        permissions=SimpleNamespace(policy="ask"),
        plan=SimpleNamespace(progress="0/0"),
    )
    assert run_repl(agent, ui, update_service=FakeService()) == 0  # type: ignore[arg-type]
    assert len(polls) == 2
    assert polls == [0, 1] and prompts == [1, 1]


def test_cli_version_update_and_uninstall_commands(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import pico as pico_cli

    version_run = subprocess.run(
        [sys.executable, str(REPO_ROOT / "pico.py"), "--version"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert version_run.returncode == 0
    assert version_run.stdout.strip() == f"pico {pico_cli.__version__}"

    workspace = tmp_path / "workspace"
    (workspace / ".pico").mkdir(parents=True)
    (workspace / ".pico" / "config.json").write_text("{broken json", encoding="utf-8")
    monkeypatch.chdir(workspace)

    calls: dict[str, Any] = {}

    class FakeUpdateService:
        def __init__(self, config: Any, *, ui: Any = None, **kwargs: Any) -> None:
            calls["config"] = config
            self.ui = ui

        def check(self, *, force: bool = True) -> UpdateCheckResult:
            calls["force"] = force
            if fake_state.get("check_error") is not None:
                raise fake_state["check_error"]
            return UpdateCheckResult(
                current_version="0.1.0",
                latest_version="0.2.0",
                update_available=True,
                channel="stable",
                checked_at="2026-01-01T00:00:00Z",
                release=None,
            )

        def update(self) -> UpdateResult:
            calls["updated"] = calls.get("updated", 0) + 1
            return fake_state["update_result"]

        def close(self) -> None:
            calls["closed"] = calls.get("closed", 0) + 1

    fake_state: dict[str, Any] = {
        "update_result": UpdateResult(
            ok=True,
            status="updated",
            message="Updated via test.",
            current_version="0.1.0",
            latest_version="0.2.0",
            method="standalone",
            restart_required=True,
        )
    }
    monkeypatch.setattr(pico_cli, "UpdateService", FakeUpdateService)
    assert pico_cli.main(["update", "check"]) == 0
    output = capsys.readouterr().out
    assert "Update available: Pico 0.2.0" in output
    assert "pico update" in output
    assert calls["force"] is True and calls["closed"] == 1
    assert (workspace / ".pico" / "config.json").read_text(encoding="utf-8") == "{broken json"

    assert pico_cli.main(["update"]) == 0
    output = capsys.readouterr().out
    assert "Updated via test." in output
    assert calls["updated"] == 1 and calls["closed"] == 2

    fake_state["update_result"] = UpdateResult(
        ok=False, status="failed", message="Update failed via test.", method="standalone"
    )
    assert pico_cli.main(["update"]) == 1
    assert "Update failed via test." in capsys.readouterr().out

    fake_state["check_error"] = UpdateError("offline cli test")
    assert pico_cli.main(["update", "check"]) == 1
    assert "Update check failed: offline cli test" in capsys.readouterr().out

    assert pico_cli.main(["update", "bogus"]) == 2
    output = capsys.readouterr().out
    assert "Usage: pico update [check]" in output

    # Uninstall CLI: normal uninstall preserves data; purge requires interactive "yes".
    install = Installation("standalone", "0.1.0", tmp_path / "app")
    uninstall_calls: list[dict[str, Any]] = []

    def fake_uninstall(**kwargs: Any) -> UpdateResult:
        uninstall_calls.append(kwargs)
        if kwargs["purge"]:
            confirm = kwargs["confirm_purge"]
            confirmed = bool(confirm([tmp_path / "cfg"])) if confirm else False
            if not confirmed:
                return UpdateResult(
                    ok=False,
                    status="confirmation-required",
                    message="Purge needs confirmation.",
                    method="standalone",
                )
            return UpdateResult(
                ok=True,
                status="uninstalled",
                message="Purged Pico.",
                method="standalone",
                removed_paths=[str(tmp_path / "cfg")],
            )
        return UpdateResult(
            ok=True,
            status="uninstalled",
            message="Removed Pico.",
            method="standalone",
            removed_paths=[str(tmp_path / "app")],
            preserved_paths=[str(tmp_path / "cfg")],
            shell_files_updated=[str(tmp_path / ".bashrc")],
        )

    monkeypatch.setattr(pico_cli, "detect_installation", lambda **_: install)
    monkeypatch.setattr(pico_cli, "uninstall_pico", fake_uninstall)

    assert pico_cli.main(["uninstall"]) == 0
    output = capsys.readouterr().out
    assert "Removed Pico." in output and "Preserved:" in output
    assert uninstall_calls[-1]["purge"] is False

    monkeypatch.setattr(sys, "stdin", io.StringIO("no\n"))
    assert pico_cli.main(["uninstall", "--purge"]) == 1
    output = capsys.readouterr().out
    assert "Type 'yes' to continue" in output
    assert "Purge needs confirmation." in output
    assert uninstall_calls[-1]["purge"] is True

    monkeypatch.setattr(sys, "stdin", io.StringIO("yes\n"))
    assert pico_cli.main(["uninstall", "--purge"]) == 0
    output = capsys.readouterr().out
    assert "Purged Pico." in output and "Removed:" in output

    assert pico_cli.main(["uninstall", "--purge", "--yes"]) == 0
    assert "Purged Pico." in capsys.readouterr().out
    assert uninstall_calls[-1]["purge"] is True

    assert pico_cli.main(["uninstall", "extra"]) == 2
    output = capsys.readouterr().out
    assert "Usage: pico update [check]" in output and "pico uninstall [--purge]" in output
