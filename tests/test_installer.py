"""End-to-end tests for install.sh using a local mock release server."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest

from pico_core.updates import (
    CHECKSUMS_ASSET,
    LAUNCHER_MARKER,
    PICO_REPOSITORY,
    SHELL_BLOCK_END,
    SHELL_BLOCK_START,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
INSTALLER = REPO_ROOT / "install.sh"
PLATFORM = "linux-x86_64"


def _usable_bash() -> str | None:
    candidates: list[str] = []
    if os.name == "nt":
        candidates += [
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
            r"C:\Program Files (x86)\Git\bin\bash.exe",
        ]
    found = shutil.which("bash")
    if found:
        candidates.append(found)
    for candidate in candidates:
        if not Path(candidate).is_file():
            continue
        try:
            probe = subprocess.run(
                [candidate, "-c", "uname -s"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
        except Exception:
            continue
        if probe.returncode == 0 and probe.stdout.strip():
            return candidate
    return None


BASH = _usable_bash()
pytestmark = pytest.mark.skipif(BASH is None, reason="a working bash is required for installer tests")


class _ReleaseHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        pass

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == f"/repos/{PICO_REPOSITORY}/releases/latest":
            latest = getattr(self.server, "latest_release", None)
            if latest is None:
                self._send_json({"message": "Not Found"}, status=404)
            else:
                self._send_json(latest)
            return
        if path == f"/repos/{PICO_REPOSITORY}/releases":
            self._send_json(getattr(self.server, "release_list", []))
            return
        super().do_GET()


@contextmanager
def release_server(serve_root: Path) -> Iterator[tuple[str, ThreadingHTTPServer]]:
    serve_root.mkdir(parents=True, exist_ok=True)
    handler = partial(_ReleaseHandler, directory=str(serve_root))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    httpd.latest_release = None  # type: ignore[attr-defined]
    httpd.release_list = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = httpd.server_address[:2]
        yield f"http://{host}:{port}", httpd
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def publish_release(
    serve_root: Path,
    version: str,
    marker: str = "v1",
    *,
    checksum: str = "valid",
    report_version: str | None = None,
    platform_name: str = PLATFORM,
) -> dict[str, Any]:
    bundle_name = f"pico-{version}-{platform_name}"
    release_dir = serve_root / "releases" / "download" / f"v{version}"
    release_dir.mkdir(parents=True, exist_ok=True)
    build_root = Path(tempfile.mkdtemp(prefix="pico-installer-build-"))
    try:
        bundle = build_root / bundle_name
        (bundle / "pico_core").mkdir(parents=True)
        (bundle / "vendor").mkdir()
        (bundle / "pico_core" / "__init__.py").write_text(
            f'__version__ = "{version}"\n', encoding="utf-8"
        )
        (bundle / "pico_core" / "marker.txt").write_text(marker, encoding="utf-8")
        reported = report_version or version
        (bundle / "pico.py").write_text(
            "import os, sys\n"
            'if "--version" in sys.argv:\n'
            f'    print("pico {reported}")\n'
            "else:\n"
            "    print(os.getcwd())\n",
            encoding="utf-8",
        )
        archive_path = release_dir / f"{bundle_name}.tar.gz"
        with tarfile.open(archive_path, "w:gz") as tar:
            tar.add(bundle, arcname=bundle_name)
            hardlink = tarfile.TarInfo(f"{bundle_name}/hardlink.txt")
            hardlink.type = tarfile.LNKTYPE
            hardlink.linkname = f"{bundle_name}/pico.py"
            tar.addfile(hardlink)
    finally:
        shutil.rmtree(build_root, ignore_errors=True)

    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    if checksum == "bad":
        digest = "0" * 64
    (release_dir / CHECKSUMS_ASSET).write_text(
        f"{digest}  {archive_path.name}\n", encoding="utf-8"
    )
    return {
        "tag_name": f"v{version}",
        "name": f"Pico {version}",
        "body": f"Release {version}",
        "draft": False,
        "prerelease": False,
        "published_at": "2026-01-02T00:00:00Z",
        "assets": [
            {
                "name": name,
                "browser_download_url": (
                    f"https://github.com/{PICO_REPOSITORY}/releases/download/"
                    f"v{version}/{name}"
                ),
            }
            for name in (archive_path.name, CHECKSUMS_ASSET)
        ],
    }


class InstallerHarness:
    def __init__(self, base: Path, server_url: str) -> None:
        self.base = base
        self.home = (base / "home").resolve()
        self.home.mkdir(parents=True, exist_ok=True)
        self.root = self.home / ".local" / "share" / "pico"
        self.app_dir = self.root / "application"
        self.bin_dir = self.home / ".local" / "bin"
        self.launcher = self.bin_dir / "pico"
        self.rc = self.home / ".bashrc"
        self.server_url = server_url
        self.env = os.environ.copy()
        self.env.update(
            {
                "HOME": self.home.as_posix(),
                "PICO_INSTALL_ROOT": self.root.as_posix(),
                "PICO_BIN_DIR": self.bin_dir.as_posix(),
                "PICO_SHELL_RC": self.rc.as_posix(),
                "PICO_PYTHON": Path(sys.executable).as_posix(),
                "PICO_PLATFORM_OVERRIDE": PLATFORM,
                "PICO_RELEASE_BASE_URL": f"{server_url}/releases/download",
                "PICO_API_BASE": server_url,
                "SHELL": "/bin/bash",
            }
        )

    def run(
        self,
        *,
        version: str | None = None,
        channel: str = "stable",
        use_api: bool = False,
        via_stdin: bool = False,
        extra_env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = self.env.copy()
        if use_api:
            env.pop("PICO_VERSION", None)
        elif version is not None:
            env["PICO_VERSION"] = version
        env["PICO_CHANNEL"] = channel
        env.update(extra_env or {})
        if via_stdin:
            # Mirrors `curl -fsSL .../install.sh | bash`: the script is stdin.
            return subprocess.run(
                [BASH, "-s"],
                cwd=str(self.base),
                env=env,
                input=INSTALLER.read_text(encoding="utf-8"),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
        return subprocess.run(
            [BASH, INSTALLER.as_posix()],
            cwd=str(self.base),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )

    def launcher_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["PICO_PYTHON"] = Path(sys.executable).as_posix()
        return env

    def run_launcher(
        self, *args: str, cwd: Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [BASH, self.launcher.as_posix(), *args],
            cwd=str(cwd or self.base),
            env=self.launcher_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )


def _combined(result: subprocess.CompletedProcess[str]) -> str:
    return f"{result.stdout}\n{result.stderr}"


def test_installer_fresh_install_from_release_api_sets_path_and_preserves_cwd(
    tmp_path: Path,
) -> None:
    serve_root = tmp_path / "serve"
    with release_server(serve_root) as (url, httpd):
        payload = publish_release(serve_root, "9.9.9", "fresh")
        httpd.latest_release = payload  # type: ignore[attr-defined]
        httpd.release_list = [payload]  # type: ignore[attr-defined]
        harness = InstallerHarness(tmp_path, url)
        harness.rc.write_text("# user shell config\nexport KEEP_ME=1\n", encoding="utf-8")

        result = harness.run(use_api=True)

        assert result.returncode == 0, _combined(result)
        assert "Detected platform: linux-x86_64" in result.stdout
        assert "Success: Pico 9.9.9 installed." in result.stdout
        assert "Verified:    pico 9.9.9" in result.stdout
        assert (harness.app_dir / "pico.py").is_file()
        assert (
            harness.app_dir / "pico_core" / "marker.txt"
        ).read_text(encoding="utf-8") == "fresh"
        assert (harness.app_dir / "vendor").is_dir()
        assert (harness.app_dir / "hardlink.txt").read_text(encoding="utf-8") == (
            harness.app_dir / "pico.py"
        ).read_text(encoding="utf-8")
        assert harness.launcher.is_file()
        assert LAUNCHER_MARKER in harness.launcher.read_text(encoding="utf-8")

        info = json.loads((harness.root / "install.json").read_text(encoding="utf-8"))
        assert info["method"] == "standalone"
        assert info["version"] == "9.9.9"
        assert info["platform"] == "linux-x86_64"
        assert info["channel"] == "stable"
        assert len(info["shell_rc_files"]) == 1
        assert str(info["shell_rc_files"][0]).endswith(".bashrc")
        assert str(info["launcher"]).endswith("pico")

        rc_text = harness.rc.read_text(encoding="utf-8")
        assert "export KEEP_ME=1" in rc_text
        assert rc_text.count(SHELL_BLOCK_START) == 1
        assert rc_text.count(SHELL_BLOCK_END) == 1
        assert "PICO_BIN_DIR=" in rc_text

        # The global launcher reports its version from any directory and keeps
        # the caller's current working directory as the project context.
        version_run = harness.run_launcher("--version")
        assert version_run.returncode == 0, _combined(version_run)
        assert version_run.stdout.strip() == "pico 9.9.9"
        other_dir = tmp_path / "some-other-project"
        other_dir.mkdir()
        cwd_run = harness.run_launcher("--where-am-i", cwd=other_dir)
        assert cwd_run.returncode == 0, _combined(cwd_run)
        assert Path(cwd_run.stdout.strip()).resolve() == other_dir.resolve()


def test_installer_works_when_piped_to_bash(tmp_path: Path) -> None:
    serve_root = tmp_path / "serve"
    with release_server(serve_root) as (url, _httpd):
        publish_release(serve_root, "9.9.9", "piped")
        harness = InstallerHarness(tmp_path, url)
        harness.rc.write_text("# keep\nexport PIPED=1\n", encoding="utf-8")

        result = harness.run(version="9.9.9", via_stdin=True)

        assert result.returncode == 0, _combined(result)
        assert "Success: Pico 9.9.9 installed." in result.stdout
        assert (
            harness.app_dir / "pico_core" / "marker.txt"
        ).read_text(encoding="utf-8") == "piped"
        assert harness.launcher.is_file()
        rc_text = harness.rc.read_text(encoding="utf-8")
        assert "export PIPED=1" in rc_text
        assert rc_text.count(SHELL_BLOCK_START) == 1
        assert harness.run_launcher("--version").stdout.strip() == "pico 9.9.9"


def test_installer_resolves_beta_release_list_and_skips_prerelease_mismatch(
    tmp_path: Path,
) -> None:
    serve_root = tmp_path / "serve"
    with release_server(serve_root) as (url, httpd):
        stable = publish_release(serve_root, "9.9.9", "stable-list")
        beta = publish_release(serve_root, "10.0.0-beta.1", "beta-list")
        beta["prerelease"] = True
        httpd.latest_release = stable  # type: ignore[attr-defined]
        # GitHub lists releases newest first; the beta channel takes the first entry.
        httpd.release_list = [beta, stable]  # type: ignore[attr-defined]
        harness = InstallerHarness(tmp_path / "beta", url)

        result = harness.run(channel="beta")

        assert result.returncode == 0, _combined(result)
        info = json.loads((harness.root / "install.json").read_text(encoding="utf-8"))
        assert info["version"] == "10.0.0-beta.1"
        assert info["channel"] == "beta"
        assert (
            harness.app_dir / "pico_core" / "marker.txt"
        ).read_text(encoding="utf-8") == "beta-list"
        version_run = harness.run_launcher("--version")
        assert version_run.stdout.strip() == "pico 10.0.0-beta.1"


def test_installer_is_idempotent_and_upgrades_in_place(tmp_path: Path) -> None:
    serve_root = tmp_path / "serve"
    with release_server(serve_root) as (url, httpd):
        publish_release(serve_root, "9.9.9", "first")
        publish_release(serve_root, "9.9.10", "second")
        harness = InstallerHarness(tmp_path, url)
        harness.rc.write_text(
            "# existing config\nexport PATH=/custom/bin:$PATH\nalias ll='ls -l'\n",
            encoding="utf-8",
        )

        first = harness.run(version="9.9.9")
        assert first.returncode == 0, _combined(first)
        rc_after_first = harness.rc.read_text(encoding="utf-8")

        second = harness.run(version="9.9.9")
        assert second.returncode == 0, _combined(second)
        assert "already present" in second.stdout
        assert harness.rc.read_text(encoding="utf-8") == rc_after_first
        assert rc_after_first.count(SHELL_BLOCK_START) == 1
        assert "export PATH=/custom/bin:$PATH" in rc_after_first
        assert "alias ll='ls -l'" in rc_after_first

        upgrade = harness.run(version="9.9.10")
        assert upgrade.returncode == 0, _combined(upgrade)
        assert "Success: Pico 9.9.10 installed." in upgrade.stdout
        assert (
            harness.app_dir / "pico_core" / "marker.txt"
        ).read_text(encoding="utf-8") == "second"
        info = json.loads((harness.root / "install.json").read_text(encoding="utf-8"))
        assert info["version"] == "9.9.10"
        rc_after_upgrade = harness.rc.read_text(encoding="utf-8")
        assert rc_after_upgrade == rc_after_first
        assert rc_after_upgrade.count(SHELL_BLOCK_START) == 1
        assert not list(harness.root.glob(".install-staging-*"))
        assert not list(harness.root.glob(".application.backup-*"))
        assert harness.run_launcher("--version").stdout.strip() == "pico 9.9.10"


def test_installer_skips_rc_edit_when_bin_dir_is_already_on_path(tmp_path: Path) -> None:
    serve_root = tmp_path / "serve"
    with release_server(serve_root) as (url, _httpd):
        publish_release(serve_root, "9.9.9", "on-path")
        harness = InstallerHarness(tmp_path, url)
        existing_path = harness.env.get("PATH", "")
        harness.env["PATH"] = str(harness.bin_dir) + os.pathsep + existing_path

        result = harness.run(version="9.9.9")

        assert result.returncode == 0, _combined(result)
        assert "PATH already includes" in result.stdout
        assert not harness.rc.exists()
        assert harness.launcher.is_file()
        assert harness.run_launcher("--version").stdout.strip() == "pico 9.9.9"


def test_installer_checksum_failure_preserves_existing_install_and_rc(tmp_path: Path) -> None:
    serve_root = tmp_path / "serve"
    with release_server(serve_root) as (url, _httpd):
        publish_release(serve_root, "9.9.9", "good")
        publish_release(serve_root, "10.0.0", "tampered", checksum="bad")
        harness = InstallerHarness(tmp_path / "existing", url)
        harness.rc.write_text("# keep this\nexport SAFE=1\n", encoding="utf-8")
        installed = harness.run(version="9.9.9")
        assert installed.returncode == 0, _combined(installed)
        rc_before = harness.rc.read_text(encoding="utf-8")
        launcher_before = harness.launcher.read_text(encoding="utf-8")

        failed = harness.run(version="10.0.0")

        assert failed.returncode != 0
        assert "Checksum verification failed" in _combined(failed)
        assert (
            harness.app_dir / "pico_core" / "marker.txt"
        ).read_text(encoding="utf-8") == "good"
        info = json.loads((harness.root / "install.json").read_text(encoding="utf-8"))
        assert info["version"] == "9.9.9"
        assert harness.rc.read_text(encoding="utf-8") == rc_before
        assert harness.launcher.read_text(encoding="utf-8") == launcher_before
        assert harness.run_launcher("--version").stdout.strip() == "pico 9.9.9"
        assert not list(harness.root.glob(".install-staging-*"))
        assert not list(harness.root.glob(".application.backup-*"))

        # A fresh target does not get a partial installation or shell edit.
        fresh = InstallerHarness(tmp_path / "fresh", url)
        fresh_result = fresh.run(version="10.0.0")
        assert fresh_result.returncode != 0
        assert "Checksum verification failed" in _combined(fresh_result)
        assert not fresh.launcher.exists()
        assert not fresh.app_dir.exists()
        assert not fresh.rc.exists()


def test_installer_rejects_bad_bundle_version_and_leaves_old_install_intact(
    tmp_path: Path,
) -> None:
    serve_root = tmp_path / "serve"
    with release_server(serve_root) as (url, _httpd):
        publish_release(serve_root, "9.9.9", "good")
        publish_release(serve_root, "10.0.0", "mislabelled", report_version="0.0.1")
        harness = InstallerHarness(tmp_path, url)
        harness.rc.write_text("# rc\nexport A=1\n", encoding="utf-8")
        installed = harness.run(version="9.9.9")
        assert installed.returncode == 0, _combined(installed)
        rc_before = harness.rc.read_text(encoding="utf-8")

        failed = harness.run(version="10.0.0")

        assert failed.returncode != 0
        assert "instead of Pico 10.0.0" in _combined(failed)
        assert (
            harness.app_dir / "pico_core" / "marker.txt"
        ).read_text(encoding="utf-8") == "good"
        info = json.loads((harness.root / "install.json").read_text(encoding="utf-8"))
        assert info["version"] == "9.9.9"
        assert harness.rc.read_text(encoding="utf-8") == rc_before
        assert harness.run_launcher("--version").stdout.strip() == "pico 9.9.9"
        assert not list(harness.root.glob(".install-staging-*"))
        assert not list(harness.root.glob(".application.backup-*"))


def test_installer_refuses_to_overwrite_foreign_launcher(tmp_path: Path) -> None:
    serve_root = tmp_path / "serve"
    with release_server(serve_root) as (url, _httpd):
        publish_release(serve_root, "9.9.9", "fresh")
        harness = InstallerHarness(tmp_path, url)
        harness.bin_dir.mkdir(parents=True)
        foreign = "#!/bin/sh\necho my own tool\n"
        harness.launcher.write_text(foreign, encoding="utf-8")
        harness.rc.write_text("# untouched rc\nexport Z=1\n", encoding="utf-8")

        result = harness.run(version="9.9.9")

        assert result.returncode != 0
        assert "existing non-PICO executable" in _combined(result)
        assert harness.launcher.read_text(encoding="utf-8") == foreign
        assert not harness.app_dir.exists()
        assert harness.rc.read_text(encoding="utf-8") == "# untouched rc\nexport Z=1\n"
