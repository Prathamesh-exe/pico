"""Lightweight repository structure scanning with ignore-rule support."""

from __future__ import annotations

import subprocess
from pathlib import Path, PurePosixPath
from typing import Iterable, Sequence

from pathspec import PathSpec

from ..workspace.codebase import ALWAYS_SKIPPED_DIRS, iter_project_files
from .models import REPO_DIR_NAME, RepositoryScan

MAX_REPOSITORY_FILES = 5000
GIT_TIMEOUT_SECONDS = 3.0


def _normalize_rel(raw: str) -> str | None:
    if not isinstance(raw, str):
        return None
    normalized = raw.replace("\\", "/").strip()
    if not normalized or normalized.startswith("/"):
        return None
    if len(normalized) > 1 and normalized[1] == ":":
        return None
    parts = PurePosixPath(normalized).parts
    if any(part in {"", ".", ".."} for part in parts):
        return None
    return "/".join(parts)


class RepositoryScanner:
    """Discovers repository files without reading file contents."""

    def __init__(
        self,
        root: Path | str,
        *,
        ignore_dirs: Iterable[str] = (),
        ignore_patterns: Iterable[str] = (),
        max_files: int = MAX_REPOSITORY_FILES,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.ignore_dirs = frozenset(
            str(name).strip()
            for name in ignore_dirs
            if isinstance(name, str) and str(name).strip()
        ) | {REPO_DIR_NAME}
        self.ignore_patterns = tuple(
            str(pattern).strip()
            for pattern in ignore_patterns
            if isinstance(pattern, str) and str(pattern).strip()
        )
        self.max_files = max(1, int(max_files))
        try:
            self._spec = (
                PathSpec.from_lines("gitignore", self.ignore_patterns)
                if self.ignore_patterns
                else None
            )
        except Exception:
            self._spec = None

    def _skipped_path(self, rel: str) -> bool:
        parts = PurePosixPath(rel).parts
        if not parts:
            return True
        # Hidden directories such as .pico/.github add noise, but root dotfiles
        # (for example .gitignore) remain visible as root-level files.
        if any(part.startswith(".") for part in parts[:-1]):
            return True
        if parts[0] == REPO_DIR_NAME or any(part in self.ignore_dirs for part in parts[:-1]):
            return True
        if self._spec is not None:
            try:
                if self._spec.match_file(rel):
                    return True
            except Exception:
                pass
        return False

    def filter_files(self, files: Iterable[str]) -> list[str]:
        """Apply repository ignore dirs/patterns to an existing file listing."""
        cleaned: set[str] = set()
        always_dirs = ALWAYS_SKIPPED_DIRS | self.ignore_dirs
        for raw in files:
            rel = _normalize_rel(raw)
            if rel is None:
                continue
            parts = PurePosixPath(rel).parts
            if any(part in always_dirs for part in parts[:-1]):
                continue
            if self._skipped_path(rel):
                continue
            cleaned.add(rel)
        return sorted(cleaned, key=str.lower)

    def list_files(
        self,
        *,
        existing_files: Sequence[str] | None = None,
    ) -> tuple[list[str], bool, list[str]]:
        """Return (files, truncated, warnings) without reading file contents."""
        warnings: list[str] = []
        if existing_files is None:
            skip_dirs = tuple(sorted(set(ALWAYS_SKIPPED_DIRS) | set(self.ignore_dirs)))
            files: list[str] = []
            truncated = False
            for raw in iter_project_files(self.root, ignore_dirs=skip_dirs):
                rel = _normalize_rel(raw)
                if rel is None or self._skipped_path(rel):
                    continue
                if len(files) >= self.max_files:
                    truncated = True
                    break
                files.append(rel)
            files.sort(key=str.lower)
        else:
            files = self.filter_files(existing_files)
            truncated = len(files) > self.max_files
            if truncated:
                files = files[: self.max_files]
        if truncated:
            warnings.append(
                f"Repository scan stopped at {self.max_files} files; use ignored directories/patterns to narrow the scope."
            )
        return files, truncated, warnings

    @staticmethod
    def _run_git(root: Path, *args: str) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=GIT_TIMEOUT_SECONDS,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None

    def _git_snapshot(self) -> tuple[dict[str, object], list[str]]:
        warnings: list[str] = []
        root_proc = self._run_git(self.root, "rev-parse", "--show-toplevel")
        if root_proc is None or root_proc.returncode != 0 or not root_proc.stdout.strip():
            return {
                "is_git": False,
                "git_root": None,
                "git_branch": None,
                "git_head": None,
                "git_dirty": False,
                "git_changed_count": 0,
            }, warnings
        git_root = root_proc.stdout.strip()
        branch_proc = self._run_git(self.root, "rev-parse", "--abbrev-ref", "HEAD")
        head_proc = self._run_git(self.root, "rev-parse", "HEAD")
        status_proc = self._run_git(self.root, "status", "--porcelain", "--untracked-files=no")
        branch = None
        if branch_proc is not None and branch_proc.returncode == 0:
            branch = branch_proc.stdout.strip() or None
        head = None
        if head_proc is not None and head_proc.returncode == 0:
            head = head_proc.stdout.strip() or None
        changed_count = 0
        if status_proc is not None and status_proc.returncode == 0:
            changed_count = len([line for line in status_proc.stdout.splitlines() if line.strip()])
        elif status_proc is not None:
            warnings.append("Could not read git status; continuing without it.")
        return {
            "is_git": True,
            "git_root": git_root,
            "git_branch": branch,
            "git_head": head,
            "git_dirty": changed_count > 0,
            "git_changed_count": changed_count,
        }, warnings

    def scan(
        self,
        *,
        existing_files: Sequence[str] | None = None,
        include_git: bool = True,
    ) -> RepositoryScan:
        """Scan repository files and optionally Git status."""
        files, truncated, warnings = self.list_files(existing_files=existing_files)
        directories: set[str] = set()
        for rel in files:
            parts = PurePosixPath(rel).parts
            for index in range(1, len(parts)):
                directories.add("/".join(parts[:index]))
        git_info: dict[str, object] = {
            "is_git": False,
            "git_root": None,
            "git_branch": None,
            "git_head": None,
            "git_dirty": False,
            "git_changed_count": 0,
        }
        if include_git:
            git_info, git_warnings = self._git_snapshot()
            warnings.extend(git_warnings)
        return RepositoryScan(
            root=self.root,
            files=files,
            directories=sorted(directories, key=str.lower),
            is_git=bool(git_info["is_git"]),
            git_root=git_info["git_root"] if isinstance(git_info["git_root"], str) else None,
            git_branch=git_info["git_branch"] if isinstance(git_info["git_branch"], str) else None,
            git_head=git_info["git_head"] if isinstance(git_info["git_head"], str) else None,
            git_dirty=bool(git_info["git_dirty"]),
            git_changed_count=int(git_info["git_changed_count"] or 0),
            warnings=warnings,
        )


__all__ = ["MAX_REPOSITORY_FILES", "RepositoryScanner"]
