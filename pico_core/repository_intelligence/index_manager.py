"""Safe persistence for `.pico/index.json` and generated Markdown docs."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import (
    GENERATED_MARKER,
    INDEX_FILENAME,
    MODULES_DIRNAME,
    REPO_DIR_NAME,
    ROUTER_FILENAME,
    IndexValidationError,
    RepositoryIndex,
    RepositoryIntelligenceError,
    safe_repo_relative,
)


@dataclass(frozen=True)
class DocWriteResult:
    """Result of attempting to write one generated Markdown file."""

    path: str
    status: str  # written | unchanged | skipped-unowned
    message: str = ""


def is_generated_markdown(text: str) -> bool:
    return isinstance(text, str) and text.lstrip("\ufeff \t\r\n").startswith(GENERATED_MARKER)


def normalize_generated_markdown(content: str) -> str:
    body = content.replace("\r\n", "\n").replace("\r", "\n")
    if is_generated_markdown(body):
        return body
    return f"{GENERATED_MARKER}\n\n{body.lstrip()}"


class RepositoryIndexManager:
    """Creates, loads, validates, and atomically updates repository knowledge files."""

    def __init__(self, workspace: Path | str) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.repo_dir = self.workspace / REPO_DIR_NAME
        self.index_rel = f"{REPO_DIR_NAME}/{INDEX_FILENAME}"
        self.router_rel = f"{REPO_DIR_NAME}/{ROUTER_FILENAME}"
        self.index_path = self.workspace / self.index_rel
        self.router_path = self.workspace / self.router_rel

    # ------------------------------------------------------------------ path safety
    def _safe_target(self, rel: str) -> Path:
        normalized = safe_repo_relative(rel)
        # Reject a `.pico` directory that is itself a symlink outside the workspace.
        if self.repo_dir.is_symlink():
            raise RepositoryIntelligenceError(
                "Refusing to use `.pico` because it is a symbolic link."
            )
        repo_resolved = self.repo_dir.resolve()
        try:
            repo_resolved.relative_to(self.workspace)
        except ValueError as exc:
            raise RepositoryIntelligenceError(
                "Refusing to use `.pico` outside the workspace."
            ) from exc
        candidate = self.workspace / normalized
        # Check every existing path component below the workspace is not a symlink
        # escaping the `.pico` knowledge directory.
        parts = Path(normalized).parts
        current = self.workspace
        for part in parts:
            current = current / part
            if current.exists() and current.is_symlink():
                raise RepositoryIntelligenceError(
                    f"Refusing to follow symbolic link in repository knowledge path: {normalized}"
                )
        resolved = candidate.resolve()
        try:
            resolved.relative_to(repo_resolved)
        except ValueError as exc:
            raise RepositoryIntelligenceError(
                f"Repository knowledge path escapes `.pico`: {normalized}"
            ) from exc
        return candidate

    def ensure_repo_dir(self) -> Path:
        if self.repo_dir.exists():
            if self.repo_dir.is_symlink() or not self.repo_dir.is_dir():
                raise RepositoryIntelligenceError(
                    "`.pico` exists but is not a regular directory."
                )
        else:
            self.repo_dir.mkdir(parents=True, exist_ok=True)
        self._safe_target(f"{REPO_DIR_NAME}/{INDEX_FILENAME}")
        return self.repo_dir

    def _atomic_write(self, path: Path, text: str, *, prefix: str) -> None:
        self.ensure_repo_dir()
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f"{path.name}.{prefix}-{uuid.uuid4().hex[:8]}")
        try:
            temp_path.write_text(text, encoding="utf-8", newline="\n")
            os.replace(temp_path, path)
        finally:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

    # ------------------------------------------------------------------ index
    def load_index(self) -> RepositoryIndex:
        target = self._safe_target(self.index_rel)
        if not target.is_file():
            raise FileNotFoundError(target)
        try:
            raw = target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise IndexValidationError(f"Could not read repository index: {exc}") from exc
        try:
            data: Any = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise IndexValidationError(
                f"Invalid JSON in .pico/index.json (line {exc.lineno}, column {exc.colno}): {exc.msg}"
            ) from exc
        index = RepositoryIndex.from_dict(data)
        if index.workspace != str(self.workspace):
            raise IndexValidationError(
                "Repository index belongs to a different workspace "
                f"({index.workspace!r} != {str(self.workspace)!r})."
            )
        return index

    def save_index(self, index: RepositoryIndex) -> None:
        self._safe_target(self.index_rel)
        payload = json.dumps(index.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
        self._atomic_write(self.index_path, payload, prefix="tmp")

    # ------------------------------------------------------------------ markdown docs
    def read_text(self, rel: str) -> str | None:
        target = self._safe_target(rel)
        if not target.is_file():
            return None
        try:
            return target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return None

    def read_router(self) -> tuple[str | None, str | None]:
        """Return (generated router text, warning). Unowned files are not loaded."""
        text = self.read_text(self.router_rel)
        if text is None:
            return None, None
        if not is_generated_markdown(text):
            return None, (
                ".pico/PICO-ROUTER.md exists but was not generated by Pico; "
                "leaving it untouched and not using it as repository intelligence."
            )
        return text, None

    def read_generated_markdown(self, rel: str) -> str | None:
        text = self.read_text(rel)
        if text is None or not is_generated_markdown(text):
            return None
        return text

    def write_generated_markdown(
        self,
        rel: str,
        content: str,
        *,
        allow_overwrite_unowned: bool = False,
    ) -> DocWriteResult:
        normalized = safe_repo_relative(rel)
        if normalized == self.index_rel:
            raise RepositoryIntelligenceError("index.json is not a Markdown document.")
        target = self._safe_target(normalized)
        payload = normalize_generated_markdown(content)
        existing_text: str | None = ""
        if target.exists():
            if target.is_dir():
                raise RepositoryIntelligenceError(
                    f"Cannot write generated Markdown over a directory: {normalized}"
                )
            try:
                existing_text = target.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                existing_text = None
            owned = existing_text is not None and is_generated_markdown(existing_text)
            if not owned and not allow_overwrite_unowned:
                return DocWriteResult(
                    path=normalized,
                    status="skipped-unowned",
                    message=(
                        f"{normalized} exists and was not generated by Pico; left unchanged. "
                        "Move or remove it explicitly before regenerating."
                    ),
                )
            if owned and existing_text == payload:
                return DocWriteResult(path=normalized, status="unchanged")
        self._atomic_write(target, payload, prefix="tmp")
        return DocWriteResult(path=normalized, status="written")

    def remove_generated_markdown(self, rel: str) -> bool:
        normalized = safe_repo_relative(rel)
        modules_prefix = f"{REPO_DIR_NAME}/{MODULES_DIRNAME}/"
        if not normalized.startswith(modules_prefix):
            return False
        target = self._safe_target(normalized)
        if not target.is_file() or target.is_symlink():
            return False
        text = self.read_text(normalized)
        if text is None or not is_generated_markdown(text):
            return False
        try:
            target.unlink()
        except OSError:
            return False
        return True


__all__ = [
    "DocWriteResult",
    "RepositoryIndexManager",
    "is_generated_markdown",
    "normalize_generated_markdown",
]
