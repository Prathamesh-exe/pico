"""Codebase awareness: project discovery with .gitignore support and PICO.md loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from pathspec import PathSpec

ALWAYS_SKIPPED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".next",
        ".nuxt",
        ".cache",
        "dist",
        "build",
        "target",
    }
)

PICO_MD_NAMES = ("PICO.md", "pico.md", "Pico.md")
PICO_MD_MAX_CHARS = 24_000
MAX_WALK_DEPTH = 32


@dataclass
class CodebaseInfo:
    """Snapshot of the workspace taken at startup."""

    root: Path
    files: list[str] = field(default_factory=list)
    truncated: bool = False
    pico_md: str | None = None
    pico_md_path: str | None = None


def _load_gitignore(directory: Path, rel_dir: str) -> tuple[str, PathSpec[Any]] | None:
    ignore_path = directory / ".gitignore"
    if not ignore_path.is_file():
        return None
    try:
        raw = ignore_path.read_text(encoding="utf-8", errors="replace")
        spec = PathSpec.from_lines("gitignore", raw.splitlines())
    except (OSError, ValueError):
        return None
    return rel_dir, spec


def _is_ignored(
    rel_path: str, is_dir: bool, specs: Sequence[tuple[str, PathSpec[Any]]]
) -> bool:
    for base, spec in specs:
        if base == ".":
            sub = rel_path
        elif rel_path.startswith(base + "/"):
            sub = rel_path[len(base) + 1 :]
        else:
            continue
        candidates = (sub, sub + "/") if is_dir else (sub,)
        for candidate in candidates:
            try:
                if spec.match_file(candidate):
                    return True
            except Exception:  # pathspec should not raise, but never let discovery crash
                continue
    return False


def _walk_project(
    directory: Path,
    rel_dir: str,
    specs: list[tuple[str, PathSpec[Any]]],
    skipped_dirs: frozenset[str],
    depth: int,
) -> Iterator[str]:
    if depth > MAX_WALK_DEPTH:
        return
    own = _load_gitignore(directory, rel_dir)
    active_specs = specs + ([own] if own is not None else [])

    try:
        entries = sorted(directory.iterdir(), key=lambda entry: entry.name.lower())
    except OSError:
        return

    for entry in entries:
        name = entry.name
        rel = name if rel_dir == "." else f"{rel_dir}/{name}"
        try:
            if entry.is_symlink():
                # Never follow symlinks during discovery; this avoids loops and
                # keeps file search inside the workspace.
                continue
            if entry.is_dir():
                if name in skipped_dirs:
                    continue
                if _is_ignored(rel, True, active_specs):
                    continue
                yield from _walk_project(entry, rel, active_specs, skipped_dirs, depth + 1)
            elif entry.is_file():
                if _is_ignored(rel, False, active_specs):
                    continue
                yield rel
        except OSError:
            continue


def iter_project_files(
    root: Path,
    *,
    ignore_dirs: Iterable[str] = (),
    limit: int | None = None,
) -> Iterator[str]:
    """Yield workspace-relative POSIX file paths, respecting nested .gitignore files."""
    root = Path(root)
    skipped_dirs = ALWAYS_SKIPPED_DIRS | frozenset(ignore_dirs)
    count = 0
    for rel in _walk_project(root, ".", [], skipped_dirs, 0):
        if limit is not None and count >= limit:
            return
        count += 1
        yield rel


def discover_files(
    root: Path,
    *,
    ignore_dirs: Iterable[str] = (),
    limit: int | None = None,
) -> list[str]:
    """Return a sorted list of discoverable project files."""
    files = list(iter_project_files(root, ignore_dirs=ignore_dirs, limit=limit))
    return sorted(files, key=str.lower)


def find_pico_md(root: Path) -> tuple[str | None, str | None]:
    """Return (text, relative_path) for the workspace's PICO.md, if present."""
    root = Path(root)
    for name in PICO_MD_NAMES:
        candidate = root / name
        if not candidate.is_file():
            continue
        try:
            text = candidate.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if len(text) > PICO_MD_MAX_CHARS:
            text = text[:PICO_MD_MAX_CHARS] + f"\n\n[PICO.md truncated to the first {PICO_MD_MAX_CHARS} characters]"
        return text, candidate.name
    return None, None


def scan_workspace(
    root: Path,
    *,
    ignore_dirs: Iterable[str] = (),
    limit: int = 5000,
) -> CodebaseInfo:
    """Discover project files and load PICO.md, capped to keep startup fast."""
    root = Path(root)
    discovered = discover_files(root, ignore_dirs=ignore_dirs, limit=limit + 1)
    truncated = len(discovered) > limit
    if truncated:
        discovered = discovered[:limit]
    pico_md, pico_md_path = find_pico_md(root)
    return CodebaseInfo(
        root=root,
        files=discovered,
        truncated=truncated,
        pico_md=pico_md,
        pico_md_path=pico_md_path,
    )


def is_binary_file(path: Path, *, sample_size: int = 4096) -> bool:
    """Best-effort check for binary/non-UTF-8 files."""
    try:
        with Path(path).open("rb") as handle:
            data = handle.read(sample_size + 1)
    except OSError:
        return True
    if not data:
        return False
    if b"\x00" in data:
        return True
    sample = data[:sample_size]
    try:
        sample.decode("utf-8")
    except UnicodeDecodeError as exc:
        # A multi-byte character cut off at the sample boundary is still text;
        # an incomplete sequence at real end-of-file is not.
        truncated_sample = len(data) > sample_size
        if (
            truncated_sample
            and exc.reason.startswith("unexpected end of data")
            and exc.start >= len(sample) - 3
        ):
            return False
        return True
    return False
