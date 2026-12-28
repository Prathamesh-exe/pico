"""Static reference extraction and normalization for progressive navigation."""

from __future__ import annotations

import posixpath
import re
from pathlib import PurePosixPath
from typing import Iterable, Mapping, Sequence

MAX_MODULE_REFERENCES = 24
MAX_REFERENCE_CHARS = 200

_PY_RELATIVE_IMPORT_RE = re.compile(
    r"^\s*from\s+(\.+)([A-Za-z_][\w.]*)?\s+import\b", re.MULTILINE
)
_QUOTED_PATH_RE = re.compile(r"""(['"])([^'"\n\r]{1,200})\1""")
_PLACEHOLDER_CHARS = frozenset("{}<>$*?|")


def build_known_dirs(files: Iterable[str]) -> set[str]:
    dirs: set[str] = set()
    for rel in files:
        parts = str(rel).split("/")
        for index in range(1, len(parts)):
            dirs.add("/".join(parts[:index]))
    return dirs


def _valid_relative(candidate: str) -> bool:
    if not candidate or candidate in {".", ".."}:
        return False
    if candidate.startswith("../") or candidate.startswith("/"):
        return False
    if len(candidate) > 1 and candidate[1] == ":":
        return False
    parts = PurePosixPath(candidate).parts
    if any(part in {"", ".", ".."} for part in parts):
        return False
    if parts[0] in {".pico", ".git"}:
        return False
    return True


def _clean_literal(raw: str) -> str | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or len(text) > MAX_REFERENCE_CHARS:
        return None
    if any(ch in text for ch in "\n\r\t"):
        return None
    if "://" in text or text.startswith(("mailto:", "data:")):
        return None
    if any(ch in text for ch in _PLACEHOLDER_CHARS):
        return None
    text = text.replace("\\", "/")
    if "#" in text:
        text = text.split("#", 1)[0]
    if text.startswith(("/", "~")) or (len(text) > 1 and text[1] == ":"):
        return None
    if not text.strip():
        return None
    return text.strip()


def resolve_local_target(
    rel_file: str,
    raw: str,
    known_files: set[str],
    known_dirs: set[str],
) -> str | None:
    """Resolve a literal/import path to an indexed file or directory outside `.pico`."""
    text = _clean_literal(raw)
    if text is None:
        return None
    source_dir = posixpath.dirname(rel_file)
    candidates: list[str] = []
    if text.startswith("."):
        candidates.append(posixpath.normpath(posixpath.join(source_dir, text)))
    else:
        norm = posixpath.normpath(text)
        candidates.append(norm)
        if source_dir:
            relative = posixpath.normpath(posixpath.join(source_dir, text))
            if relative not in candidates:
                candidates.append(relative)
    for candidate in candidates:
        if not _valid_relative(candidate):
            continue
        if candidate in known_files:
            if candidate != rel_file:
                return candidate
            continue
        if candidate in known_dirs:
            return candidate
    return None


def extract_path_references(
    rel_file: str,
    text: str,
    known_files: set[str],
    known_dirs: set[str] | None = None,
) -> list[str]:
    """Extract verified relative/workspace path references from one source file."""
    if not isinstance(text, str) or not text:
        return []
    if known_dirs is None:
        known_dirs = build_known_dirs(known_files)
    refs: set[str] = set()
    source_dir = posixpath.dirname(rel_file)
    for match in _PY_RELATIVE_IMPORT_RE.finditer(text):
        dots = match.group(1)
        module = (match.group(2) or "").replace(".", "/")
        parts = [part for part in source_dir.split("/") if part]
        up = len(dots) - 1
        if up > len(parts):
            continue
        base = "/".join(parts[: len(parts) - up]) if up else source_dir
        candidate = posixpath.normpath(
            posixpath.join(base, module) if base else module
        )
        if not _valid_relative(candidate):
            continue
        probes = (candidate, candidate + ".py", candidate + "/__init__.py")
        for probe in probes:
            if probe in known_files and probe != rel_file:
                refs.add(probe)
                break
        else:
            if candidate in known_dirs:
                refs.add(candidate)
    for match in _QUOTED_PATH_RE.finditer(text):
        target = resolve_local_target(
            rel_file, match.group(2), known_files, known_dirs
        )
        if target is not None and target != rel_file:
            refs.add(target)
    return sorted(refs, key=str.lower)


def normalize_reference(
    raw: object,
    *,
    module_path: str,
    files: Sequence[str],
    known_dirs: set[str],
    module_ids: Iterable[str],
) -> str | None:
    """Normalize an exploration-agent reference to a tracked module id or path."""
    if not isinstance(raw, str):
        return None
    text = raw.strip().replace("\\", "/")
    if not text or len(text) > MAX_REFERENCE_CHARS:
        return None
    valid_modules = set(module_ids)
    if text in valid_modules:
        return text
    if text.endswith("/"):
        text = text.rstrip("/")
    known_files = set(files)
    if text in known_files or text in known_dirs:
        return text
    norm = posixpath.normpath(text)
    if _valid_relative(norm):
        if norm in known_files or norm in known_dirs:
            return norm
        if module_path not in {"", ".", "root"} and not text.startswith("."):
            joined = posixpath.normpath(posixpath.join(module_path, text))
            if _valid_relative(joined) and (
                joined in known_files or joined in known_dirs
            ):
                return joined
    return None


def resolve_target_module(
    ref: str,
    *,
    module_map: Mapping[str, object],
    files: Mapping[str, object],
    known_dirs: set[str],
) -> tuple[str | None, str]:
    """Return (owning module id, target kind) for a reference target."""
    if ref in module_map:
        return ref, "module"
    if ref in files:
        sig = files[ref]
        module_id = getattr(sig, "module_id", None)
        return (str(module_id) if isinstance(module_id, str) else None), "file"
    kind = "directory" if ref in known_dirs else "path"
    best_id: str | None = None
    best_len = -1
    for module_id, module in module_map.items():
        path = str(getattr(module, "path", "") or "")
        if path == ".":
            continue
        if ref == path or ref.startswith(path + "/"):
            if len(path) > best_len:
                best_id = str(module_id)
                best_len = len(path)
    if best_id is None and "root" in module_map:
        best_id = "root"
    return best_id, kind


__all__ = [
    "MAX_MODULE_REFERENCES",
    "build_known_dirs",
    "extract_path_references",
    "normalize_reference",
    "resolve_local_target",
    "resolve_target_module",
]
