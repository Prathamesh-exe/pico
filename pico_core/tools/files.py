"""File tools: read, write, edit, list, and regex search."""

from __future__ import annotations

import difflib
import fnmatch
import re
from pathlib import Path, PurePosixPath
from typing import Any

from ..workspace.codebase import is_binary_file, iter_project_files
from ..errors import ToolError
from ..permissions import ApprovalRequest
from .base import (
    Tool,
    ToolContext,
    ToolResult,
    check_keys,
    human_size,
    optional_bool,
    optional_int,
    optional_str,
    relative_display,
    require_str,
    resolve_workspace_path,
)

READ_MAX_BYTES = 2_000_000
READ_DEFAULT_LINES = 250
READ_MAX_LINES = 500
DIFF_MAX_LINES = 120
LIST_MAX_ENTRIES = 200
SEARCH_MAX_FILE_BYTES = 2_000_000
SEARCH_MAX_LINE_CHARS = 300


def _read_text_strict(path: Path, rel: str) -> str:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            return handle.read()
    except UnicodeDecodeError as exc:
        raise ToolError(f"{rel} is not valid UTF-8 text and cannot be handled as source text.") from exc
    except OSError as exc:
        raise ToolError(f"Could not read {rel}: {exc}") from exc


def _write_text(path: Path, text: str, rel: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(text)
    except OSError as exc:
        raise ToolError(f"Could not write {rel}: {exc}") from exc


def _unified_diff(before: str, after: str, rel: str) -> tuple[str, int, int]:
    """Return (preview, added_lines, removed_lines)."""
    diff_lines = list(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile=f"a/{rel}",
            tofile=f"b/{rel}",
            lineterm="",
            n=3,
        )
    )
    added = sum(1 for line in diff_lines if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in diff_lines if line.startswith("-") and not line.startswith("---"))
    if len(diff_lines) > DIFF_MAX_LINES:
        remaining = len(diff_lines) - DIFF_MAX_LINES
        diff_lines = diff_lines[:DIFF_MAX_LINES] + [f"... ({remaining} more diff lines; the full change applies if approved)"]
    return "\n".join(diff_lines), added, removed


def read_file(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    check_keys(args, {"path", "start_line", "end_line"})
    raw_path = require_str(args, "path")
    start = optional_int(args, "start_line", 1, minimum=1) or 1
    requested_end = optional_int(args, "end_line", None, minimum=1)
    if requested_end is not None and requested_end < start:
        raise ToolError("`end_line` must be greater than or equal to `start_line`.")

    path = resolve_workspace_path(
        ctx, raw_path, must_exist=True, allow_root=False, allow_extra_roots=True
    )
    rel = relative_display(ctx, path)
    if not path.is_file():
        raise ToolError(f"Not a file: {rel}")
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ToolError(f"Could not stat {rel}: {exc}") from exc
    if size > READ_MAX_BYTES:
        raise ToolError(
            f"{rel} is too large to read safely ({human_size(size)} > {human_size(READ_MAX_BYTES)}). "
            "Use search_files to locate the relevant lines instead."
        )
    if is_binary_file(path):
        raise ToolError(f"{rel} looks like a binary or non-UTF-8 file and cannot be read as text.")

    text = _read_text_strict(path, rel)
    lines = text.splitlines()
    total = len(lines)
    if total == 0:
        return ToolResult(content=f"{rel}: (empty file)", ok=True, summary=f"{rel} · empty")

    if start > total:
        raise ToolError(f"start_line {start} is past the end of {rel} ({total} lines).")
    end = requested_end if requested_end is not None else min(total, start + READ_DEFAULT_LINES - 1)
    end = min(end, total, start + READ_MAX_LINES - 1)
    selected = lines[start - 1 : end]
    width = len(str(end))
    numbered = "\n".join(f"{number:>{width}} | {line}" for number, line in enumerate(selected, start=start))
    header = f"{rel} (lines {start}-{end} of {total}):"
    return ToolResult(content=f"{header}\n{numbered}", ok=True, summary=f"{rel} · lines {start}-{end}")


def write_file(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    check_keys(args, {"path", "content"})
    raw_path = require_str(args, "path")
    content = require_str(args, "content", allow_empty=True)

    path = resolve_workspace_path(ctx, raw_path, must_exist=False, allow_root=False)
    rel = relative_display(ctx, path)
    if path.exists() and path.is_dir():
        raise ToolError(f"{rel} is a directory; write_file needs a file path.")

    existed = path.exists()
    existing_text: str | None = ""
    if existed:
        if is_binary_file(path):
            existing_text = None  # binary/non-UTF-8 file: still allow an approved overwrite
        else:
            try:
                existing_text = _read_text_strict(path, rel)
            except ToolError:
                existing_text = None
        if existing_text == content:
            return ToolResult(content=f"No change: {rel} already has this content.", ok=True, summary=f"unchanged {rel}")

    if existed:
        if existing_text is None:
            preview = "(existing file is binary or not UTF-8; it will be replaced if approved)"
            added, removed = len(content.splitlines()), 0
        else:
            preview, added, removed = _unified_diff(existing_text, content, rel)
            if not preview:
                preview = "(no textual diff)"
        action = f"Overwrite {rel}"
    else:
        preview, added, removed = _unified_diff("", content, rel)
        if not preview:
            preview = "(create empty file)"
        action = f"Create {rel}"

    request = ApprovalRequest(tool="write_file", action=action, target=rel, preview=preview)
    if not ctx.permissions.require(request):
        return ToolResult(
            content=(
                f"Permission denied: writing {rel} was not approved. Do not retry the same write; "
                "adjust your approach or ask the user how to proceed."
            ),
            ok=False,
            summary="denied",
        )

    _write_text(path, content, rel)
    line_count = len(content.splitlines())
    byte_count = len(content.encode("utf-8"))
    return ToolResult(
        content=f"Wrote {rel} ({line_count} lines, {byte_count} bytes).",
        ok=True,
        summary=f"wrote {rel}",
    )


def edit_file(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    check_keys(args, {"path", "old_text", "new_text", "replace_all"})
    raw_path = require_str(args, "path")
    old_text = require_str(args, "old_text")
    new_text = require_str(args, "new_text", allow_empty=True)
    replace_all = optional_bool(args, "replace_all", False)

    path = resolve_workspace_path(ctx, raw_path, must_exist=True, allow_root=False)
    rel = relative_display(ctx, path)
    if not path.is_file():
        raise ToolError(f"Not a file: {rel}")

    raw = _read_text_strict(path, rel)
    eol = "\r\n" if "\r\n" in raw else "\n"
    before = raw.replace("\r\n", "\n")
    old_normalized = old_text.replace("\r\n", "\n")
    new_normalized = new_text.replace("\r\n", "\n")
    if not old_normalized.strip():
        raise ToolError("`old_text` cannot be empty or whitespace-only.")

    count = before.count(old_normalized)
    if count == 0:
        raise ToolError(
            f"old_text was not found in {rel}. Read the file again and copy the exact text, including whitespace."
        )
    if count > 1 and not replace_all:
        raise ToolError(
            f"old_text matched {count} times in {rel}. Add more surrounding context to make it unique, "
            "or set replace_all=true."
        )

    after = before.replace(old_normalized, new_normalized) if replace_all else before.replace(old_normalized, new_normalized, 1)
    if after == before:
        return ToolResult(content=f"No change: {rel} already contains the requested text.", ok=True, summary=f"unchanged {rel}")

    replaced = count if replace_all else 1
    preview, added, removed = _unified_diff(before, after, rel)
    request = ApprovalRequest(
        tool="edit_file",
        action=f"Edit {rel} ({replaced} replacement{'s' if replaced != 1 else ''})",
        target=rel,
        preview=preview or "(no textual diff)",
    )
    if not ctx.permissions.require(request):
        return ToolResult(
            content=(
                f"Permission denied: editing {rel} was not approved. Do not retry the same edit; "
                "adjust your approach or ask the user how to proceed."
            ),
            ok=False,
            summary="denied",
        )

    output = after.replace("\n", eol) if eol == "\r\n" else after
    _write_text(path, output, rel)
    return ToolResult(
        content=f"Edited {rel}: replaced {replaced} occurrence{'s' if replaced != 1 else ''} (+{added}/-{removed} lines).",
        ok=True,
        summary=f"edited {rel}",
    )


def list_dir(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    check_keys(args, {"path"})
    raw_path = optional_str(args, "path", ".", allow_empty=False) or "."
    path = resolve_workspace_path(
        ctx, raw_path, must_exist=True, allow_root=True, allow_extra_roots=True
    )
    rel = relative_display(ctx, path)
    if not path.is_dir():
        raise ToolError(f"Not a directory: {rel}")

    try:
        entries = sorted((entry for entry in path.iterdir() if entry.name != ".git"), key=lambda entry: entry.name.lower())
    except OSError as exc:
        raise ToolError(f"Could not list {rel}: {exc}") from exc
    if not entries:
        return ToolResult(content=f"{rel}: (empty directory)", ok=True, summary="empty directory")

    shown = entries[:LIST_MAX_ENTRIES]
    lines: list[str] = []
    for entry in shown:
        try:
            if entry.is_dir():
                lines.append(f"{entry.name}/")
            else:
                lines.append(f"{entry.name}  ({human_size(entry.stat().st_size)})")
        except OSError:
            lines.append(entry.name)
    if len(entries) > len(shown):
        lines.append(f"... ({len(entries) - len(shown)} more entries)")

    content = f"{rel} ({len(entries)} entries):\n" + "\n".join(lines)
    return ToolResult(content=content, ok=True, summary=f"{len(shown)} entries in {rel}")


def _matches_include(rel: str, include: str) -> bool:
    return fnmatch.fnmatch(rel, include) or fnmatch.fnmatch(PurePosixPath(rel).name, include)


def _matches_glob(rel: str, pattern: str) -> bool:
    cleaned = pattern.replace("\\", "/").strip()
    if not cleaned:
        return False
    try:
        path = PurePosixPath(rel)
        patterns = [cleaned]
        if "**/" in cleaned:
            patterns.append(cleaned.replace("**/", ""))
        if cleaned.startswith("**/"):
            patterns.append(cleaned[3:])
        for candidate in patterns:
            if candidate and path.match(candidate):
                return True
    except ValueError:
        pass
    if "/" not in cleaned and fnmatch.fnmatch(PurePosixPath(rel).name, cleaned):
        return True
    return False


def find_files(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    check_keys(args, {"pattern", "path", "max_results"})
    pattern = require_str(args, "pattern")
    raw_path = optional_str(args, "path", ".", allow_empty=False) or "."
    max_results = optional_int(args, "max_results", 100, minimum=1, maximum=500) or 100

    target = resolve_workspace_path(ctx, raw_path, must_exist=True, allow_root=True)
    target_rel = relative_display(ctx, target)
    if target.is_file():
        candidates: Any = [target_rel]
    elif target.is_dir():
        candidates = iter_project_files(ctx.workspace, ignore_dirs=ctx.config.extra_ignore_dirs)
        if target_rel != ".":
            prefix = target_rel + "/"
            candidates = (rel for rel in candidates if rel.startswith(prefix))
    else:
        raise ToolError(f"Not a file or directory: {target_rel}")

    matches: list[str] = []
    limit_reached = False
    for rel in candidates:
        if not _matches_glob(rel, pattern):
            continue
        matches.append(rel)
        if len(matches) >= max_results:
            limit_reached = True
            break
    if not matches:
        location = f" in {target_rel}" if target_rel != "." else ""
        return ToolResult(
            content=f"No files matching {pattern!r}{location}.",
            ok=True,
            summary="0 files",
        )
    qualifier = f" (limit {max_results} reached)" if limit_reached else ""
    header = f"Found {len(matches)} file{'s' if len(matches) != 1 else ''} matching {pattern!r}{qualifier}:"
    return ToolResult(
        content=header + "\n" + "\n".join(matches),
        ok=True,
        summary=f"{len(matches)} file{'s' if len(matches) != 1 else ''}",
    )


def search_files(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    check_keys(args, {"pattern", "path", "include", "max_results", "case_sensitive"})
    pattern = require_str(args, "pattern")
    raw_path = optional_str(args, "path", ".", allow_empty=False) or "."
    include = optional_str(args, "include", None, allow_empty=False)
    max_results = optional_int(args, "max_results", 50, minimum=1, maximum=200) or 50
    case_sensitive = optional_bool(args, "case_sensitive", False)

    target = resolve_workspace_path(ctx, raw_path, must_exist=True, allow_root=True)
    target_rel = relative_display(ctx, target)
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        regex = re.compile(pattern, flags)
    except re.error as exc:
        raise ToolError(f"Invalid regular expression in `pattern`: {exc}") from exc

    if target.is_file():
        candidates: Any = [target_rel]
    elif target.is_dir():
        candidates = iter_project_files(ctx.workspace, ignore_dirs=ctx.config.extra_ignore_dirs)
        if target_rel != ".":
            prefix = target_rel + "/"
            candidates = (rel for rel in candidates if rel.startswith(prefix))
    else:
        raise ToolError(f"Not a file or directory: {target_rel}")

    matches: list[str] = []
    files_scanned = 0
    limit_reached = False
    for rel in candidates:
        if include and not _matches_include(rel, include):
            continue
        path = ctx.workspace / rel
        try:
            if path.stat().st_size > SEARCH_MAX_FILE_BYTES:
                continue
        except OSError:
            continue
        if is_binary_file(path):
            continue
        try:
            with path.open("r", encoding="utf-8", errors="replace") as handle:
                files_scanned += 1
                for line_number, line in enumerate(handle, start=1):
                    if regex.search(line):
                        snippet = line.strip()
                        if len(snippet) > SEARCH_MAX_LINE_CHARS:
                            snippet = snippet[:SEARCH_MAX_LINE_CHARS] + "..."
                        matches.append(f"{rel}:{line_number}: {snippet}")
                        if len(matches) >= max_results:
                            limit_reached = True
                            break
        except OSError:
            continue
        if limit_reached:
            break

    if not matches:
        return ToolResult(
            content=f"No matches for {pattern!r}" + (f" in {target_rel}" if target_rel != "." else "") + ".",
            ok=True,
            summary="0 matches",
        )

    qualifier = f" (limit {max_results} reached)" if limit_reached else ""
    header = f"Found {len(matches)} match{'es' if len(matches) != 1 else ''} for {pattern!r}{qualifier}:"
    return ToolResult(
        content=header + "\n" + "\n".join(matches),
        ok=True,
        summary=f"{len(matches)} match{'es' if len(matches) != 1 else ''}",
    )


READ_FILE_TOOL = Tool(
    name="read_file",
    description=(
        "Read a UTF-8 text file inside the workspace or a registered read-only skill directory and return numbered lines. Use start_line and end_line "
        "to page through files (up to 500 lines per call). Read a file before editing it when unsure of its "
        "exact contents."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path relative to the workspace root."},
            "start_line": {"type": "integer", "description": "First line to return (1-based). Defaults to 1.", "minimum": 1},
            "end_line": {"type": "integer", "description": "Last line to return (inclusive).", "minimum": 1},
        },
        "required": ["path"],
        "additionalProperties": False,
    },
    handler=read_file,
    mutating=False,
    plan_allowed=True,
)

WRITE_FILE_TOOL = Tool(
    name="write_file",
    description=(
        "Create a new file or completely overwrite an existing file inside the workspace. Paths are relative "
        "to the workspace root and parent directories are created. Requires user approval. Prefer edit_file "
        "for small changes to existing files."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path relative to the workspace root."},
            "content": {"type": "string", "description": "Complete new contents of the file."},
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    },
    handler=write_file,
    mutating=True,
    plan_allowed=False,
)

EDIT_FILE_TOOL = Tool(
    name="edit_file",
    description=(
        "Replace an exact text snippet in an existing UTF-8 file. old_text must match exactly (including "
        "whitespace) and must be unique unless replace_all is true. Returns an error when old_text is missing "
        "or ambiguous. Requires user approval."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path relative to the workspace root."},
            "old_text": {"type": "string", "description": "Exact existing text to replace."},
            "new_text": {"type": "string", "description": "Replacement text (may be empty to delete)."},
            "replace_all": {"type": "boolean", "description": "Replace every occurrence instead of requiring a unique match."},
        },
        "required": ["path", "old_text", "new_text"],
        "additionalProperties": False,
    },
    handler=edit_file,
    mutating=True,
    plan_allowed=False,
)

LIST_DIR_TOOL = Tool(
    name="list_dir",
    description=(
        "List files and subdirectories of a directory inside the workspace. Names ending in / are directories. "
        "Use it to explore the project structure."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Directory relative to the workspace root. Defaults to '.'."},
        },
        "additionalProperties": False,
    },
    handler=list_dir,
    mutating=False,
    plan_allowed=True,
)

SEARCH_FILES_TOOL = Tool(
    name="search_files",
    description=(
        "Search file contents inside the workspace with a Python regular expression. Respects .gitignore, "
        "skips binary and large files, and returns matches as path:line: text. Use include (for example '*.py' "
        "or 'src/*.ts') to narrow the search. Prefer scoping path and include to referenced modules or folders "
        "instead of repeatedly searching the whole repository."
    ),
    parameters={
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Python regular expression to search for."},
            "path": {"type": "string", "description": "File or directory to search, relative to the workspace root. Defaults to '.'."},
            "include": {"type": "string", "description": "Optional shell-style glob for file names or relative paths, e.g. '*.py'."},
            "max_results": {"type": "integer", "description": "Maximum matching lines to return (1-200). Defaults to 50.", "minimum": 1, "maximum": 200},
            "case_sensitive": {"type": "boolean", "description": "Match case-sensitively. Defaults to false."},
        },
        "required": ["pattern"],
        "additionalProperties": False,
    },
    handler=search_files,
    mutating=False,
    plan_allowed=True,
)

FIND_FILES_TOOL = Tool(
    name="find_files",
    description=(
        "Find workspace files matching a shell-style glob pattern (for example '*.py', 'src/**/*.ts', "
        "'pyproject.toml'). Respects .gitignore and returns workspace-relative paths. Use it to narrow "
        "progressive exploration to a referenced folder or symbol instead of scanning unrelated directories."
    ),
    parameters={
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Shell-style glob for workspace-relative paths or file names, e.g. '*.py' or 'src/**/*.ts'."},
            "path": {"type": "string", "description": "Optional file or directory to scope the search, relative to the workspace root. Defaults to '.'."},
            "max_results": {"type": "integer", "description": "Maximum matching paths to return (1-500). Defaults to 100.", "minimum": 1, "maximum": 500},
        },
        "required": ["pattern"],
        "additionalProperties": False,
    },
    handler=find_files,
    mutating=False,
    plan_allowed=True,
)
