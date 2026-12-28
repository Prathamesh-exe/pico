"""Append-only JSONL session tree storage and branch-aware context reconstruction."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .. import __version__
from ..telemetry import get_telemetry
from .prompt_builder import (
    PromptBuilder,
    PromptSection,
    diff_system_prompt_sections,
    render_system_prompt,
)
from ..tools.base import (
    ToolDeclaration,
    ToolStateChange,
    diff_tool_declarations,
)

SESSION_ENTRY_TYPES = ("session", "message", "system", "custom", "compaction", "branch_summary")
UNSET = object()
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class SessionError(RuntimeError):
    """Base error for session storage and navigation failures."""


class SessionNotFoundError(FileNotFoundError, SessionError):
    """Raised when a requested session does not exist."""


class SessionLoadError(SessionError):
    """Raised when a session file contains no recoverable entries."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def default_sessions_dir() -> Path:
    return Path.home() / ".pico" / "sessions"


def project_hash(workspace: Path | str) -> str:
    resolved = str(Path(workspace).expanduser().resolve())
    return hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]


def validate_session_id(session_id: str) -> str:
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("Session id must be a non-empty string.")
    session_id = session_id.strip()
    if not _SESSION_ID_RE.fullmatch(session_id):
        raise ValueError(f"Invalid session id: {session_id!r}")
    return session_id


def is_leaf_marker(entry: "SessionEntry") -> bool:
    return entry.type == "custom" and entry.fields.get("customType") == "leaf"


@dataclass(frozen=True)
class SessionEntry:
    """One JSONL session-tree entry with common tree fields and type payload."""

    id: str
    parent_id: str | None
    type: str
    timestamp: str
    fields: Mapping[str, Any] = field(default_factory=dict)

    @property
    def parentId(self) -> str | None:
        return self.parent_id

    @property
    def message(self) -> dict[str, Any] | None:
        value = self.fields.get("message")
        return value if isinstance(value, dict) else None

    @property
    def sections(self) -> dict[str, Any] | None:
        value = self.fields.get("sections")
        return value if isinstance(value, dict) else None

    @property
    def summary(self) -> str | None:
        value = self.fields.get("summary")
        return value if isinstance(value, str) else None

    @property
    def custom_type(self) -> str | None:
        value = self.fields.get("customType")
        return value if isinstance(value, str) else None

    @property
    def is_leaf_marker(self) -> bool:
        return is_leaf_marker(self)

    def get(self, key: str, default: Any = None) -> Any:
        return self.fields.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "parentId": self.parent_id,
            "type": self.type,
            "timestamp": self.timestamp,
        }
        for key, value in self.fields.items():
            if key not in {"id", "parentId", "type", "timestamp"}:
                data[key] = value
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SessionEntry":
        if not isinstance(data, Mapping):
            raise ValueError("Session entry must be a JSON object.")
        entry_id = data.get("id")
        if not isinstance(entry_id, str) or not entry_id.strip():
            raise ValueError("entry id must be a non-empty string")
        if "parentId" in data:
            parent_raw = data.get("parentId")
        else:
            parent_raw = data.get("parent_id")
        if parent_raw is not None and not isinstance(parent_raw, str):
            raise ValueError("parentId must be a string or null")
        parent_id = parent_raw if isinstance(parent_raw, str) and parent_raw.strip() else None
        entry_type = data.get("type")
        if not isinstance(entry_type, str) or not entry_type.strip():
            raise ValueError("entry type must be a non-empty string")
        entry_type = entry_type.strip()
        if entry_type not in SESSION_ENTRY_TYPES:
            raise ValueError(
                f"unsupported entry type {entry_type!r}; expected one of {SESSION_ENTRY_TYPES}"
            )
        timestamp = data.get("timestamp")
        if not isinstance(timestamp, str) or not timestamp.strip():
            raise ValueError("entry timestamp must be a non-empty string")
        fields: dict[str, Any] = {
            str(key): copy.deepcopy(value)
            for key, value in data.items()
            if key not in {"id", "parentId", "parent_id", "type", "timestamp"}
        }
        if entry_type == "message":
            message = fields.get("message")
            if not isinstance(message, dict):
                raise ValueError("message entry requires a message object")
            role = message.get("role")
            if not isinstance(role, str) or role not in {"user", "assistant", "tool", "system"}:
                raise ValueError("message role must be user, assistant, tool, or system")
        elif entry_type == "system":
            if "sections" in fields and fields["sections"] is not None:
                sections = fields["sections"]
                if not isinstance(sections, dict) or any(
                    not isinstance(key, str)
                    or (value is not None and not isinstance(value, str))
                    for key, value in sections.items()
                ):
                    raise ValueError("system sections must map names to strings or null")
            for key in ("toolsAdded", "toolsRemoved"):
                if key in fields and fields[key] is not None and not isinstance(fields[key], list):
                    raise ValueError(f"system {key} must be a list")
        elif entry_type == "compaction":
            if not isinstance(fields.get("summary"), str):
                raise ValueError("compaction entry requires a summary string")
        elif entry_type == "branch_summary":
            if not isinstance(fields.get("summary"), str) or not fields["summary"].strip():
                raise ValueError("branch_summary entry requires a non-empty summary string")
            for key in ("filesRead", "filesModified"):
                value = fields.get(key)
                if value is not None and (
                    not isinstance(value, list)
                    or any(not isinstance(item, str) for item in value)
                ):
                    raise ValueError(f"branch_summary {key} must be a list of strings")
            for key in (
                "commonAncestorId",
                "abandonedLeafId",
                "destinationEntryId",
                "source",
            ):
                value = fields.get(key)
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"branch_summary {key} must be a string")
            abandoned_ids = fields.get("abandonedEntryIds")
            if abandoned_ids is not None and (
                not isinstance(abandoned_ids, list)
                or any(not isinstance(item, str) for item in abandoned_ids)
            ):
                raise ValueError("branch_summary abandonedEntryIds must be a list of strings")
        return cls(
            id=entry_id.strip(),
            parent_id=parent_id,
            type=entry_type,
            timestamp=timestamp,
            fields=fields,
        )


@dataclass
class SessionIndex:
    """In-memory index rebuilt by replaying the JSONL file."""

    entries: dict[str, SessionEntry] = field(default_factory=dict)
    leaf_id: str | None = None
    order: list[str] = field(default_factory=list)
    children: dict[str, list[str]] = field(default_factory=dict)

    @property
    def leafId(self) -> str | None:
        return self.leaf_id

    def order_entries(self) -> list[SessionEntry]:
        return [self.entries[entry_id] for entry_id in self.order if entry_id in self.entries]


@dataclass(frozen=True)
class SessionSummary:
    session_id: str
    path: Path
    created_at: str
    updated_at: str
    entry_count: int
    leaf_id: str | None
    cwd: str | None
    title: str | None
    model: str | None
    provider: str | None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "sessionId": self.session_id,
            "path": str(self.path),
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
            "entryCount": self.entry_count,
            "leafId": self.leaf_id,
            "cwd": self.cwd,
            "title": self.title,
            "model": self.model,
            "provider": self.provider,
            "warnings": list(self.warnings),
        }


def _read_jsonl_entries(path: Path) -> tuple[list[SessionEntry], list[str]]:
    warnings: list[str] = []
    if not path.is_file():
        return [], warnings
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [], [f"Could not read session file {path}: {exc}"]
    entries: list[SessionEntry] = []
    seen: set[str] = set()
    lines = raw.splitlines()
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            warnings.append(
                f"Line {line_number}: ignored incomplete/corrupted JSON entry ({exc.msg})."
            )
            continue
        if not isinstance(data, dict):
            warnings.append(f"Line {line_number}: ignored non-object JSON entry.")
            continue
        try:
            entry = SessionEntry.from_dict(data)
        except (ValueError, TypeError) as exc:
            warnings.append(f"Line {line_number}: ignored invalid session entry ({exc}).")
            continue
        if entry.id in seen:
            warnings.append(
                f"Line {line_number}: duplicate entry id {entry.id!r}; keeping the first occurrence."
            )
            continue
        entries.append(entry)
        seen.add(entry.id)
    return entries, warnings


def _leaf_marker_target(entry: SessionEntry) -> str | None:
    if not is_leaf_marker(entry):
        return None
    target = entry.fields.get("leafId")
    return target if isinstance(target, str) and target else None


def _rebuild_index(
    entries: list[SessionEntry], warnings: list[str]
) -> SessionIndex:
    index = SessionIndex()
    for entry in entries:
        index.entries[entry.id] = entry
        index.order.append(entry.id)
    for entry in entries:
        if entry.parent_id is not None and entry.parent_id not in index.entries:
            warnings.append(
                f"Entry {entry.id} references missing parent {entry.parent_id!r}; "
                "keeping the entry and stopping its branch at the gap."
            )
        if not is_leaf_marker(entry) and entry.parent_id is not None and entry.parent_id in index.entries:
            index.children.setdefault(entry.parent_id, []).append(entry.id)
        index.children.setdefault(entry.id, [])

    active: str | None = None
    last_non_marker: str | None = None
    for entry in entries:
        if is_leaf_marker(entry):
            target = _leaf_marker_target(entry)
            if target is None:
                warnings.append(f"Leaf marker {entry.id} has an invalid leafId; ignoring it.")
                continue
            active = target
        else:
            last_non_marker = entry.id
            active = entry.id

    if active is not None and active not in index.entries:
        warnings.append(
            f"Invalid active leaf reference {active!r}; falling back to the last valid entry."
        )
        active = last_non_marker
    if active is not None and index.entries[active].is_leaf_marker:
        warnings.append(
            f"Active leaf reference {active!r} points to an internal marker; "
            "falling back to the last valid entry."
        )
        active = last_non_marker if last_non_marker != active else None
    if active is not None and active not in index.entries:
        active = None
    index.leaf_id = active
    return index


def estimate_message_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    total = 0
    for message in messages:
        total += 4
        for key in ("content", "reasoning_content"):
            value = message.get(key)
            if isinstance(value, str) and value:
                total += max(1, (len(value) + 3) // 4)
        tool_calls = message.get("tool_calls")
        if tool_calls:
            total += max(1, (len(json.dumps(tool_calls, ensure_ascii=False)) + 3) // 4)
    return total


def summarize_messages(messages: Sequence[Mapping[str, Any]], *, limit: int = 1600) -> str:
    """Deterministic local summary used by the basic compaction mechanism."""
    if not messages:
        return "No earlier messages."
    roles = Counter(str(message.get("role") or "unknown") for message in messages)
    lines = [
        "Conversation summary (local deterministic compaction):",
        (
            f"- Covered {len(messages)} earlier message(s): "
            + ", ".join(f"{role}={count}" for role, count in sorted(roles.items()))
        ),
    ]
    for message in messages:
        role = str(message.get("role") or "unknown")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                names = []
                for call in tool_calls:
                    if isinstance(call, dict):
                        function = call.get("function")
                        if isinstance(function, dict) and isinstance(function.get("name"), str):
                            names.append(function["name"])
                content = "tool calls: " + ", ".join(names)
            elif message.get("tool_call_id"):
                content = f"tool result for {message.get('tool_call_id')}"
            else:
                continue
        snippet = " ".join(str(content).split())
        if len(snippet) > 220:
            snippet = snippet[:217] + "..."
        lines.append(f"- {role}: {snippet}")
    text = "\n".join(lines)
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def retained_message_entries(
    branch_entries: Sequence[SessionEntry],
) -> tuple[list[SessionEntry], str | None]:
    """Return retained message entries and the latest summary for a branch.

    Compaction entries are branch markers, not messages: the messages they
    cover remain in the JSONL history but are excluded from the reconstructed
    context.
    """
    branch_ids = {entry.id: idx for idx, entry in enumerate(branch_entries)}
    kept: list[SessionEntry] = []
    summary: str | None = None
    for entry in branch_entries:
        if entry.type == "message" and entry.message is not None:
            kept.append(entry)
        elif entry.type == "compaction":
            first_kept = entry.get("firstKeptEntryId")
            if isinstance(first_kept, str) and first_kept in branch_ids:
                cutoff = branch_ids[first_kept]
                kept = [item for item in kept if branch_ids.get(item.id, -1) >= cutoff]
            else:
                kept = []
            summary = entry.summary or ""
    return kept, summary


def summary_message(summary: str) -> dict[str, Any]:
    return {
        "role": "user",
        "content": f"<conversation_summary>\n{summary}\n</conversation_summary>",
    }


_BRANCH_SUMMARY_BOUNDARY_RE = re.compile(
    r"<\s*(/?)\s*branch_summary\b([^>]*)>", re.IGNORECASE
)


def _neutralize_branch_summary_boundaries(text: str) -> str:
    return _BRANCH_SUMMARY_BOUNDARY_RE.sub(
        lambda match: f"&lt;{match.group(1)}branch_summary&gt;", text
    )


def branch_summary_message(
    summary: str,
    *,
    files_read: Sequence[str] = (),
    files_modified: Sequence[str] = (),
) -> dict[str, Any]:
    """Build the synthetic context message for an attached branch summary."""
    lines = ["<branch_summary>", _neutralize_branch_summary_boundaries(summary.strip())]
    if files_read:
        lines.extend(["", "Files read during abandoned branch:"])
        lines.extend(f"- {_neutralize_branch_summary_boundaries(str(path))}" for path in files_read)
    if files_modified:
        lines.extend(["", "Files modified during abandoned branch:"])
        lines.extend(f"- {_neutralize_branch_summary_boundaries(str(path))}" for path in files_modified)
    lines.append("</branch_summary>")
    return {"role": "user", "content": "\n".join(lines)}


def canonical_messages_from_entries(
    branch_entries: Sequence[SessionEntry],
) -> list[dict[str, Any]]:
    """Reconstruct canonical messages for a branch, including attached summaries.

    Compaction summaries are prepended as before. Branch summaries are included
    in branch order alongside retained messages and never replace history.
    Tool calls and results are defensively paired before returning.
    """
    message_entries, summary = retained_message_entries(branch_entries)
    messages: list[dict[str, Any]] = []
    if summary:
        messages.append(summary_message(summary))
    kept_by_id = {entry.id: entry for entry in message_entries}
    ordered: list[tuple[int, dict[str, Any]]] = []
    for index, entry in enumerate(branch_entries):
        if entry.id in kept_by_id and entry.message is not None:
            ordered.append((index, copy.deepcopy(entry.message)))
        elif entry.type == "branch_summary" and isinstance(entry.summary, str) and entry.summary.strip():
            raw_read = entry.get("filesRead")
            raw_modified = entry.get("filesModified")
            files_read = [item for item in raw_read if isinstance(item, str)] if isinstance(raw_read, list) else []
            files_modified = (
                [item for item in raw_modified if isinstance(item, str)]
                if isinstance(raw_modified, list)
                else []
            )
            ordered.append(
                (
                    index,
                    branch_summary_message(
                        entry.summary,
                        files_read=files_read,
                        files_modified=files_modified,
                    ),
                )
            )
    ordered.sort(key=lambda pair: pair[0])
    messages.extend(message for _, message in ordered)
    return ensure_tool_pairing(messages)


def ensure_tool_pairing(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return canonical messages with every assistant tool call paired to a result."""
    result: list[dict[str, Any]] = []
    i = 0
    n = len(messages)
    while i < n:
        message = copy.deepcopy(dict(messages[i]))
        if message.get("role") != "assistant":
            result.append(message)
            i += 1
            continue
        raw_calls = message.get("tool_calls")
        expected_ids: list[str] = []
        if isinstance(raw_calls, list):
            for call in raw_calls:
                if isinstance(call, dict):
                    call_id = call.get("id")
                    if isinstance(call_id, str) and call_id:
                        expected_ids.append(call_id)
        result.append(message)
        i += 1
        if not expected_ids:
            continue
        answered: set[str] = set()
        while i < n and isinstance(messages[i], Mapping) and messages[i].get("role") == "tool":
            tool_message = copy.deepcopy(dict(messages[i]))
            tool_result_id = tool_message.get("tool_call_id")
            if isinstance(tool_result_id, str) and tool_result_id:
                answered.add(tool_result_id)
            result.append(tool_message)
            i += 1
        for call_id in expected_ids:
            if call_id not in answered:
                result.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": "Error: tool execution was interrupted before a result was recorded.",
                    }
                )
    return result


@dataclass(frozen=True)
class TreeNavigationPlan:
    """Read-only description of a tree navigation request."""

    selected_entry_id: str
    destination_entry_id: str
    selected_type: str
    selected_role: str | None
    is_user_message: bool
    editor_text: str | None
    current_leaf_id: str | None
    common_ancestor_id: str | None
    abandoned_entry_ids: tuple[str, ...]
    abandoned_entries: tuple[SessionEntry, ...] = ()


class SessionManager:
    """Centralized manager for one append-only JSONL session tree.

    The JSONL file is the source of truth. Normal updates append one line;
    the in-memory :class:`SessionIndex` is rebuilt from the file on load.
    """

    def __init__(
        self,
        workspace: Path | str | None = None,
        *,
        base_dir: Path | str | None = None,
        session_id: str | None = None,
        create: bool = False,
        metadata: Mapping[str, Any] | None = None,
        session_file: Path | str | None = None,
        auto_repair: bool = True,
    ) -> None:
        self.warnings: list[str] = []
        self.base_dir = Path(base_dir).expanduser() if base_dir else default_sessions_dir()
        self._workspace: Path | None = (
            Path(workspace).expanduser().resolve() if workspace is not None else None
        )
        self._metadata_input: dict[str, Any] = dict(metadata or {})
        self.is_new = False
        self.session_file: Path
        self.project_dir: Path
        self.session_id: str
        self.index = SessionIndex()
        self._auto_repair = auto_repair

        if session_file is not None:
            path = Path(session_file).expanduser()
            if not path.is_absolute():
                path = path.resolve()
            self.session_file = path
            self.project_dir = path.parent
            file_session_id = validate_session_id(path.stem)
            if path.exists():
                if create:
                    raise SessionError(f"Session file already exists: {path}")
                self.session_id = file_session_id
                self._load()
            elif create:
                self.session_id = session_id or file_session_id
                self._create_file()
            else:
                raise SessionNotFoundError(f"Session file not found: {path}")
            if self._workspace is None:
                cwd = self.session_metadata.get("cwd")
                self._workspace = Path(cwd).expanduser().resolve() if isinstance(cwd, str) and cwd else None
            self.workspace = self._workspace or Path.cwd().resolve()
            return

        if self._workspace is None:
            raise ValueError("SessionManager requires a workspace path.")
        self.workspace = self._workspace
        self.project_dir = self.base_dir / project_hash(self.workspace)
        if session_id is not None:
            session_id = validate_session_id(session_id)
            self.session_id = session_id
            if create and (self.project_dir / f"{self.session_id}.jsonl").exists():
                raise SessionError(
                    f"Session {self.session_id!r} already exists in {self.project_dir}."
                )
        elif create:
            self.session_id = self._generate_session_id()
        else:
            raise SessionNotFoundError("Provide a session_id to load a session.")

        self.session_file = self.project_dir / f"{self.session_id}.jsonl"
        if self.session_file.exists():
            self._load()
        elif create:
            self._create_file()
        else:
            raise SessionNotFoundError(
                f"Session {self.session_id!r} not found for workspace {self.workspace}."
            )

    # ------------------------------------------------------------- constructors
    @classmethod
    def create(
        cls,
        workspace: Path | str,
        *,
        base_dir: Path | str | None = None,
        session_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "SessionManager":
        telemetry = get_telemetry()
        if not getattr(telemetry, "active", False):
            return cls(
                workspace,
                base_dir=base_dir,
                session_id=session_id,
                create=True,
                metadata=metadata,
            )
        with telemetry.observation(
            "session.create",
            as_type="span",
            input={
                "workspace": str(workspace),
                "metadata": dict(metadata or {}),
            },
            metadata={"requested_session_id": session_id, "base_dir": str(base_dir) if base_dir else None},
        ) as observation:
            manager = cls(
                workspace,
                base_dir=base_dir,
                session_id=session_id,
                create=True,
                metadata=metadata,
            )
            observation.update(
                output={
                    "session_id": manager.session_id,
                    "path": str(manager.session_file),
                    "entry_count": manager.entry_count,
                    "warnings": list(manager.warnings),
                },
                metadata={
                    "session_id": manager.session_id,
                    "workspace": str(manager.workspace),
                    "is_new": manager.is_new,
                },
            )
            return manager

    @classmethod
    def load(
        cls,
        session_id: str,
        *,
        workspace: Path | str,
        base_dir: Path | str | None = None,
        auto_repair: bool = True,
    ) -> "SessionManager":
        telemetry = get_telemetry()
        if not getattr(telemetry, "active", False):
            return cls(
                workspace,
                base_dir=base_dir,
                session_id=session_id,
                create=False,
                auto_repair=auto_repair,
            )
        with telemetry.observation(
            "session.load",
            as_type="span",
            input={"session_id": session_id, "workspace": str(workspace)},
            metadata={"base_dir": str(base_dir) if base_dir else None, "auto_repair": auto_repair},
        ) as observation:
            manager = cls(
                workspace,
                base_dir=base_dir,
                session_id=session_id,
                create=False,
                auto_repair=auto_repair,
            )
            observation.update(
                output={
                    "session_id": manager.session_id,
                    "path": str(manager.session_file),
                    "entry_count": manager.entry_count,
                    "leaf_id": manager.leaf_id,
                    "warnings": list(manager.warnings),
                },
                metadata={
                    "session_id": manager.session_id,
                    "workspace": str(manager.workspace),
                    "branch_length": len(manager.get_branch()),
                    "warnings": len(manager.warnings),
                },
            )
            return manager

    @classmethod
    def open(
        cls,
        session_file: Path | str,
        *,
        workspace: Path | str | None = None,
        auto_repair: bool = True,
    ) -> "SessionManager":
        return cls(
            workspace,
            session_file=session_file,
            create=False,
            auto_repair=auto_repair,
        )

    @classmethod
    def list_available_sessions(
        cls,
        workspace: Path | str,
        *,
        base_dir: Path | str | None = None,
    ) -> list[SessionSummary]:
        resolved = Path(workspace).expanduser().resolve()
        project_dir = (Path(base_dir).expanduser() if base_dir else default_sessions_dir()) / project_hash(resolved)
        return cls._list_directory(project_dir)

    # -------------------------------------------------------------- file helpers
    def _generate_session_id(self) -> str:
        for _ in range(100):
            candidate = f"sess_{uuid.uuid4().hex[:16]}"
            if not (self.project_dir / f"{candidate}.jsonl").exists():
                return candidate
        raise SessionError("Could not generate a unique session id.")

    def _generate_entry_id(self, entry_type: str) -> str:
        prefixes = {
            "session": "sess",
            "message": "msg",
            "system": "sys",
            "custom": "custom",
            "compaction": "cmp",
            "branch_summary": "branch",
        }
        prefix = prefixes.get(entry_type, "entry")
        for _ in range(100):
            candidate = f"{prefix}_{uuid.uuid4().hex[:12]}"
            if candidate not in self.index.entries:
                return candidate
        raise SessionError("Could not generate a unique entry id.")

    def _write_initial_file(self, entry: SessionEntry) -> None:
        self.project_dir.mkdir(parents=True, exist_ok=True)
        temp_path = self.session_file.with_name(
            f"{self.session_file.name}.tmp-{uuid.uuid4().hex[:8]}"
        )
        temp_path.write_text(
            json.dumps(entry.to_dict(), ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(temp_path, self.session_file)

    def _create_file(self) -> None:
        validate_session_id(self.session_id)
        self.session_file.parent.mkdir(parents=True, exist_ok=True)
        timestamp = utc_now()
        metadata = dict(self._metadata_input)
        fields: dict[str, Any] = {
            "sessionId": self.session_id,
            "cwd": str(self.workspace) if self._workspace is not None else "",
            "version": __version__,
            "createdAt": timestamp,
            "metadata": metadata,
        }
        if metadata.get("title") is not None:
            fields["title"] = metadata.get("title")
        root = SessionEntry(
            id=self.session_id,
            parent_id=None,
            type="session",
            timestamp=timestamp,
            fields=fields,
        )
        self._write_initial_file(root)
        self.index = SessionIndex(
            entries={root.id: root},
            leaf_id=root.id,
            order=[root.id],
            children={root.id: []},
        )
        self.is_new = True
        self.warnings = []

    def _append_json_line(self, entry: SessionEntry) -> None:
        self.session_file.parent.mkdir(parents=True, exist_ok=True)
        needs_newline = False
        if self.session_file.exists() and self.session_file.stat().st_size > 0:
            with self.session_file.open("rb") as reader:
                reader.seek(-1, os.SEEK_END)
                needs_newline = reader.read(1) != b"\n"
        payload = json.dumps(entry.to_dict(), ensure_ascii=False) + "\n"
        with self.session_file.open("a", encoding="utf-8", newline="\n") as handle:
            if needs_newline:
                handle.write("\n")
            handle.write(payload)
            handle.flush()
            try:
                os.fsync(handle.fileno())
            except OSError:
                pass

    def _append_record(self, entry: SessionEntry, *, update_leaf: bool = True) -> SessionEntry:
        self._append_json_line(entry)
        self.index.entries[entry.id] = entry
        self.index.order.append(entry.id)
        self.index.children.setdefault(entry.id, [])
        if not entry.is_leaf_marker and entry.parent_id is not None:
            self.index.children.setdefault(entry.parent_id, []).append(entry.id)
        if update_leaf:
            self.index.leaf_id = entry.id
        return entry

    def _load(self) -> None:
        entries, warnings = _read_jsonl_entries(self.session_file)
        self.warnings.extend(warnings)
        if not entries:
            raise SessionLoadError(
                f"No valid session entries found in {self.session_file}."
                + (f" Warnings: {'; '.join(warnings)}" if warnings else "")
            )
        self.index = _rebuild_index(entries, self.warnings)
        self.is_new = False
        root = next((entry for entry in entries if entry.type == "session"), None)
        self._root_entry = root
        if root is None:
            self.warnings.append("Session file has no session metadata entry; using filename id.")
            if self._workspace is None:
                self._workspace = Path.cwd().resolve()
        if self._auto_repair:
            self.repair_interrupted_tools()

    @property
    def session_metadata(self) -> dict[str, Any]:
        root = self.index.entries.get(self.session_id)
        if root is None:
            root = next(
                (entry for entry in self.index.entries.values() if entry.type == "session"),
                None,
            )
        if root is None:
            return {}
        return copy.deepcopy(dict(root.fields))

    @property
    def metadata(self) -> dict[str, Any]:
        metadata = self.session_metadata.get("metadata")
        return dict(metadata) if isinstance(metadata, dict) else {}

    @property
    def created_at(self) -> str | None:
        root = self.index.entries.get(self.session_id)
        return root.timestamp if root is not None else None

    @property
    def updated_at(self) -> str | None:
        if not self.index.order:
            return None
        last = self.index.entries.get(self.index.order[-1])
        return last.timestamp if last is not None else None

    @property
    def leaf_id(self) -> str | None:
        return self.index.leaf_id

    @property
    def leafId(self) -> str | None:
        return self.index.leaf_id

    @property
    def entry_count(self) -> int:
        return len(self.index.entries)

    # -------------------------------------------------------------- append API
    def append_entry(
        self,
        entry_type: str,
        *,
        parent_id: str | None | object = UNSET,
        entry_id: str | None = None,
        timestamp: str | None = None,
        **fields: Any,
    ) -> SessionEntry:
        if not isinstance(entry_type, str) or not entry_type.strip():
            raise SessionError("entry_type must be a non-empty string.")
        entry_type = entry_type.strip()
        if entry_type not in SESSION_ENTRY_TYPES:
            raise SessionError(
                f"Unknown session entry type {entry_type!r}; "
                f"expected one of {', '.join(SESSION_ENTRY_TYPES)}."
            )
        reserved = {"id", "parentId", "parent_id", "type", "timestamp"}
        bad_keys = sorted(set(fields) & reserved)
        if bad_keys:
            raise SessionError(f"Reserved session entry field(s): {', '.join(bad_keys)}")
        if parent_id is UNSET:
            resolved_parent = self.index.leaf_id
        else:
            resolved_parent = parent_id  # type: ignore[assignment]
        if resolved_parent is not None:
            if not isinstance(resolved_parent, str) or resolved_parent not in self.index.entries:
                raise SessionError(f"Unknown parent entry: {resolved_parent!r}")
            if self.index.entries[resolved_parent].is_leaf_marker:
                raise SessionError("Cannot append an entry under an internal leaf marker.")
        if entry_id is None:
            entry_id = self._generate_entry_id(entry_type)
        else:
            if not isinstance(entry_id, str) or not entry_id.strip():
                raise SessionError("entry_id must be a non-empty string.")
            entry_id = entry_id.strip()
            if entry_id in self.index.entries:
                raise SessionError(f"Duplicate session entry id: {entry_id!r}")
        if timestamp is None:
            timestamp = utc_now()
        elif not isinstance(timestamp, str) or not timestamp.strip():
            raise SessionError("timestamp must be a non-empty string.")
        entry = SessionEntry(
            id=entry_id,
            parent_id=resolved_parent,
            type=entry_type,
            timestamp=timestamp,
            fields=copy.deepcopy(fields),
        )
        return self._append_record(entry)

    def create_branch(
        self,
        entry: SessionEntry | Mapping[str, Any] | str | None = None,
        *,
        parent_id: str | None | object = UNSET,
        **extra_fields: Any,
    ) -> SessionEntry:
        """Append a new entry as a child of the selected/current leaf."""
        if parent_id is UNSET:
            resolved_parent = self.index.leaf_id
        else:
            resolved_parent = parent_id  # type: ignore[assignment]
            if resolved_parent is not None and resolved_parent not in self.index.entries:
                raise SessionError(f"Unknown parent entry: {resolved_parent!r}")

        if entry is None:
            entry_type = "custom"
            fields: dict[str, Any] = dict(extra_fields)
            provided_id = None
            timestamp = None
        elif isinstance(entry, SessionEntry):
            entry_type = entry.type
            fields = copy.deepcopy(dict(entry.fields))
            fields.update(extra_fields)
            provided_id = entry.id if entry.id not in self.index.entries else None
            timestamp = entry.timestamp
        elif isinstance(entry, Mapping):
            data = dict(entry)
            raw_type = data.pop("type", None) or extra_fields.pop("type", None) or "custom"
            entry_type = str(raw_type)
            provided_id = data.pop("id", None)
            if provided_id is not None and (not isinstance(provided_id, str) or not provided_id.strip()):
                provided_id = None
            timestamp = data.pop("timestamp", None)
            data.pop("parentId", None)
            data.pop("parent_id", None)
            data.update(extra_fields)
            fields = data
        elif isinstance(entry, str):
            entry_type = entry
            fields = dict(extra_fields)
            provided_id = None
            timestamp = None
        else:
            raise TypeError("entry must be a SessionEntry, mapping, type string, or None.")
        if provided_id is not None and provided_id in self.index.entries:
            provided_id = None
        return self.append_entry(
            entry_type,
            parent_id=resolved_parent,
            entry_id=provided_id,
            timestamp=timestamp,
            **fields,
        )

    def append_message(self, message: Mapping[str, Any]) -> SessionEntry:
        if not isinstance(message, Mapping):
            raise SessionError("message must be an object.")
        payload = copy.deepcopy(dict(message))
        if not isinstance(payload.get("role"), str) or payload["role"] not in {
            "user",
            "assistant",
            "tool",
            "system",
        }:
            raise SessionError("message requires a valid role.")
        return self.append_entry("message", message=payload)

    def append_custom(self, custom_type: str, data: Mapping[str, Any] | None = None, **fields: Any) -> SessionEntry:
        payload = dict(fields)
        payload["customType"] = custom_type
        if data is not None:
            payload["data"] = copy.deepcopy(dict(data))
        return self.append_entry("custom", **payload)

    def append_system(
        self,
        sections: Mapping[str, str | None] | None = None,
        *,
        tools_added: Sequence[ToolDeclaration | Mapping[str, Any]] = (),
        tools_removed: Sequence[str] = (),
        parent_id: str | None | object = UNSET,
        **fields: Any,
    ) -> SessionEntry:
        payload: dict[str, Any] = dict(fields)
        if sections is not None:
            normalized_sections: dict[str, str | None] = {}
            for name, content in sections.items():
                if not isinstance(name, str) or not name.strip():
                    raise SessionError("System section names must be non-empty strings.")
                if content is not None and not isinstance(content, str):
                    raise SessionError("System section content must be a string or null.")
                normalized_sections[name] = content
            payload["sections"] = normalized_sections
        added: list[dict[str, Any]] = []
        for tool in tools_added:
            if isinstance(tool, ToolDeclaration):
                added.append(tool.to_dict())
            elif isinstance(tool, Mapping):
                added.append(ToolDeclaration.from_dict(dict(tool)).to_dict())
            else:
                raise SessionError("tools_added entries must be ToolDeclaration objects or mappings.")
        if added:
            payload["toolsAdded"] = added
        removed = [str(name) for name in tools_removed if isinstance(name, str) and name.strip()]
        if removed:
            payload["toolsRemoved"] = removed
        if "sections" not in payload and "toolsAdded" not in payload and "toolsRemoved" not in payload:
            raise SessionError("System entry requires sections or tool changes.")
        return self.append_entry("system", parent_id=parent_id, **payload)

    def append_compaction(
        self,
        summary: str,
        *,
        first_kept_entry_id: str | None = None,
        covered_entry_ids: Sequence[str] = (),
        **fields: Any,
    ) -> SessionEntry:
        if not isinstance(summary, str) or not summary.strip():
            raise SessionError("Compaction summary must be a non-empty string.")
        payload: dict[str, Any] = {"summary": summary}
        if first_kept_entry_id is not None:
            payload["firstKeptEntryId"] = first_kept_entry_id
        if covered_entry_ids:
            payload["coveredEntryIds"] = [str(item) for item in covered_entry_ids]
        payload.update(fields)
        return self.append_entry("compaction", **payload)

    def append_branch_summary(
        self,
        summary: str,
        *,
        parent_id: str | None | object = UNSET,
        common_ancestor_id: str | None = None,
        abandoned_leaf_id: str | None = None,
        destination_entry_id: str | None = None,
        abandoned_entry_ids: Sequence[str] = (),
        files_read: Sequence[str] = (),
        files_modified: Sequence[str] = (),
        **fields: Any,
    ) -> SessionEntry:
        """Append a branch summary entry; original messages remain untouched."""
        if not isinstance(summary, str) or not summary.strip():
            raise SessionError("Branch summary must be a non-empty string.")
        payload: dict[str, Any] = {
            "summary": summary.strip(),
            "commonAncestorId": common_ancestor_id,
            "abandonedLeafId": abandoned_leaf_id,
            "destinationEntryId": destination_entry_id,
            "abandonedEntryIds": [str(item) for item in abandoned_entry_ids],
            "filesRead": [str(item) for item in files_read],
            "filesModified": [str(item) for item in files_modified],
        }
        payload.update(fields)
        return self.append_entry("branch_summary", parent_id=parent_id, **payload)

    # ------------------------------------------------------------ navigation API
    def get_entry(self, entry_id: str) -> SessionEntry:
        try:
            return self.index.entries[entry_id]
        except KeyError as exc:
            raise SessionError(f"Unknown session entry: {entry_id!r}") from exc

    def get_leaf_id(self) -> str | None:
        return self.index.leaf_id

    def tree_navigation_plan(self, entry_id: str) -> TreeNavigationPlan:
        """Resolve a selected entry into a destination, shared ancestor, and abandoned branch."""
        if not isinstance(entry_id, str) or not entry_id.strip():
            raise SessionError("Entry id must be a non-empty string.")
        selected = self.get_entry(entry_id.strip())
        if selected.is_leaf_marker:
            raise SessionError("Cannot navigate to an internal leaf marker.")
        selected_role = None
        editor_text = None
        is_user_message = False
        if selected.type == "message" and selected.message is not None:
            role = selected.message.get("role")
            selected_role = role if isinstance(role, str) else None
            if selected_role == "user":
                is_user_message = True
                content = selected.message.get("content")
                editor_text = content if isinstance(content, str) else ""
        destination_id = selected.parent_id if is_user_message else selected.id
        if destination_id is None:
            destination_id = selected.id
        destination = self.get_entry(destination_id)
        if destination.is_leaf_marker:
            raise SessionError("Navigation destination cannot be an internal leaf marker.")

        current_branch = self.get_branch() if self.leaf_id is not None else []
        destination_branch = self.get_branch(destination_id)
        common_count = 0
        for left, right in zip(current_branch, destination_branch):
            if left.id != right.id:
                break
            common_count += 1
        common_ancestor = current_branch[common_count - 1].id if common_count else None
        abandoned = tuple(current_branch[common_count:])
        return TreeNavigationPlan(
            selected_entry_id=selected.id,
            destination_entry_id=destination.id,
            selected_type=selected.type,
            selected_role=selected_role,
            is_user_message=is_user_message,
            editor_text=editor_text,
            current_leaf_id=self.leaf_id,
            common_ancestor_id=common_ancestor,
            abandoned_entry_ids=tuple(entry.id for entry in abandoned),
            abandoned_entries=abandoned,
        )

    def get_parent(self, entry_id: str) -> SessionEntry | None:
        entry = self.get_entry(entry_id)
        if entry.parent_id is None:
            return None
        return self.index.entries.get(entry.parent_id)

    def get_children(self, entry_id: str) -> list[str]:
        return list(self.index.children.get(entry_id, ()))

    def get_branch(self, entry_id: str | None = None) -> list[SessionEntry]:
        current_id = self.index.leaf_id if entry_id is None else entry_id
        if current_id is None:
            return []
        if current_id not in self.index.entries:
            raise SessionError(f"Unknown branch leaf entry: {current_id!r}")
        path: list[SessionEntry] = []
        seen: set[str] = set()
        while current_id is not None:
            if current_id in seen:
                self.warnings.append(f"Cycle detected while walking branch at {current_id!r}.")
                break
            seen.add(current_id)
            entry = self.index.entries.get(current_id)
            if entry is None:
                self.warnings.append(f"Branch references missing entry {current_id!r}.")
                break
            path.append(entry)
            current_id = entry.parent_id
        path.reverse()
        return path

    def get_branch_history(self, leaf_id: str | None = None) -> list[SessionEntry]:
        return self.get_branch(leaf_id)

    def set_leaf(self, entry_id: str) -> str:
        telemetry = get_telemetry()
        if not getattr(telemetry, "active", False):
            return self._set_leaf_inner(entry_id)
        previous_leaf = self.index.leaf_id
        with telemetry.observation(
            "session.navigate",
            as_type="span",
            input={"target_entry_id": entry_id, "current_leaf_id": previous_leaf},
            metadata={"session_id": self.session_id},
        ) as observation:
            leaf = self._set_leaf_inner(entry_id)
            observation.update(
                output={"leaf_id": leaf, "previous_leaf_id": previous_leaf},
                metadata={
                    "session_id": self.session_id,
                    "target_entry_id": entry_id,
                    "leaf_id": leaf,
                    "changed": previous_leaf != leaf,
                },
            )
            return leaf

    def _set_leaf_inner(self, entry_id: str) -> str:
        if not isinstance(entry_id, str) or entry_id not in self.index.entries:
            raise SessionError(f"Unknown session entry: {entry_id!r}")
        target = self.index.entries[entry_id]
        if target.is_leaf_marker:
            raise SessionError("Cannot set the active leaf to an internal leaf marker.")
        if self.index.leaf_id == entry_id:
            return entry_id
        marker = SessionEntry(
            id=self._generate_entry_id("custom"),
            parent_id=self.index.leaf_id,
            type="custom",
            timestamp=utc_now(),
            fields={"customType": "leaf", "leafId": entry_id},
        )
        self._append_record(marker, update_leaf=False)
        self.index.leaf_id = entry_id
        return entry_id

    def get_tree(self) -> list[dict[str, Any]]:
        """Return a nested, display-friendly tree of non-marker entries."""
        entries = self.index.entries
        roots = [
            entry
            for entry in self.index.order_entries()
            if not entry.is_leaf_marker
        ]
        root_nodes = []
        for entry in roots:
            parent_valid = (
                entry.parent_id is not None
                and entry.parent_id in entries
                and not entries[entry.parent_id].is_leaf_marker
            )
            if entry.parent_id is None or not parent_valid:
                root_nodes.append(entry)
        visited: set[str] = set()

        def build(entry: SessionEntry) -> dict[str, Any]:
            visited.add(entry.id)
            node: dict[str, Any] = {
                "id": entry.id,
                "parentId": entry.parent_id,
                "type": entry.type,
                "timestamp": entry.timestamp,
                "preview": self._entry_preview(entry),
                "children": [],
            }
            for child_id in self.index.children.get(entry.id, ()):
                child = entries.get(child_id)
                if child is None or child.is_leaf_marker or child.id in visited:
                    continue
                node["children"].append(build(child))
            return node

        tree = [build(root) for root in root_nodes]
        # Include any entries disconnected from roots (for example after a cycle).
        for entry in self.index.order_entries():
            if entry.is_leaf_marker or entry.id in visited:
                continue
            tree.append(build(entry))
        return tree

    def _entry_preview(self, entry: SessionEntry) -> str:
        if entry.type == "message":
            message = entry.message or {}
            role = str(message.get("role") or "message")
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                preview = " ".join(content.split())
                return f"{role}: {preview[:60]}{'...' if len(preview) > 60 else ''}"
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                names = []
                for call in tool_calls:
                    if isinstance(call, dict):
                        fn = call.get("function")
                        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                            names.append(fn["name"])
                return f"{role}: tool calls {', '.join(names)}"
            return f"{role}: (empty)"
        if entry.type == "compaction":
            return "compaction: " + " ".join(str(entry.summary or "").split())[:60]
        if entry.type == "branch_summary":
            return "branch summary: " + " ".join(str(entry.summary or "").split())[:60]
        if entry.type == "system":
            changed = []
            if isinstance(entry.sections, dict):
                changed.extend(entry.sections)
            if entry.get("toolsAdded"):
                changed.append("tools+")
            if entry.get("toolsRemoved"):
                changed.append("tools-")
            return "system update: " + (", ".join(changed[:4]) or "(none)")
        if entry.type == "custom":
            custom_type = entry.custom_type or "custom"
            data = entry.get("data")
            if isinstance(data, dict) and data.get("title"):
                return f"{custom_type}: {data['title']}"
            return custom_type
        if entry.type == "session":
            return "session"
        return entry.type

    def format_tree_lines(self, leaf_id: str | None = None) -> list[str]:
        """Return indented human-readable lines for the session branch tree."""
        tree = self.get_tree()
        active_path_ids = {entry.id for entry in self.get_branch(leaf_id)}
        lines: list[str] = []

        def visit(node: dict[str, Any], depth: int) -> None:
            marker = "*" if node["id"] in active_path_ids else " "
            lines.append(
                f"{'  ' * depth}{marker} {node['id']} [{node['type']}] {node['preview']}"
            )
            for child in node["children"]:
                visit(child, depth + 1)

        for root in tree:
            visit(root, 0)
        return lines

    def order_entries(self) -> list[SessionEntry]:
        return [self.index.entries[entry_id] for entry_id in self.index.order if entry_id in self.index.entries]

    # ------------------------------------------------------- prompt/tool replay
    def effective_prompt_sections(
        self, leaf_id: str | None = None
    ) -> list[PromptSection]:
        branch = self.get_branch(leaf_id)
        sections: dict[str, str] = {}
        for entry in branch:
            if entry.type != "system" or not isinstance(entry.sections, dict):
                continue
            for name, content in entry.sections.items():
                if not isinstance(name, str):
                    continue
                if content is None:
                    sections.pop(name, None)
                elif isinstance(content, str):
                    sections[name] = content
        return [PromptSection(name, content) for name, content in sections.items()]

    def effective_prompt_dict(self, leaf_id: str | None = None) -> dict[str, str]:
        return {section.name: section.content for section in self.effective_prompt_sections(leaf_id)}

    def render_branch_system_prompt(self, leaf_id: str | None = None) -> str:
        return render_system_prompt(self.effective_prompt_sections(leaf_id))

    def effective_plan_mode(self, leaf_id: str | None = None) -> bool | None:
        """Derive the branch's persisted Plan-mode state from its model section."""
        model_section = self.effective_prompt_dict(leaf_id).get("model")
        if not isinstance(model_section, str):
            return None
        if "- Mode: PLAN (read-only)" in model_section:
            return True
        if "- Mode: ACT" in model_section:
            return False
        return None

    def effective_tools(self, leaf_id: str | None = None) -> list[ToolDeclaration]:
        branch = self.get_branch(leaf_id)
        tools: dict[str, ToolDeclaration] = {}
        for entry in branch:
            if entry.type != "system":
                continue
            removed = entry.get("toolsRemoved")
            if isinstance(removed, list):
                for name in removed:
                    if isinstance(name, str):
                        tools.pop(name, None)
            added = entry.get("toolsAdded")
            if isinstance(added, list):
                for item in added:
                    if isinstance(item, dict):
                        try:
                            declaration = ToolDeclaration.from_dict(item)
                        except ValueError:
                            continue
                        tools[declaration.name] = declaration
        return list(tools.values())

    def sync_system_sections(
        self,
        current_sections: (
            Sequence[PromptSection] | Mapping[str, str] | PromptBuilder
        ),
        *,
        parent_id: str | None | object = UNSET,
    ) -> SessionEntry | None:
        base_leaf = self.index.leaf_id if parent_id is UNSET else parent_id  # type: ignore[assignment]
        previous = self.effective_prompt_sections(base_leaf)
        current = _normalize_prompt_sections(current_sections)
        diff = diff_system_prompt_sections(previous, current)
        updates = diff.changed_sections()
        if not updates:
            return None
        return self.append_system(sections=updates, parent_id=parent_id)

    def sync_tool_declarations(
        self,
        current_tools: Sequence[ToolDeclaration | Mapping[str, Any]],
        *,
        parent_id: str | None | object = UNSET,
    ) -> SessionEntry | None:
        base_leaf = self.index.leaf_id if parent_id is UNSET else parent_id  # type: ignore[assignment]
        previous = self.effective_tools(base_leaf)
        current = [
            tool if isinstance(tool, ToolDeclaration) else ToolDeclaration.from_dict(dict(tool))
            for tool in current_tools
        ]
        change = diff_tool_declarations(previous, current)
        if change.empty:
            return None
        return self.append_system(
            tools_added=change.tools_added,
            tools_removed=change.tools_removed,
            parent_id=parent_id,
        )

    def sync_system_state(
        self,
        sections: Sequence[PromptSection] | Mapping[str, str] | PromptBuilder,
        tools: Sequence[ToolDeclaration | Mapping[str, Any]],
        *,
        parent_id: str | None | object = UNSET,
    ) -> SessionEntry | None:
        base_leaf = self.index.leaf_id if parent_id is UNSET else parent_id  # type: ignore[assignment]
        previous_sections = self.effective_prompt_sections(base_leaf)
        current_sections = _normalize_prompt_sections(sections)
        section_diff = diff_system_prompt_sections(previous_sections, current_sections)
        section_updates = section_diff.changed_sections()
        previous_tools = self.effective_tools(base_leaf)
        current_tools = [
            tool if isinstance(tool, ToolDeclaration) else ToolDeclaration.from_dict(dict(tool))
            for tool in tools
        ]
        tool_change = diff_tool_declarations(previous_tools, current_tools)
        if not section_updates and tool_change.empty:
            return None
        return self.append_system(
            sections=section_updates or None,
            tools_added=tool_change.tools_added,
            tools_removed=tool_change.tools_removed,
            parent_id=parent_id,
        )

    def ensure_initial_system(
        self,
        sections: Sequence[PromptSection] | Mapping[str, str] | PromptBuilder,
        tools: Sequence[ToolDeclaration | Mapping[str, Any]] = (),
    ) -> SessionEntry | None:
        branch = self.get_branch()
        if any(entry.type == "system" for entry in branch):
            return None
        normalized = _normalize_prompt_sections(sections)
        payload_sections = {section.name: section.content for section in normalized}
        declarations = [
            tool if isinstance(tool, ToolDeclaration) else ToolDeclaration.from_dict(dict(tool))
            for tool in tools
        ]
        return self.append_system(
            sections=payload_sections if payload_sections else None,
            tools_added=declarations,
        )

    # ------------------------------------------------------- context compaction
    def build_conversation_context(self, leaf_id: str | None = None) -> list[dict[str, Any]]:
        """Reconstruct the linear canonical conversation for the active branch."""
        telemetry = get_telemetry()
        if not getattr(telemetry, "active", False):
            return canonical_messages_from_entries(self.get_branch(leaf_id))
        with telemetry.observation(
            "session.context_rebuild",
            as_type="span",
            input={"leaf_id": leaf_id or self.leaf_id},
            metadata={"session_id": self.session_id},
        ) as observation:
            messages = canonical_messages_from_entries(self.get_branch(leaf_id))
            roles: dict[str, int] = {}
            for message in messages:
                role = str(message.get("role") or "unknown")
                roles[role] = roles.get(role, 0) + 1
            observation.update(
                output={"message_count": len(messages), "roles": roles},
                metadata={
                    "message_count": len(messages),
                    "roles": roles,
                    "tool_messages": roles.get("tool", 0),
                },
            )
            return messages

    def repair_interrupted_tools(self) -> list[SessionEntry]:
        """Append synthetic tool results for a trailing interrupted tool execution."""
        branch = self.get_branch()
        message_entries = [entry for entry in branch if entry.type == "message" and entry.message is not None]
        if not message_entries:
            return []
        last_assistant_idx = None
        for idx in range(len(message_entries) - 1, -1, -1):
            if (message_entries[idx].message or {}).get("role") == "assistant":
                last_assistant_idx = idx
                break
        if last_assistant_idx is None:
            return []
        assistant_message = message_entries[last_assistant_idx].message or {}
        raw_calls = assistant_message.get("tool_calls")
        expected: list[str] = []
        if isinstance(raw_calls, list):
            for call in raw_calls:
                if isinstance(call, dict):
                    call_id = call.get("id")
                    if isinstance(call_id, str) and call_id:
                        expected.append(call_id)
        if not expected:
            return []
        # Only repair when the tail is the assistant tool-call message plus tool results.
        tail = message_entries[last_assistant_idx + 1 :]
        if any((entry.message or {}).get("role") != "tool" for entry in tail):
            return []
        answered = {
            (entry.message or {}).get("tool_call_id")
            for entry in tail
            if isinstance((entry.message or {}).get("tool_call_id"), str)
        }
        missing = [call_id for call_id in expected if call_id not in answered]
        if not missing:
            return []
        added: list[SessionEntry] = []
        for call_id in missing:
            message = {
                "role": "tool",
                "tool_call_id": call_id,
                "content": "Error: tool execution was interrupted before a result was recorded.",
            }
            self.warnings.append(
                f"Recovered interrupted tool execution for tool_call_id={call_id!r} with a synthetic error result."
            )
            added.append(self.append_message(message))
        return added

    def compact(
        self,
        *,
        keep_recent_messages: int = 4,
        summarizer: Callable[[list[dict[str, Any]]], str] | None = None,
        leaf_id: str | None = None,
    ) -> SessionEntry | None:
        target_leaf = self.index.leaf_id if leaf_id is None else leaf_id
        if target_leaf is None:
            return None
        if leaf_id is not None and leaf_id != self.index.leaf_id:
            raise SessionError("Compaction currently supports only the active branch.")
        branch = self.get_branch(target_leaf)
        retained, previous_summary = retained_message_entries(branch)
        if len(retained) < 2:
            return None
        keep_recent = max(0, int(keep_recent_messages))
        target = max(1, len(retained) - keep_recent)
        user_indices = [
            index
            for index, entry in enumerate(retained)
            if (entry.message or {}).get("role") == "user"
        ]
        candidates = [index for index in user_indices if 0 < index < len(retained)]
        if not candidates:
            return None
        at_or_before = [index for index in candidates if index <= target]
        split = max(at_or_before) if at_or_before else min(candidates)
        if split <= 0 or split >= len(retained):
            return None
        covered_entries = retained[:split]
        covered_messages = [
            copy.deepcopy(entry.message or {}) for entry in covered_entries
        ]
        if previous_summary:
            covered_messages.insert(
                0,
                {"role": "user", "content": f"Previous conversation summary:\n{previous_summary}"},
            )
        summarize = summarizer or (lambda items: summarize_messages(items))
        summary = summarize(covered_messages)
        if not isinstance(summary, str) or not summary.strip():
            raise SessionError("Compaction summarizer must return a non-empty string.")
        first_kept_id = retained[split].id
        return self.append_compaction(
            summary.strip(),
            first_kept_entry_id=first_kept_id,
            covered_entry_ids=[entry.id for entry in covered_entries],
            messageCount=len(covered_entries),
        )

    def maybe_compact(
        self,
        max_context_tokens: int,
        *,
        keep_recent_messages: int = 4,
        summarizer: Callable[[list[dict[str, Any]]], str] | None = None,
    ) -> SessionEntry | None:
        if max_context_tokens <= 0:
            return None
        context = self.build_conversation_context()
        if estimate_message_tokens(context) <= max_context_tokens:
            return None
        return self.compact(
            keep_recent_messages=keep_recent_messages,
            summarizer=summarizer,
        )

    # ----------------------------------------------------------- sessions/export
    @classmethod
    def _list_directory(cls, project_dir: Path) -> list[SessionSummary]:
        if not project_dir.is_dir():
            return []
        summaries: list[SessionSummary] = []
        for path in sorted(project_dir.glob("*.jsonl")):
            entries, warnings = _read_jsonl_entries(path)
            if not entries:
                continue
            temp_warnings: list[str] = list(warnings)
            index = _rebuild_index(entries, temp_warnings)
            root = next((entry for entry in entries if entry.type == "session"), None)
            metadata = root.fields.get("metadata") if root and isinstance(root.fields.get("metadata"), dict) else {}
            cwd = root.fields.get("cwd") if root else None
            model = metadata.get("model") if isinstance(metadata, dict) else None
            provider = metadata.get("provider") if isinstance(metadata, dict) else None
            title = (
                root.fields.get("title")
                if root and isinstance(root.fields.get("title"), str)
                else metadata.get("title") if isinstance(metadata, dict) and isinstance(metadata.get("title"), str) else None
            )
            summaries.append(
                SessionSummary(
                    session_id=(
                        root.fields.get("sessionId")
                        if root and isinstance(root.fields.get("sessionId"), str)
                        else path.stem
                    ),
                    path=path,
                    created_at=root.timestamp if root else entries[0].timestamp,
                    updated_at=entries[-1].timestamp,
                    entry_count=len(entries),
                    leaf_id=index.leaf_id,
                    cwd=str(cwd) if isinstance(cwd, str) else None,
                    title=title,
                    model=str(model) if model is not None else None,
                    provider=str(provider) if provider is not None else None,
                    warnings=tuple(temp_warnings),
                )
            )
        summaries.sort(key=lambda summary: (summary.updated_at, summary.created_at), reverse=True)
        return summaries

    def list_sessions(self) -> list[SessionSummary]:
        return self._list_directory(self.project_dir)

    def session_info(self) -> dict[str, Any]:
        return {
            "sessionId": self.session_id,
            "path": str(self.session_file),
            "workspace": str(self.workspace),
            "leafId": self.leaf_id,
            "entryCount": self.entry_count,
            "branchLength": len(self.get_branch()),
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
            "metadata": self.metadata,
            "warnings": list(self.warnings),
        }

    def switch(self, session_id: str) -> "SessionManager":
        return SessionManager.load(
            session_id,
            workspace=self.workspace,
            base_dir=self.base_dir,
            auto_repair=self._auto_repair,
        )

    def fork(self, *, session_id: str | None = None) -> "SessionManager":
        telemetry = get_telemetry()
        if not getattr(telemetry, "active", False):
            return self._fork_inner(session_id=session_id)
        with telemetry.observation(
            "session.fork",
            as_type="span",
            input={"source_session_id": self.session_id, "leaf_id": self.leaf_id, "requested_session_id": session_id},
            metadata={"workspace": str(self.workspace)},
        ) as observation:
            manager = self._fork_inner(session_id=session_id)
            observation.update(
                output={
                    "session_id": manager.session_id,
                    "path": str(manager.session_file),
                    "entry_count": manager.entry_count,
                },
                metadata={
                    "session_id": manager.session_id,
                    "forked_from": self.session_id,
                    "entry_count": manager.entry_count,
                },
            )
            return manager

    def _fork_inner(self, *, session_id: str | None = None) -> "SessionManager":
        branch = self.get_branch()
        new_id = session_id or None
        metadata = dict(self.metadata)
        metadata.update(
            {
                "forkedFrom": self.session_id,
                "forkedFromLeafId": self.leaf_id,
            }
        )
        if new_id is not None:
            metadata["title"] = f"Fork of {self.session_id}"
        else:
            parent_title = metadata.get("title")
            if not isinstance(parent_title, str) or not parent_title.strip():
                parent_title = self.session_id
            metadata["title"] = f"Fork of {parent_title}"
        new_manager = SessionManager.create(
            self.workspace,
            base_dir=self.base_dir,
            session_id=new_id,
            metadata=metadata,
        )
        id_map: dict[str, str] = {}
        root = next((entry for entry in branch if entry.type == "session"), None)
        if root is not None:
            id_map[root.id] = new_manager.session_id
        for entry in branch:
            if entry.type == "session":
                continue
            new_id_entry = new_manager._generate_entry_id(entry.type)
            mapped_parent = id_map.get(entry.parent_id) if entry.parent_id is not None else None
            if mapped_parent is None and entry.parent_id is not None:
                mapped_parent = new_manager.session_id
            add_fields = copy.deepcopy(dict(entry.fields))
            if entry.type == "compaction":
                first_kept = add_fields.get("firstKeptEntryId")
                if isinstance(first_kept, str):
                    add_fields["firstKeptEntryId"] = id_map.get(first_kept, first_kept)
                covered = add_fields.get("coveredEntryIds")
                if isinstance(covered, list):
                    add_fields["coveredEntryIds"] = [
                        id_map.get(item, item) if isinstance(item, str) else item
                        for item in covered
                    ]
            elif entry.type == "branch_summary":
                for key in ("commonAncestorId", "abandonedLeafId", "destinationEntryId"):
                    value = add_fields.get(key)
                    if isinstance(value, str):
                        add_fields[key] = id_map.get(value, value)
            new_manager.append_entry(
                entry.type,
                parent_id=mapped_parent,
                entry_id=new_id_entry,
                timestamp=entry.timestamp,
                **add_fields,
            )
            id_map[entry.id] = new_id_entry
        # Preserve the exact active leaf on the copied linear branch when possible.
        if branch and not branch[-1].is_leaf_marker:
            new_leaf = id_map.get(branch[-1].id)
            if new_leaf is not None:
                # The last appended entry is the branch tail; set_leaf is a no-op if equal.
                new_manager.set_leaf(new_leaf)
        return new_manager

    def export_history(self, leaf_id: str | None = None) -> list[dict[str, Any]]:
        return [entry.to_dict() for entry in self.get_branch(leaf_id)]

    def export_session(self, leaf_id: str | None = None) -> dict[str, Any]:
        return {
            "sessionId": self.session_id,
            "workspace": str(self.workspace),
            "leafId": self.index.leaf_id if leaf_id is None else leaf_id,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
            "metadata": self.metadata,
            "entries": self.export_history(leaf_id),
            "messages": self.build_conversation_context(leaf_id),
        }

    def export_json(self, *, indent: int = 2, leaf_id: str | None = None) -> str:
        return json.dumps(self.export_session(leaf_id), ensure_ascii=False, indent=indent)


def _normalize_prompt_sections(
    sections: Sequence[Any] | Mapping[str, str] | PromptBuilder,
) -> list[PromptSection]:
    if isinstance(sections, PromptBuilder):
        return sections.build_system_prompt_sections()
    if isinstance(sections, Mapping):
        return [PromptSection(str(name), str(content)) for name, content in sections.items()]
    normalized: list[PromptSection] = []
    for section in sections:
        if isinstance(section, PromptSection):
            normalized.append(section)
        elif isinstance(section, Mapping):
            normalized.append(PromptSection(str(section["name"]), str(section.get("content", ""))))
        elif isinstance(section, tuple) and len(section) == 2:
            normalized.append(PromptSection(str(section[0]), str(section[1])))
        else:
            raise TypeError("Expected PromptSection, mapping, (name, content) pair, or PromptBuilder.")
    return normalized


def _order_entries(self: SessionIndex) -> list[SessionEntry]:
    return self.order_entries()
