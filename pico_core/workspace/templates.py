"""Simple Markdown prompt templates with positional/default argument substitution."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .codebase import global_pico_config_dirs

MAX_TEMPLATE_BYTES = 1_000_000
MAX_TEMPLATE_FRONTMATTER_BYTES = 8192
MAX_TEMPLATE_FRONTMATTER_LINES = 200
PROMPT_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_KNOWN_FIELDS = frozenset({"description", "argument-hint", "argument_hint"})
_ARG_PATTERN = re.compile(
    r"\$\{(?P<brace>ARGUMENTS|@|\d+)(?::-(?P<default>[^}]*))?\}"
    r"|\$(?P<all>ARGUMENTS)\b"
    r"|\$(?P<at>@)"
    r"|\$(?P<number>\d+)"
)


@dataclass(frozen=True)
class PromptTemplate:
    """One discovered prompt template; frontmatter metadata plus Markdown body."""

    name: str
    description: str
    argument_hint: str
    path: Path
    directory: Path
    source: str  # project | global
    display_path: str
    body: str

    @property
    def content(self) -> str:
        return self.body

    def expand(self, arguments: str = "") -> str:
        return expand_prompt_template(self.body, arguments)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "argumentHint": self.argument_hint,
            "path": str(self.path),
            "displayPath": self.display_path,
            "directory": str(self.directory),
            "source": self.source,
        }


@dataclass(frozen=True)
class PromptTemplateDiagnostic:
    """Non-fatal prompt template discovery/parse diagnostic."""

    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "message": self.message}


def _unquote(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        quote = text[0]
        inner = text[1:-1]
        if quote == '"':
            try:
                decoded = json.loads(text)
            except ValueError:
                return inner
            return decoded if isinstance(decoded, str) else inner
        return inner.replace("''", "'")
    return text


def _parse_template_file(path: Path) -> tuple[dict[str, str] | None, list[str]]:
    """Return (fields, issues); fields is None on fatal parse errors."""
    issues: list[str] = []
    try:
        if path.is_symlink():
            return None, ["Prompt template is a symbolic link; refusing to read it."]
        size = path.stat().st_size
        if size > MAX_TEMPLATE_BYTES:
            return None, [f"Prompt template exceeds {MAX_TEMPLATE_BYTES} bytes and was skipped."]
        text = path.read_bytes().decode("utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        return None, [f"Could not read prompt template: {exc.__class__.__name__}"]

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    description = ""
    argument_hint = ""
    body = text
    if lines and lines[0].strip() == "---":
        raw_fields: dict[str, str] = {}
        errors: list[str] = []
        closed_at: int | None = None
        total_bytes = len(lines[0].encode("utf-8")) + 1
        frontmatter_lines = 0
        for index in range(1, len(lines)):
            raw_line = lines[index]
            total_bytes += len(raw_line.encode("utf-8", errors="replace")) + 1
            frontmatter_lines += 1
            if total_bytes > MAX_TEMPLATE_FRONTMATTER_BYTES or frontmatter_lines > MAX_TEMPLATE_FRONTMATTER_LINES:
                return None, [
                    f"Template frontmatter exceeds {MAX_TEMPLATE_FRONTMATTER_BYTES} bytes or "
                    f"{MAX_TEMPLATE_FRONTMATTER_LINES} lines."
                ]
            if raw_line.strip() == "---":
                closed_at = index
                break
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                errors.append(
                    f"Malformed frontmatter line {index}: expected 'key: value'."
                )
                continue
            key, raw_value = line.split(":", 1)
            key = key.strip()
            if not key or any(char.isspace() for char in key):
                errors.append(f"Malformed frontmatter key on line {index}.")
                continue
            if key not in _KNOWN_FIELDS:
                issues.append(f"Unsupported frontmatter field {key!r} ignored.")
                continue
            if key in raw_fields:
                errors.append(f"Duplicate frontmatter field {key!r}.")
                continue
            raw_fields[key] = raw_value.strip()
        if closed_at is None:
            return None, ["Missing closing '---' for template frontmatter."]
        if errors:
            return None, [*errors, *issues]
        description = " ".join(_unquote(raw_fields.get("description", "")).split())
        argument_hint = _unquote(
            raw_fields.get("argument-hint", raw_fields.get("argument_hint", ""))
        ).strip()
        body = "\n".join(lines[closed_at + 1 :])
        body = body.lstrip("\n")
    if not body.strip():
        return None, ["Prompt template has no content; skipped."]
    return {
        "description": description,
        "argument_hint": argument_hint,
        "body": body,
    }, issues


def parse_template_arguments(arguments: str) -> list[str]:
    """Split arguments with Pi-style shell quoting (quotes start at token start)."""
    text = str(arguments or "")
    parsed: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        while index < length and text[index].isspace():
            index += 1
        if index >= length:
            break
        quote = text[index] if text[index] in {"'", '"'} else None
        if quote is not None:
            index += 1
            buffer: list[str] = []
            closed = False
            while index < length:
                char = text[index]
                if char == "\\" and index + 1 < length and text[index + 1] == quote:
                    buffer.append(quote)
                    index += 2
                    continue
                if char == quote:
                    closed = True
                    index += 1
                    break
                buffer.append(char)
                index += 1
            if closed:
                while index < length and not text[index].isspace():
                    buffer.append(text[index])
                    index += 1
                parsed.append("".join(buffer))
            else:
                parsed.append(quote + "".join(buffer))
            continue
        buffer = []
        while index < length and not text[index].isspace():
            buffer.append(text[index])
            index += 1
        parsed.append("".join(buffer))
    return parsed


def expand_prompt_template(template_body: str, arguments: str = "") -> str:
    """Expand $1/$2/$@/$ARGUMENTS/${1:-default} substitutions in template text."""
    raw_arguments = str(arguments or "").strip()
    parsed = parse_template_arguments(raw_arguments)

    def replacement(match: re.Match[str]) -> str:
        brace = match.group("brace")
        default = match.group("default")
        all_args = match.group("all")
        at_sign = match.group("at")
        number = match.group("number")
        if brace is not None:
            token = brace
        elif all_args is not None:
            token = "ARGUMENTS"
        elif at_sign is not None:
            token = "@"
        else:
            token = number or ""
        if token in {"ARGUMENTS", "@"}:
            value = " ".join(parsed)
        else:
            try:
                index = int(token)
            except ValueError:
                return match.group(0)
            value = parsed[index - 1] if 1 <= index <= len(parsed) else ""
        if value == "" and default is not None:
            return default
        return value

    return _ARG_PATTERN.sub(replacement, str(template_body))


class PromptTemplateRegistry:
    """Discovers project and global prompt templates; project overrides global."""

    def __init__(
        self,
        workspace: Path | str,
        *,
        project_dir: Path | str | None = None,
        user_dirs: Iterable[Path | str] | None = None,
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.project_dir = (
            Path(project_dir).expanduser().resolve()
            if project_dir is not None
            else self.workspace / ".pico" / "prompts"
        )
        if user_dirs is not None:
            user_root_list = [Path(directory).expanduser().resolve() for directory in user_dirs]
        else:
            user_root_list = []
            for config_dir in global_pico_config_dirs():
                candidate = (Path(config_dir) / "prompts").expanduser().resolve()
                if candidate not in user_root_list:
                    user_root_list.append(candidate)
        self.user_dirs: tuple[Path, ...] = tuple(user_root_list)
        roots: list[tuple[Path, str]] = [(self.project_dir, "project")]
        roots.extend((directory, "global") for directory in self.user_dirs)
        deduped: list[tuple[Path, str]] = []
        seen: set[Path] = set()
        for directory, source in roots:
            if directory in seen:
                continue
            seen.add(directory)
            deduped.append((directory, source))
        self._roots = tuple(deduped)
        self._templates: dict[str, PromptTemplate] = {}
        self._diagnostics: tuple[PromptTemplateDiagnostic, ...] = ()
        self._initialized = False

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def diagnostics(self) -> tuple[PromptTemplateDiagnostic, ...]:
        return self._diagnostics

    def _display_path(self, path: Path) -> str:
        resolved = path.resolve()
        try:
            return resolved.relative_to(self.workspace).as_posix()
        except ValueError:
            pass
        try:
            return "~/" + resolved.relative_to(Path.home().resolve()).as_posix()
        except (ValueError, OSError):
            return str(resolved)

    @staticmethod
    def _fingerprint(templates: dict[str, PromptTemplate]) -> tuple[tuple[str, str, str, str], ...]:
        return tuple(
            (item.name, item.description, item.argument_hint, item.body)
            for item in sorted(templates.values(), key=lambda value: value.name)
        )

    def refresh(self, *, force: bool = False) -> bool:
        diagnostics: list[PromptTemplateDiagnostic] = []
        selected: dict[str, PromptTemplate] = {}
        for root, source in self._roots:
            root_display = self._display_path(root)
            try:
                if not root.exists():
                    continue
                if root.is_symlink():
                    diagnostics.append(
                        PromptTemplateDiagnostic(root_display, "Prompt template root is a symbolic link; skipped.")
                    )
                    continue
                if not root.is_dir():
                    diagnostics.append(
                        PromptTemplateDiagnostic(root_display, "Prompt template root is not a directory; skipped.")
                    )
                    continue
                entries = sorted(root.iterdir(), key=lambda entry: entry.name.lower())
            except OSError as exc:
                diagnostics.append(
                    PromptTemplateDiagnostic(root_display, f"Could not read prompt template directory: {exc}")
                )
                continue
            for entry in entries:
                if entry.name.startswith("."):
                    continue
                if not entry.name.lower().endswith(".md"):
                    continue
                path_display = self._display_path(entry)
                if not entry.is_file():
                    if entry.is_symlink():
                        diagnostics.append(
                            PromptTemplateDiagnostic(path_display, "Prompt template is a symbolic link; skipped.")
                        )
                    continue
                name = entry.stem.strip().lower()
                if not PROMPT_NAME_RE.fullmatch(name):
                    diagnostics.append(
                        PromptTemplateDiagnostic(
                            path_display,
                            "Invalid prompt template filename; use letters, digits, '.', '_' or '-'.",
                        )
                    )
                    continue
                try:
                    fields, issues = _parse_template_file(entry)
                except Exception as exc:  # parser bugs must never break discovery
                    fields, issues = None, [f"Could not parse prompt template: {exc}"]
                if fields is None:
                    for issue in issues:
                        diagnostics.append(PromptTemplateDiagnostic(path_display, issue))
                    continue
                for issue in issues:
                    diagnostics.append(
                        PromptTemplateDiagnostic(path_display, f"Warning: {issue}")
                    )
                template = PromptTemplate(
                    name=name,
                    description=fields["description"],
                    argument_hint=fields["argument_hint"],
                    path=entry,
                    directory=entry.parent,
                    source=source,
                    display_path=path_display,
                    body=fields["body"],
                )
                existing = selected.get(name)
                if existing is not None:
                    diagnostics.append(
                        PromptTemplateDiagnostic(
                            path_display,
                            f"Duplicate prompt template name {name!r}; keeping {existing.display_path} "
                            "and ignoring this one.",
                        )
                    )
                    continue
                selected[name] = template
        old_fingerprint = self._fingerprint(self._templates)
        new_fingerprint = self._fingerprint(selected)
        diagnostics_tuple = tuple(diagnostics)
        changed = (
            not self._initialized
            or new_fingerprint != old_fingerprint
            or diagnostics_tuple != self._diagnostics
        )
        self._templates = selected
        self._diagnostics = diagnostics_tuple
        self._initialized = True
        return changed

    def all_templates(self) -> tuple[PromptTemplate, ...]:
        return tuple(sorted(self._templates.values(), key=lambda item: item.name))

    def get(self, name: str) -> PromptTemplate | None:
        if not isinstance(name, str) or not name.strip():
            return None
        if not self._initialized:
            self.refresh()
        return self._templates.get(name.strip().lstrip("/").lower())

    def resolve(self, name: str) -> PromptTemplate:
        template = self.get(name)
        if template is None:
            available = ", ".join(item.name for item in self.all_templates()) or "(none)"
            raise LookupError(f"Unknown prompt template {name!r}. Available: {available}.")
        return template


__all__ = [
    "MAX_TEMPLATE_BYTES",
    "PromptTemplate",
    "PromptTemplateDiagnostic",
    "PromptTemplateRegistry",
    "expand_prompt_template",
    "parse_template_arguments",
]
