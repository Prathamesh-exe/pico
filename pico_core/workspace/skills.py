"""Lightweight Markdown skills: discovery, metadata caching, and on-demand loading."""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ..errors import SkillError
from .codebase import global_pico_config_dirs

SKILL_FILENAME = "SKILL.md"
MAX_SKILL_SCAN_DEPTH = 8
_SKIPPED_SKILL_DIRS = frozenset({"node_modules"})
MAX_FRONTMATTER_BYTES = 8192
MAX_FRONTMATTER_LINES = 200
MAX_SKILL_BYTES = 1_000_000
SKILL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_KNOWN_FIELDS = frozenset({"name", "description", "disable-model-invocation"})
_TRUE_VALUES = frozenset({"true", "yes", "on", "1"})
_FALSE_VALUES = frozenset({"false", "no", "off", "0"})
_SKILL_BOUNDARY_RE = re.compile(r"<\s*(/?)\s*skill\b([^>]*)>", re.IGNORECASE)


@dataclass(frozen=True)
class SkillMetadata:
    """Validated metadata parsed from SKILL.md frontmatter."""

    name: str
    description: str
    disable_model_invocation: bool = False


@dataclass(frozen=True)
class Skill:
    """One discovered skill with absolute paths and a compact display path."""

    name: str
    description: str
    path: Path
    directory: Path
    source: str  # project | user | extra
    display_path: str
    model_invocable: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "path": str(self.path),
            "displayPath": self.display_path,
            "directory": str(self.directory),
            "source": self.source,
            "disableModelInvocation": not self.model_invocable,
        }


@dataclass(frozen=True)
class SkillDiagnostic:
    """Non-fatal skill discovery/parse diagnostic."""

    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "message": self.message}


class SkillParser:
    """Parses only SKILL.md frontmatter; never reads the Markdown body."""

    @staticmethod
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

    @classmethod
    def parse_file(cls, path: Path) -> tuple[SkillMetadata | None, list[str]]:
        """Return (metadata, issues). Issues are warnings when metadata is valid."""
        issues: list[str] = []
        try:
            if path.is_symlink():
                return None, ["SKILL.md is a symbolic link; refusing to read it."]
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                first = handle.readline()
                if not first:
                    return None, ["SKILL.md is empty; missing YAML frontmatter."]
                if first.strip() != "---":
                    return None, ["SKILL.md must start with YAML frontmatter delimited by '---'."]
                lines: list[str] = []
                total_bytes = len(first.encode("utf-8"))
                closed = False
                while True:
                    raw = handle.readline()
                    if raw == "":
                        break
                    total_bytes += len(raw.encode("utf-8", errors="replace"))
                    if total_bytes > MAX_FRONTMATTER_BYTES or len(lines) >= MAX_FRONTMATTER_LINES:
                        return None, [
                            f"YAML frontmatter exceeds {MAX_FRONTMATTER_BYTES} bytes or "
                            f"{MAX_FRONTMATTER_LINES} lines."
                        ]
                    if raw.strip() == "---":
                        closed = True
                        break
                    lines.append(raw.rstrip("\r\n"))
                if not closed:
                    return None, ["Missing closing '---' for YAML frontmatter."]
        except (OSError, UnicodeDecodeError) as exc:
            return None, [f"Could not read SKILL.md frontmatter: {exc}"]

        raw_fields: dict[str, str] = {}
        errors: list[str] = []
        for line_number, raw_line in enumerate(lines, 1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" not in line:
                errors.append(
                    f"Malformed frontmatter line {line_number}: expected 'key: value'."
                )
                continue
            key, raw_value = line.split(":", 1)
            key = key.strip()
            if not key or any(char.isspace() for char in key):
                errors.append(f"Malformed frontmatter key on line {line_number}.")
                continue
            if key not in _KNOWN_FIELDS:
                issues.append(f"Unsupported frontmatter field {key!r} ignored.")
                continue
            if key in raw_fields:
                errors.append(f"Duplicate frontmatter field {key!r}.")
                continue
            raw_fields[key] = raw_value.strip()

        name = cls._unquote(raw_fields.get("name", ""))
        if not name:
            errors.append("Frontmatter field 'name' is required and must be non-empty.")
        elif not SKILL_NAME_RE.fullmatch(name):
            errors.append(
                "Invalid skill name: use 1-64 characters from letters, digits, '.', '_' or '-', "
                "starting with a letter or digit."
            )

        description = cls._unquote(raw_fields.get("description", ""))
        description = " ".join(description.split())
        if not description:
            errors.append("Frontmatter field 'description' is required and must be non-empty.")

        disable_model_invocation = False
        raw_disable = raw_fields.get("disable-model-invocation")
        if raw_disable is not None and raw_disable != "":
            lowered = cls._unquote(raw_disable).strip().lower()
            if lowered in _TRUE_VALUES:
                disable_model_invocation = True
            elif lowered in _FALSE_VALUES:
                disable_model_invocation = False
            else:
                errors.append(
                    "Frontmatter field 'disable-model-invocation' must be true or false."
                )

        if errors:
            return None, [*errors, *issues]
        return (
            SkillMetadata(
                name=name,
                description=description,
                disable_model_invocation=disable_model_invocation,
            ),
            issues,
        )


class SkillRegistry:
    """Discovers skill directories and caches parsed metadata by file signature."""

    def __init__(
        self,
        workspace: Path | str,
        *,
        project_dir: Path | str | None = None,
        user_dir: Path | str | None = None,
        extra_dirs: Iterable[Path | str] = (),
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.project_dir = (
            Path(project_dir).expanduser().resolve()
            if project_dir is not None
            else self.workspace / ".pico" / "skills"
        )
        if user_dir is not None:
            user_root_list = [Path(user_dir).expanduser().resolve()]
        else:
            user_root_list = []
            candidates = [
                *(directory / "skills" for directory in global_pico_config_dirs()),
                Path.home() / ".pico" / "skills",
            ]
            for candidate in candidates:
                try:
                    resolved = candidate.expanduser().resolve()
                except OSError:
                    resolved = candidate.expanduser()
                if resolved not in user_root_list:
                    user_root_list.append(resolved)
        self.user_dir = user_root_list[0]
        self._user_roots: tuple[Path, ...] = tuple(user_root_list)
        self.extra_dirs: tuple[Path, ...] = tuple(
            Path(directory).expanduser().resolve() for directory in extra_dirs
        )
        root_entries: list[tuple[Path, str]] = [(self.project_dir, "project")]
        root_entries.extend((directory, "user") for directory in self._user_roots)
        root_entries.extend((directory, "extra") for directory in self.extra_dirs)
        deduped_roots: list[tuple[Path, str]] = []
        seen_roots: set[Path] = set()
        for directory, source in root_entries:
            if directory in seen_roots:
                continue
            seen_roots.add(directory)
            deduped_roots.append((directory, source))
        self._roots = tuple(deduped_roots)
        self._skills: dict[str, Skill] = {}
        self._cache: dict[str, tuple[tuple[int, int], tuple[SkillMetadata | None, tuple[str, ...]]]] = {}
        self._diagnostics: tuple[SkillDiagnostic, ...] = ()
        self._initialized = False
        self.last_parsed_count = 0

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def diagnostics(self) -> tuple[SkillDiagnostic, ...]:
        return self._diagnostics

    @property
    def parsed_count(self) -> int:
        """Number of SKILL.md frontmatters parsed during the last refresh."""
        return self.last_parsed_count

    def _display_path(self, path: Path) -> str:
        # Keep the discovered lexical path so diagnostics for rejected symlinks
        # report the workspace entry instead of the link target.
        absolute = path.expanduser().absolute()
        try:
            return absolute.relative_to(self.workspace).as_posix()
        except ValueError:
            pass
        try:
            home = Path.home().absolute()
            return "~/" + absolute.relative_to(home).as_posix()
        except (ValueError, OSError):
            return str(absolute)

    @staticmethod
    def _fingerprint(skills: dict[str, Skill]) -> tuple[tuple[str, str, str, bool], ...]:
        return tuple(
            (skill.name, skill.description, str(skill.path), skill.model_invocable)
            for skill in sorted(skills.values(), key=lambda item: item.name.lower())
        )

    def _discover_candidate_dirs(
        self, root: Path, diagnostics: list[SkillDiagnostic]
    ) -> list[Path]:
        """Walk a skill root deterministically, supporting nested skill folders."""
        candidates: list[Path] = []
        try:
            root_resolved = root.resolve()
        except OSError as exc:
            diagnostics.append(
                SkillDiagnostic(self._display_path(root), f"Could not resolve skill directory: {exc}")
            )
            return candidates

        def walk(directory: Path, depth: int) -> bool:
            try:
                entries = sorted(directory.iterdir(), key=lambda entry: entry.name.lower())
            except OSError as exc:
                diagnostics.append(
                    SkillDiagnostic(
                        self._display_path(directory),
                        f"Could not read skill directory: {exc}",
                    )
                )
                return False
            found = False
            for entry in entries:
                if entry.name.startswith(".") or entry.name in _SKIPPED_SKILL_DIRS:
                    continue
                display = self._display_path(entry)
                try:
                    if entry.is_symlink():
                        diagnostics.append(
                            SkillDiagnostic(display, "Skill directory is a symbolic link; skipped.")
                        )
                        continue
                    if not entry.is_dir():
                        continue
                    resolved_entry = entry.resolve()
                    resolved_entry.relative_to(root_resolved)
                except ValueError:
                    diagnostics.append(
                        SkillDiagnostic(display, "Skill directory escapes its skill root; skipped.")
                    )
                    continue
                except OSError as exc:
                    diagnostics.append(
                        SkillDiagnostic(display, f"Could not inspect skill directory: {exc}")
                    )
                    continue
                skill_path = entry / SKILL_FILENAME
                if skill_path.exists() or skill_path.is_symlink():
                    candidates.append(entry)
                    found = True
                    continue
                if depth + 1 >= MAX_SKILL_SCAN_DEPTH:
                    continue
                if walk(entry, depth + 1):
                    found = True
                else:
                    diagnostics.append(
                        SkillDiagnostic(
                            self._display_path(skill_path),
                            "Missing SKILL.md in skill directory.",
                        )
                    )
            return found

        walk(root, 0)
        return candidates

    def refresh(self, *, force: bool = False) -> bool:
        """Rescan skill roots; return True only when available skill metadata changed."""
        parsed_count = 0
        diagnostics: list[SkillDiagnostic] = []
        selected: dict[str, Skill] = {}
        seen_cache_keys: set[str] = set()

        for root, source in self._roots:
            root_display = self._display_path(root)
            try:
                if not root.exists():
                    continue
                if root.is_symlink():
                    diagnostics.append(
                        SkillDiagnostic(root_display, "Skill root is a symbolic link; skipped.")
                    )
                    continue
                if not root.is_dir():
                    diagnostics.append(
                        SkillDiagnostic(root_display, "Skill root is not a directory; skipped.")
                    )
                    continue
            except OSError as exc:
                diagnostics.append(
                    SkillDiagnostic(root_display, f"Could not read skill directory: {exc}")
                )
                continue

            root_resolved = root.resolve()
            for entry in self._discover_candidate_dirs(root, diagnostics):
                entry_display = self._display_path(entry)
                try:
                    resolved_entry = entry.resolve()
                    resolved_entry.relative_to(root_resolved)
                except ValueError:
                    diagnostics.append(
                        SkillDiagnostic(entry_display, "Skill directory escapes its skill root; skipped.")
                    )
                    continue
                except OSError as exc:
                    diagnostics.append(
                        SkillDiagnostic(entry_display, f"Could not inspect skill directory: {exc}")
                    )
                    continue

                skill_path = entry / SKILL_FILENAME
                path_display = self._display_path(skill_path)
                try:
                    if not skill_path.exists():
                        diagnostics.append(
                            SkillDiagnostic(path_display, "Missing SKILL.md in skill directory.")
                        )
                        continue
                    if skill_path.is_symlink() or not skill_path.is_file():
                        diagnostics.append(
                            SkillDiagnostic(
                                path_display,
                                "SKILL.md is a symbolic link or not a regular file; skipped.",
                            )
                        )
                        continue
                    info = skill_path.stat()
                    signature = (int(info.st_mtime_ns), int(info.st_size))
                    resolved_skill = skill_path.resolve()
                    resolved_skill.relative_to(resolved_entry)
                except (OSError, ValueError) as exc:
                    diagnostics.append(
                        SkillDiagnostic(path_display, f"Could not inspect SKILL.md safely: {exc}")
                    )
                    continue

                cache_key = str(skill_path)
                seen_cache_keys.add(cache_key)
                cached = self._cache.get(cache_key)
                if not force and cached is not None and cached[0] == signature:
                    metadata, issues = cached[1]
                else:
                    parsed_count += 1
                    try:
                        metadata, issue_list = SkillParser.parse_file(skill_path)
                    except Exception as exc:  # parser bugs must never break discovery
                        metadata, issue_list = None, [f"Could not parse SKILL.md: {exc}"]
                    issues = tuple(issue_list)
                    self._cache[cache_key] = (signature, (metadata, issues))
                if metadata is None:
                    for issue in issues:
                        diagnostics.append(SkillDiagnostic(path_display, issue))
                    continue
                for issue in issues:
                    diagnostics.append(SkillDiagnostic(path_display, f"Warning: {issue}"))
                skill = Skill(
                    name=metadata.name,
                    description=metadata.description,
                    path=skill_path,
                    directory=entry,
                    source=source,
                    display_path=path_display,
                    model_invocable=not metadata.disable_model_invocation,
                )
                existing = selected.get(metadata.name)
                if existing is not None:
                    diagnostics.append(
                        SkillDiagnostic(
                            path_display,
                            f"Duplicate skill name {metadata.name!r}; keeping {existing.display_path} "
                            "and ignoring this one.",
                        )
                    )
                    continue
                selected[metadata.name] = skill

        new_fingerprint = self._fingerprint(selected)
        diagnostics_tuple = tuple(diagnostics)
        changed = (
            not self._initialized
            or new_fingerprint != self._fingerprint(self._skills)
            or diagnostics_tuple != self._diagnostics
        )
        self._skills = selected
        self._cache = {
            key: value for key, value in self._cache.items() if key in seen_cache_keys
        }
        self._diagnostics = diagnostics_tuple
        self._initialized = True
        self.last_parsed_count = parsed_count
        return changed

    def all_skills(self) -> tuple[Skill, ...]:
        return tuple(sorted(self._skills.values(), key=lambda skill: skill.name.lower()))

    def model_visible_skills(self) -> tuple[Skill, ...]:
        return tuple(skill for skill in self.all_skills() if skill.model_invocable)

    def read_roots(self) -> tuple[Path, ...]:
        """Registered skill directories allowed for read-only resource access."""
        roots: list[Path] = []
        seen: set[Path] = set()
        for skill in self.all_skills():
            try:
                resolved = skill.directory.resolve()
            except OSError:
                continue
            if resolved not in seen:
                seen.add(resolved)
                roots.append(resolved)
        return tuple(roots)

    def resolve(self, name: str) -> Skill:
        if not isinstance(name, str) or not name.strip():
            raise SkillError("Skill name must be a non-empty string.")
        name = name.strip()
        if not self._initialized:
            self.refresh()
        skill = self._skills.get(name)
        if skill is not None:
            return skill
        available = ", ".join(skill.name for skill in self.all_skills()) or "(none)"
        message = f"Unknown skill {name!r}. Available skills: {available}."
        if self._diagnostics:
            message += (
                f" {len(self._diagnostics)} skill diagnostic(s) were recorded while discovering skills."
            )
        raise SkillError(message)

    def load_instructions(self, name: str) -> str:
        """Read the complete SKILL.md for one resolved skill on demand."""
        skill = self.resolve(name)
        try:
            if skill.path.is_symlink():
                raise SkillError(f"Skill file {skill.display_path} is a symbolic link; refusing to read it.")
            resolved = skill.path.resolve()
            resolved.relative_to(skill.directory.resolve())
            data = skill.path.read_bytes()
        except SkillError:
            raise
        except (OSError, ValueError) as exc:
            raise SkillError(f"Could not read skill file {skill.display_path}: {exc}") from exc
        if len(data) > MAX_SKILL_BYTES:
            raise SkillError(
                f"Skill file {skill.display_path} is too large to load safely "
                f"({len(data)} bytes > {MAX_SKILL_BYTES})."
            )
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise SkillError(f"Skill file {skill.display_path} is not valid UTF-8 text.") from exc
        return text.replace("\r\n", "\n").replace("\r", "\n")

    def resolve_resource(self, name: str, relative_path: str) -> Path:
        """Resolve a skill resource path, confining it to that skill's directory."""
        skill = self.resolve(name)
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise SkillError("Skill resource path must be a non-empty string.")
        raw = Path(relative_path).expanduser()
        if raw.is_absolute():
            raise SkillError("Skill resource path must be relative to the skill directory.")
        root = skill.directory.resolve()
        try:
            resolved = (skill.directory / raw).resolve()
            resolved.relative_to(root)
        except (OSError, ValueError) as exc:
            raise SkillError(
                f"Skill resource path escapes skill directory {skill.display_path}: {relative_path!r}"
            ) from exc
        if resolved == root:
            raise SkillError("Skill resource path must point to a file inside the skill directory.")
        if resolved.is_dir():
            raise SkillError(
                f"Skill resource is a directory, not a file: {relative_path!r} in skill {skill.name!r}."
            )
        if not resolved.is_file():
            raise SkillError(f"Skill resource not found: {relative_path!r} in skill {skill.name!r}.")
        return resolved

    def read_resource(self, name: str, relative_path: str) -> str:
        """Read a supporting skill resource as UTF-8 text on demand."""
        target = self.resolve_resource(name, relative_path)
        try:
            if target.is_dir():
                raise SkillError(f"Skill resource is a directory: {relative_path!r}")
            data = target.read_bytes()
        except OSError as exc:
            raise SkillError(f"Could not read skill resource {relative_path!r}: {exc}") from exc
        if len(data) > MAX_SKILL_BYTES:
            raise SkillError(
                f"Skill resource {relative_path!r} is too large to read safely ({len(data)} bytes)."
            )
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise SkillError(f"Skill resource {relative_path!r} is not valid UTF-8 text.") from exc
        return text.replace("\r\n", "\n").replace("\r", "\n")


def _neutralize_skill_boundary(text: str) -> str:
    return _SKILL_BOUNDARY_RE.sub(
        lambda match: f"&lt;{match.group(1)}skill{html.escape(match.group(2), quote=True)}&gt;",
        text,
    )


def _display_skill_directory(skill: Skill) -> str:
    display = skill.display_path.replace("\\", "/").rstrip("/")
    return display.rsplit("/", 1)[0] if "/" in display else "."


def format_skill_invocation(skill: Skill, instructions: str, arguments: str = "") -> str:
    """Compose the user-level prompt used by explicit /skill:<name> invocation."""
    source = html.escape(skill.display_path, quote=True)
    body = _neutralize_skill_boundary(str(instructions).rstrip())
    directory = _display_skill_directory(skill)
    request = arguments.strip() or "Apply this skill's instructions to the current task."
    return (
        f'<skill name="{html.escape(skill.name, quote=True)}" source="{source}">\n'
        f"{body}\n"
        "</skill>\n\n"
        f"The user explicitly invoked the `{skill.name}` skill with /skill:{skill.name}. "
        "Follow the skill instructions above. Read supporting files from the skill directory only "
        f"when needed. Resolve relative paths against the skill directory `{directory}` "
        f"(for example `{directory}/references/checklist.md`); never execute referenced scripts "
        "merely because they are mentioned.\n\n"
        "User request:\n"
        f"{request}"
    )


__all__ = [
    "MAX_FRONTMATTER_BYTES",
    "MAX_SKILL_BYTES",
    "SKILL_FILENAME",
    "Skill",
    "SkillDiagnostic",
    "SkillError",
    "SkillMetadata",
    "SkillParser",
    "SkillRegistry",
    "format_skill_invocation",
]
