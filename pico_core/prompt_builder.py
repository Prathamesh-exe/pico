"""Structured, versioned system prompt sections and section diffing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Literal, Mapping, Sequence

STANDARD_SECTIONS: tuple[str, ...] = (
    "preamble",
    "tools",
    "rules",
    "project_context",
    "skills",
    "model",
    "cwd",
    "addendum",
)


@dataclass(frozen=True)
class PromptSection:
    """One named system-prompt section."""

    name: str
    content: str = ""


@dataclass(frozen=True)
class PromptSectionChange:
    """One explicit section difference."""

    name: str
    status: Literal["added", "removed", "modified", "unchanged"]
    previous: str | None = None
    current: str | None = None


@dataclass(frozen=True)
class PromptDiff:
    """Explicit diff between two ordered prompt-section lists."""

    changes: tuple[PromptSectionChange, ...] = ()

    @property
    def added(self) -> dict[str, str]:
        return {
            change.name: change.current or ""
            for change in self.changes
            if change.status == "added"
        }

    @property
    def removed(self) -> list[str]:
        return [change.name for change in self.changes if change.status == "removed"]

    @property
    def modified(self) -> dict[str, tuple[str, str]]:
        return {
            change.name: (change.previous or "", change.current or "")
            for change in self.changes
            if change.status == "modified"
        }

    @property
    def unchanged(self) -> list[str]:
        return [change.name for change in self.changes if change.status == "unchanged"]

    @property
    def has_changes(self) -> bool:
        return any(change.status != "unchanged" for change in self.changes)

    def changed_sections(self) -> dict[str, str | None]:
        """Return the persisted update payload: changed content or None removal."""
        updates: dict[str, str | None] = {}
        for change in self.changes:
            if change.status == "added" or change.status == "modified":
                updates[change.name] = change.current or ""
            elif change.status == "removed":
                updates[change.name] = None
        return updates


def _coerce_sections(
    sections: Iterable[PromptSection] | Mapping[str, str] | "PromptBuilder",
) -> list[PromptSection]:
    if isinstance(sections, PromptBuilder):
        return sections.build_system_prompt_sections()
    if isinstance(sections, Mapping):
        return [PromptSection(str(name), str(content)) for name, content in sections.items()]
    result: list[PromptSection] = []
    for section in sections:
        if isinstance(section, PromptSection):
            result.append(section)
        elif isinstance(section, Mapping):
            result.append(PromptSection(str(section["name"]), str(section.get("content", ""))))
        else:
            raise TypeError("Prompt sections must be PromptSection objects or mappings.")
    return result


class PromptBuilder:
    """Maintains ordered, independently editable prompt sections."""

    def __init__(
        self,
        sections: Iterable[PromptSection] | Mapping[str, str] | None = None,
    ) -> None:
        self._sections: list[PromptSection] = []
        if sections is not None:
            for section in _coerce_sections(sections):
                self.add_section(section)

    def add_section(
        self, section: PromptSection | str, content: str | None = None
    ) -> PromptSection:
        if isinstance(section, PromptSection):
            prompt_section = section
        else:
            prompt_section = PromptSection(str(section), "" if content is None else str(content))
        if not prompt_section.name.strip():
            raise ValueError("Prompt section name must be non-empty.")
        if self.get_section(prompt_section.name) is not None:
            raise ValueError(f"Prompt section already exists: {prompt_section.name!r}")
        self._sections.append(prompt_section)
        return prompt_section

    def remove_section(self, name: str) -> PromptSection:
        for index, section in enumerate(self._sections):
            if section.name == name:
                return self._sections.pop(index)
        raise KeyError(f"Prompt section not found: {name!r}")

    def update_section(self, name: str, content: str) -> PromptSection:
        for index, section in enumerate(self._sections):
            if section.name == name:
                updated = PromptSection(name, str(content))
                self._sections[index] = updated
                return updated
        raise KeyError(f"Prompt section not found: {name!r}")

    def get_section(self, name: str) -> PromptSection | None:
        for section in self._sections:
            if section.name == name:
                return section
        return None

    def has_section(self, name: str) -> bool:
        return self.get_section(name) is not None

    def section_names(self) -> list[str]:
        return [section.name for section in self._sections]

    def build_system_prompt_sections(self) -> list[PromptSection]:
        return list(self._sections)

    def section_dict(self) -> dict[str, str]:
        return {section.name: section.content for section in self._sections}

    def render_system_prompt(self) -> str:
        return render_system_prompt(self._sections)

    def __len__(self) -> int:
        return len(self._sections)


def render_system_prompt(
    sections: Iterable[PromptSection] | Mapping[str, str] | PromptBuilder,
) -> str:
    """Render sections in order with explicit boundaries; empty sections are skipped."""
    rendered: list[str] = []
    for section in _coerce_sections(sections):
        content = section.content.strip()
        if not content:
            continue
        rendered.append(
            f"<!-- section:{section.name} -->\n{content}\n<!-- /section:{section.name} -->"
        )
    return "\n\n".join(rendered)


def diff_system_prompt_sections(
    previous: Iterable[PromptSection] | Mapping[str, str] | PromptBuilder,
    current: Iterable[PromptSection] | Mapping[str, str] | PromptBuilder,
) -> PromptDiff:
    """Compare previous and current prompt sections explicitly."""
    previous_list = _coerce_sections(previous)
    current_list = _coerce_sections(current)
    previous_map = {section.name: section.content for section in previous_list}
    current_map = {section.name: section.content for section in current_list}

    changes: list[PromptSectionChange] = []
    seen: set[str] = set()
    for section in current_list:
        seen.add(section.name)
        before = previous_map.get(section.name)
        if before is None:
            changes.append(
                PromptSectionChange(section.name, "added", None, section.content)
            )
        elif before != section.content:
            changes.append(
                PromptSectionChange(
                    section.name, "modified", before, section.content
                )
            )
        else:
            changes.append(
                PromptSectionChange(
                    section.name, "unchanged", before, section.content
                )
            )
    for section in previous_list:
        if section.name in seen:
            continue
        changes.append(
            PromptSectionChange(section.name, "removed", section.content, None)
        )
    return PromptDiff(tuple(changes))
