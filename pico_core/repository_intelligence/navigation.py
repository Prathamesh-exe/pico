"""Per-task exploration state for progressive repository navigation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

_MAX_EXPLORED_FILES = 120
_MAX_EXPLORED_DIRS = 80
_MAX_SEARCHES = 40
_MAX_MODULES = 60
_MAX_REFERENCES = 120


@dataclass
class ExplorationState:
    """Tracks what the agent has inspected during the current task.

    This state is cheap, ephemeral runtime metadata. It is never persisted to
    sessions or generated repository documents; the next request uses it to
    show what is already explored and which discovered references remain.
    """

    task: str = ""
    explored_files: list[str] = field(default_factory=list)
    explored_directories: list[str] = field(default_factory=list)
    searches: list[dict[str, Any]] = field(default_factory=list)
    visited_modules: list[str] = field(default_factory=list)
    discovered_references: list[str] = field(default_factory=list)

    @property
    def active(self) -> bool:
        return bool(
            self.explored_files
            or self.explored_directories
            or self.searches
            or self.visited_modules
            or self.discovered_references
        )

    def reset(self, task: str = "") -> None:
        self.task = (task or "").strip()
        self.explored_files.clear()
        self.explored_directories.clear()
        self.searches.clear()
        self.visited_modules.clear()
        self.discovered_references.clear()

    @staticmethod
    def _append_unique(items: list[str], value: str, limit: int) -> None:
        if not value or value in items:
            return
        items.append(value)
        if len(items) > limit:
            del items[: len(items) - limit]

    def record_file(self, path: str) -> None:
        self._append_unique(self.explored_files, path, _MAX_EXPLORED_FILES)

    def record_directory(self, path: str) -> None:
        self._append_unique(self.explored_directories, path, _MAX_EXPLORED_DIRS)

    def record_module(self, module_id: str) -> None:
        self._append_unique(self.visited_modules, module_id, _MAX_MODULES)

    def record_reference(self, target: str) -> None:
        self._append_unique(self.discovered_references, target, _MAX_REFERENCES)

    def record_search(
        self,
        *,
        tool: str,
        path: str,
        pattern: str,
        include: str | None = None,
    ) -> None:
        for item in self.searches:
            if (
                item.get("tool") == tool
                and item.get("path") == path
                and item.get("pattern") == pattern
                and item.get("include") == include
            ):
                item["count"] = int(item.get("count", 1)) + 1
                return
        self.searches.append(
            {
                "tool": tool,
                "path": path,
                "pattern": pattern[:160],
                "include": include,
                "count": 1,
            }
        )
        if len(self.searches) > _MAX_SEARCHES:
            del self.searches[: len(self.searches) - _MAX_SEARCHES]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "exploredFiles": list(self.explored_files),
            "exploredDirectories": list(self.explored_directories),
            "searches": [dict(item) for item in self.searches],
            "visitedModules": list(self.visited_modules),
            "discoveredReferences": list(self.discovered_references),
        }


__all__ = ["ExplorationState"]
