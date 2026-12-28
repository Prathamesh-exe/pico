"""Cheap structural freshness checks for generated module documentation."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Sequence

from .models import FreshnessReport, ModuleRecord, RepositoryIndex


def _stat_file(path: Path) -> tuple[int, int] | None:
    try:
        info = os.stat(path, follow_symlinks=False)
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return int(info.st_size), int(info.st_mtime_ns)


class FreshnessDetector:
    """Compares a small file-signature index with current file metadata.

    It never opens or hashes source files. Changed, added, or removed files are
    mapped back to already-known modules with path-prefix matching.
    """

    def __init__(self, workspace: Path | str) -> None:
        self.workspace = Path(workspace).expanduser().resolve()

    @staticmethod
    def _module_for_added(file_rel: str, modules: Sequence[ModuleRecord]) -> str | None:
        candidates: list[ModuleRecord] = []
        for module in modules:
            if module.path == ".":
                if "/" not in file_rel:
                    candidates.append(module)
            elif file_rel.startswith(module.path + "/"):
                candidates.append(module)
        if not candidates:
            return None
        return max(candidates, key=lambda module: len(module.path)).id

    def check(
        self,
        index: RepositoryIndex,
        files: Sequence[str],
    ) -> FreshnessReport:
        """Compare indexed signatures against a filtered current file list."""
        current_files = sorted(set(str(rel) for rel in files), key=str.lower)
        current_set = set(current_files)
        old_files = index.files
        modules = list(index.modules)

        stale: dict[str, list[str]] = {}
        changed: list[str] = []
        added: list[str] = []
        removed: list[str] = []
        new_files: list[str] = []

        def mark(module_id: str, rel: str) -> None:
            stale.setdefault(module_id, [])
            if rel not in stale[module_id]:
                stale[module_id].append(rel)

        for rel in current_files:
            old_signature = old_files.get(rel)
            if old_signature is None:
                added.append(rel)
                module_id = self._module_for_added(rel, modules)
                if module_id is None:
                    new_files.append(rel)
                else:
                    mark(module_id, rel)
                continue
            current_signature = _stat_file(self.workspace / rel)
            if current_signature is None:
                # A listed file that vanished or became non-regular is structural change.
                changed.append(rel)
                mark(old_signature.module_id, rel)
            elif (
                current_signature[0] != old_signature.size
                or current_signature[1] != old_signature.mtime_ns
            ):
                changed.append(rel)
                mark(old_signature.module_id, rel)

        for rel, old_signature in old_files.items():
            if rel not in current_set:
                removed.append(rel)
                mark(old_signature.module_id, rel)

        for module in modules:
            if any(signature.module_id == module.id for signature in old_files.values()):
                continue
            stale.setdefault(module.id, [])

        # A documented reference that no longer exists makes its owning module
        # documentation stale too, so selective refresh updates Related locations.
        current_dirs: set[str] = set()
        for rel in current_files:
            parts = rel.split("/")
            for index in range(1, len(parts)):
                current_dirs.add("/".join(parts[:index]))
        module_ids = {module.id for module in modules}
        for module in modules:
            for ref in module.references:
                if not ref or ref in {module.id, module.path}:
                    continue
                if ref in module_ids:
                    target_exists = any(
                        rel in current_set
                        for rel, signature in old_files.items()
                        if signature.module_id == ref
                    )
                else:
                    target_exists = ref in current_set or ref in current_dirs
                if not target_exists:
                    mark(module.id, ref)

        for values in stale.values():
            values.sort(key=str.lower)
        # Empty stale entries can come from removed modules; retain them so refresh
        # can drop the module.
        return FreshnessReport(
            stale_modules={key: stale[key] for key in sorted(stale)},
            changed_files=sorted(changed, key=str.lower),
            added_files=sorted(added, key=str.lower),
            removed_files=sorted(removed, key=str.lower),
            new_files=sorted(new_files, key=str.lower),
            needs_remap=bool(new_files),
        )


__all__ = ["FreshnessDetector"]
