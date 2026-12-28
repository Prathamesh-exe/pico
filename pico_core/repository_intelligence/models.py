"""Data models for filesystem-based repository intelligence."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

REPO_INTEL_SCHEMA_VERSION = 1
REPO_INTEL_GENERATOR = "pico-repository-intelligence"
REPO_DIR_NAME = ".pico"
ROUTER_FILENAME = "PICO-ROUTER.md"
INDEX_FILENAME = "index.json"
MODULES_DIRNAME = "modules"
GENERATED_MARKER = (
    "<!-- pico-repository-intelligence: generated file; manual edits may be overwritten -->"
)


class RepositoryIntelligenceError(RuntimeError):
    """Base error for repository intelligence operations."""


class IndexValidationError(RepositoryIntelligenceError):
    """Raised when `.pico/index.json` is malformed or unsafe."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def safe_repo_relative(path: str, *, prefix: str = REPO_DIR_NAME + "/") -> str:
    """Validate a POSIX path that must stay inside a `.pico`-relative subtree."""
    if not isinstance(path, str) or not path.strip():
        raise IndexValidationError("Path must be a non-empty string.")
    normalized = path.replace("\\", "/").strip()
    if normalized.startswith("/") or (len(normalized) > 1 and normalized[1] == ":"):
        raise IndexValidationError(f"Absolute paths are not allowed: {path!r}")
    parts = PurePosixPath(normalized).parts
    if any(part in {"..", ""} for part in parts) or "." in parts:
        raise IndexValidationError(f"Unsafe relative path: {path!r}")
    if not (normalized + "/").startswith(prefix.rstrip("/") + "/"):
        raise IndexValidationError(f"Path must stay under {prefix!r}: {path!r}")
    return normalized


def _normalize_project_file(path: str) -> str:
    if not isinstance(path, str) or not path.strip():
        raise IndexValidationError("Indexed file path must be a non-empty string.")
    normalized = path.replace("\\", "/").strip()
    if normalized.startswith("/") or (len(normalized) > 1 and normalized[1] == ":"):
        raise IndexValidationError(f"Indexed file path must be relative: {path!r}")
    parts = PurePosixPath(normalized).parts
    if any(part in {"..", ""} for part in parts) or "." in parts:
        raise IndexValidationError(f"Indexed file path is unsafe: {path!r}")
    if parts and parts[0] == REPO_DIR_NAME:
        raise IndexValidationError("Generated `.pico/` files must not be indexed as source.")
    return normalized


@dataclass
class RepositoryScan:
    """Filesystem and Git snapshot used for mapping."""

    root: Path
    files: list[str] = field(default_factory=list)
    directories: list[str] = field(default_factory=list)
    is_git: bool = False
    git_root: str | None = None
    git_branch: str | None = None
    git_head: str | None = None
    git_dirty: bool = False
    git_changed_count: int = 0
    warnings: list[str] = field(default_factory=list)

    def git_dict(self) -> dict[str, Any]:
        return {
            "isGit": self.is_git,
            "root": self.git_root,
            "branch": self.git_branch,
            "head": self.git_head,
            "dirty": self.git_dirty,
            "changedCount": self.git_changed_count,
        }


def _normalize_reference_entry(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise IndexValidationError("Module reference must be a non-empty string.")
    normalized = value.replace("\\", "/").strip()
    if normalized.startswith("/") or (len(normalized) > 1 and normalized[1] == ":"):
        raise IndexValidationError(f"Module reference must be relative: {value!r}")
    parts = PurePosixPath(normalized).parts
    if any(part in {"", ".", ".."} for part in parts):
        raise IndexValidationError(f"Module reference is unsafe: {value!r}")
    return "/".join(parts)


@dataclass
class ModuleRecord:
    """One logical module discovered in the repository."""

    id: str
    name: str
    path: str
    slug: str
    kind: str = "directory"
    summary: str = ""
    responsibilities: list[str] = field(default_factory=list)
    key_files: list[str] = field(default_factory=list)
    entry_points: list[str] = field(default_factory=list)
    manifests: list[str] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    referenced_by: list[str] = field(default_factory=list)
    doc: str = ""
    file_count: int = 0
    mapped_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "path": self.path,
            "slug": self.slug,
            "kind": self.kind,
            "summary": self.summary,
            "responsibilities": list(self.responsibilities),
            "keyFiles": list(self.key_files),
            "entryPoints": list(self.entry_points),
            "manifests": list(self.manifests),
            "imports": list(self.imports),
            "dependsOn": list(self.depends_on),
            "references": list(self.references),
            "referencedBy": list(self.referenced_by),
            "doc": self.doc,
            "fileCount": self.file_count,
            "mappedAt": self.mapped_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModuleRecord":
        if not isinstance(data, Mapping):
            raise IndexValidationError("Module record must be an object.")
        required = ("id", "name", "path", "slug")
        for key in required:
            value = data.get(key)
            if not isinstance(value, str) or not value.strip():
                raise IndexValidationError(f"Module field {key!r} must be a non-empty string.")

        def string_list(key: str) -> list[str]:
            raw = data.get(key, [])
            if raw is None:
                return []
            if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
                raise IndexValidationError(f"Module field {key!r} must be a list of strings.")
            return list(raw)

        def reference_list(key: str) -> list[str]:
            return [_normalize_reference_entry(item) for item in string_list(key)]

        doc = data.get("doc", "")
        if not isinstance(doc, str):
            raise IndexValidationError("Module field 'doc' must be a string.")
        if doc:
            safe_repo_relative(doc, prefix=f"{REPO_DIR_NAME}/{MODULES_DIRNAME}/")
        file_count = data.get("fileCount", 0)
        if not isinstance(file_count, int) or isinstance(file_count, bool) or file_count < 0:
            raise IndexValidationError("Module field 'fileCount' must be a non-negative integer.")
        mapped_at = data.get("mappedAt")
        if mapped_at is not None and not isinstance(mapped_at, str):
            raise IndexValidationError("Module field 'mappedAt' must be a string or null.")
        summary = data.get("summary", "")
        if not isinstance(summary, str):
            raise IndexValidationError("Module field 'summary' must be a string.")
        return cls(
            id=data["id"].strip(),
            name=data["name"].strip(),
            path=data["path"].strip(),
            slug=data["slug"].strip(),
            kind=str(data.get("kind") or "directory"),
            summary=summary,
            responsibilities=string_list("responsibilities"),
            key_files=string_list("keyFiles"),
            entry_points=string_list("entryPoints"),
            manifests=string_list("manifests"),
            imports=string_list("imports"),
            depends_on=string_list("dependsOn"),
            references=reference_list("references"),
            referenced_by=reference_list("referencedBy"),
            doc=doc,
            file_count=file_count,
            mapped_at=mapped_at,
        )


@dataclass(frozen=True)
class FileSignature:
    """Cheap change fingerprint: size and mtime only, no content hashing."""

    size: int
    mtime_ns: int
    module_id: str

    def to_dict(self) -> dict[str, Any]:
        return {"size": self.size, "mtimeNs": self.mtime_ns, "moduleId": self.module_id}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FileSignature":
        if not isinstance(data, Mapping):
            raise IndexValidationError("File signature must be an object.")
        size = data.get("size")
        mtime_ns = data.get("mtimeNs")
        module_id = data.get("moduleId")
        for name, value in (("size", size), ("mtimeNs", mtime_ns)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise IndexValidationError(f"File signature {name!r} must be a non-negative integer.")
        if not isinstance(module_id, str) or not module_id.strip():
            raise IndexValidationError("File signature 'moduleId' must be a non-empty string.")
        return cls(size=size, mtime_ns=mtime_ns, module_id=module_id.strip())


@dataclass
class RepositoryIndex:
    """Persistent `.pico/index.json` contents."""

    schema_version: int = REPO_INTEL_SCHEMA_VERSION
    generator: str = REPO_INTEL_GENERATOR
    workspace: str = ""
    generated_at: str = ""
    git: dict[str, Any] = field(default_factory=dict)
    modules: list[ModuleRecord] = field(default_factory=list)
    files: dict[str, FileSignature] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def module_map(self) -> dict[str, ModuleRecord]:
        return {module.id: module for module in self.modules}

    def module_files(self, module_id: str) -> list[str]:
        return sorted(
            path for path, signature in self.files.items() if signature.module_id == module_id
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schemaVersion": self.schema_version,
            "generator": self.generator,
            "workspace": self.workspace,
            "generatedAt": self.generated_at,
            "git": dict(self.git),
            "modules": [module.to_dict() for module in self.modules],
            "files": {path: signature.to_dict() for path, signature in sorted(self.files.items())},
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RepositoryIndex":
        if not isinstance(data, Mapping):
            raise IndexValidationError("Repository index must be a JSON object.")
        if data.get("schemaVersion") != REPO_INTEL_SCHEMA_VERSION:
            raise IndexValidationError(
                f"Unsupported repository index schemaVersion {data.get('schemaVersion')!r}."
            )
        if data.get("generator") != REPO_INTEL_GENERATOR:
            raise IndexValidationError("Index file was not generated by Pico repository intelligence.")
        workspace = data.get("workspace")
        if not isinstance(workspace, str) or not workspace.strip():
            raise IndexValidationError("Index workspace must be a non-empty string.")
        generated_at = data.get("generatedAt")
        if not isinstance(generated_at, str) or not generated_at.strip():
            raise IndexValidationError("Index generatedAt must be a non-empty string.")
        git = data.get("git", {})
        if not isinstance(git, dict):
            raise IndexValidationError("Index git metadata must be an object.")
        raw_modules = data.get("modules")
        if not isinstance(raw_modules, list):
            raise IndexValidationError("Index modules must be a list.")
        modules: list[ModuleRecord] = []
        seen_ids: set[str] = set()
        seen_slugs: set[str] = set()
        for item in raw_modules:
            module = ModuleRecord.from_dict(item)
            if module.id in seen_ids:
                raise IndexValidationError(f"Duplicate module id {module.id!r} in index.")
            if module.slug in seen_slugs:
                raise IndexValidationError(f"Duplicate module slug {module.slug!r} in index.")
            if module.path != ".":
                _normalize_project_file(module.path)
            seen_ids.add(module.id)
            seen_slugs.add(module.slug)
            modules.append(module)

        raw_files = data.get("files")
        if not isinstance(raw_files, dict):
            raise IndexValidationError("Index files must be an object.")
        files: dict[str, FileSignature] = {}
        for raw_path, raw_signature in raw_files.items():
            path = _normalize_project_file(raw_path)
            signature = FileSignature.from_dict(raw_signature)
            if signature.module_id not in seen_ids:
                raise IndexValidationError(
                    f"File {path!r} references unknown module id {signature.module_id!r}."
                )
            files[path] = signature

        warnings_raw = data.get("warnings", [])
        if not isinstance(warnings_raw, list) or any(not isinstance(item, str) for item in warnings_raw):
            raise IndexValidationError("Index warnings must be a list of strings.")
        return cls(
            schema_version=REPO_INTEL_SCHEMA_VERSION,
            generator=REPO_INTEL_GENERATOR,
            workspace=workspace.strip(),
            generated_at=generated_at.strip(),
            git=git,
            modules=modules,
            files=files,
            warnings=list(warnings_raw),
        )


@dataclass
class FreshnessReport:
    """Cheap structural freshness assessment for an existing index."""

    stale_modules: dict[str, list[str]] = field(default_factory=dict)
    changed_files: list[str] = field(default_factory=list)
    added_files: list[str] = field(default_factory=list)
    removed_files: list[str] = field(default_factory=list)
    new_files: list[str] = field(default_factory=list)
    needs_remap: bool = False
    checked_at: str = field(default_factory=utc_now)

    @property
    def stale_module_ids(self) -> list[str]:
        return sorted(self.stale_modules)

    @property
    def is_stale(self) -> bool:
        return bool(
            self.stale_modules
            or self.changed_files
            or self.added_files
            or self.removed_files
            or self.needs_remap
        )

    def paths_for(self, module_id: str) -> list[str]:
        return list(self.stale_modules.get(module_id, ()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "isStale": self.is_stale,
            "staleModules": {key: list(value) for key, value in sorted(self.stale_modules.items())},
            "changedFiles": list(self.changed_files),
            "addedFiles": list(self.added_files),
            "removedFiles": list(self.removed_files),
            "newFiles": list(self.new_files),
            "needsRemap": self.needs_remap,
            "checkedAt": self.checked_at,
        }


@dataclass
class MappingResult:
    """Outcome and metrics for one map or selective refresh operation."""

    ok: bool = True
    action: str = "mapped"  # mapped | refreshed | up-to-date | already-initialized | disabled | failed
    modules: list[ModuleRecord] = field(default_factory=list)
    refreshed_modules: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    duration_ms: float = 0.0
    llm_calls: int = 0
    files_scanned: int = 0
    files_read_by_agents: int = 0
    tool_calls: int = 0
    docs_written: list[str] = field(default_factory=list)
    docs_skipped: list[str] = field(default_factory=list)
    index_saved: bool = False
    router_written: bool = False
    index: RepositoryIndex | None = field(default=None, repr=False)
    files: list[str] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "action": self.action,
            "modules": [module.id for module in self.modules],
            "refreshedModules": list(self.refreshed_modules),
            "warnings": list(self.warnings),
            "durationMs": round(self.duration_ms, 3),
            "llmCalls": self.llm_calls,
            "filesScanned": self.files_scanned,
            "filesReadByAgents": self.files_read_by_agents,
            "toolCalls": self.tool_calls,
            "docsWritten": list(self.docs_written),
            "docsSkipped": list(self.docs_skipped),
            "indexSaved": self.index_saved,
            "routerWritten": self.router_written,
        }


@dataclass
class StartupStatus:
    """Result of the lightweight repository-intelligence startup check."""

    enabled: bool = True
    started: bool = False
    available: bool = False
    initialized: bool = False
    auto_initialized: bool = False
    stale_modules: list[str] = field(default_factory=list)
    needs_remap: bool = False
    warnings: list[str] = field(default_factory=list)
    duration_ms: float = 0.0
    modules_count: int = 0
    files_count: int = 0
    load_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "started": self.started,
            "available": self.available,
            "initialized": self.initialized,
            "autoInitialized": self.auto_initialized,
            "staleModules": list(self.stale_modules),
            "needsRemap": self.needs_remap,
            "warnings": list(self.warnings),
            "durationMs": round(self.duration_ms, 3),
            "modulesCount": self.modules_count,
            "filesCount": self.files_count,
            "loadError": self.load_error,
        }


__all__ = [
    "FileSignature",
    "FreshnessReport",
    "GENERATED_MARKER",
    "INDEX_FILENAME",
    "IndexValidationError",
    "MODULES_DIRNAME",
    "MappingResult",
    "ModuleRecord",
    "REPO_DIR_NAME",
    "REPO_INTEL_GENERATOR",
    "REPO_INTEL_SCHEMA_VERSION",
    "ROUTER_FILENAME",
    "RepositoryIndex",
    "RepositoryIntelligenceError",
    "RepositoryScan",
    "StartupStatus",
    "safe_repo_relative",
    "utc_now",
]
