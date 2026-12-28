"""Logical module detection from repository structure, manifests, and imports."""

from __future__ import annotations

import json
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .models import ModuleRecord
from .references import (
    MAX_MODULE_REFERENCES,
    build_known_dirs,
    extract_path_references,
)

MANIFEST_NAMES = frozenset(
    {
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "requirements.txt",
        "package.json",
        "Cargo.toml",
        "go.mod",
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        "composer.json",
        "Gemfile",
        "Gemfile.lock",
        "mix.exs",
        "pubspec.yaml",
        "CMakeLists.txt",
        "Makefile",
    }
)
PACKAGE_MANIFESTS = frozenset(
    {
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "package.json",
        "Cargo.toml",
        "go.mod",
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        "composer.json",
        "Gemfile",
        "mix.exs",
    }
)
CONTAINER_DIRS = frozenset(
    {
        "src",
        "packages",
        "apps",
        "services",
        "modules",
        "workspaces",
        "cmd",
    }
)
ENTRY_POINT_NAMES = frozenset(
    {
        "main.py",
        "__main__.py",
        "app.py",
        "cli.py",
        "server.py",
        "manage.py",
        "wsgi.py",
        "asgi.py",
        "index.py",
        "run.py",
        "worker.py",
        "bot.py",
        "pico.py",
        "main.js",
        "main.ts",
        "main.tsx",
        "index.js",
        "index.ts",
        "index.tsx",
        "app.js",
        "app.ts",
        "app.tsx",
        "server.js",
        "server.ts",
    }
)
_PYTHON_EXTS = (".py", ".pyi")
_JS_EXTS = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")
_SOURCE_EXTS = _PYTHON_EXTS + _JS_EXTS + (".go", ".rs", ".java", ".kt", ".rb", ".php", ".cs")
_JS_IMPORT_RE = re.compile(
    r"""(?:from\s+|import\s+|require\s*\(\s*)['"]([^'"]+)['"]"""
)
_PY_FROM_RE = re.compile(r"^\s*from\s+([A-Za-z_][\w.]*)\s+import\b", re.MULTILINE)
_PY_IMPORT_RE = re.compile(r"^\s*import\s+([^\n#;]+)", re.MULTILINE)


@dataclass
class DetectionResult:
    """Detected modules plus file ownership and local dependency metadata."""

    modules: list[ModuleRecord] = field(default_factory=list)
    file_modules: dict[str, str] = field(default_factory=dict)

    def module_map(self) -> dict[str, ModuleRecord]:
        return {module.id: module for module in self.modules}


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.replace("/", "-")).strip("-._").lower()
    return cleaned or "module"


def _dirname(rel: str) -> str:
    return rel.rsplit("/", 1)[0] if "/" in rel else ""


def _joined(base: str, name: str) -> str:
    return name if base == "." or not base else f"{base}/{name}"


def _safe_read_text(workspace: Path, rel: str, max_bytes: int = 65536) -> str:
    path = workspace / rel
    try:
        if path.is_symlink():
            return ""
        resolved = path.resolve()
        resolved.relative_to(workspace)
        with path.open("rb") as handle:
            data = handle.read(max_bytes + 1)
    except (OSError, ValueError):
        return ""
    if b"\x00" in data[:4096]:
        return ""
    return data[:max_bytes].decode("utf-8", errors="replace")


def _python_import_specifiers(text: str) -> list[str]:
    specs: list[str] = []
    for match in _PY_FROM_RE.finditer(text):
        root = match.group(1).split(".", 1)[0]
        if root:
            specs.append(root)
    for match in _PY_IMPORT_RE.finditer(text):
        for part in match.group(1).split(","):
            token = part.strip().split(" as ", 1)[0].strip()
            if token and not token.startswith("."):
                specs.append(token.split(".", 1)[0])
    return specs


def _resolve_js_relative(rel_file: str, specifier: str, known_files: set[str]) -> str | None:
    if not specifier.startswith("."):
        return None
    base = posixpath.normpath(posixpath.join(posixpath.dirname(rel_file), specifier))
    candidates = [base]
    candidates.extend(base + ext for ext in _JS_EXTS + _PYTHON_EXTS)
    candidates.extend(base + "/index" + ext for ext in _JS_EXTS)
    for candidate in candidates:
        if candidate in known_files:
            return candidate
    return None


def fallback_findings(module: ModuleRecord, files: Sequence[str]) -> dict[str, Any]:
    """Deterministic static documentation content when agent findings are absent."""
    file_list = sorted(files)
    summary_parts = [f"{len(file_list)} file{'s' if len(file_list) != 1 else ''}"]
    if module.manifests:
        summary_parts.append("manifests: " + ", ".join(module.manifests[:4]))
    if module.entry_points:
        summary_parts.append("entry points: " + ", ".join(module.entry_points[:4]))
    summary = f"Static repository map for `{module.path}` ({'; '.join(summary_parts)}). Inspect source files for details."
    responsibilities = []
    if module.entry_points:
        responsibilities.append("Provides entry points such as " + ", ".join(module.entry_points[:5]) + ".")
    child_dirs: dict[str, int] = {}
    prefix = "" if module.path == "." else module.path + "/"
    for rel in file_list:
        sub = rel[len(prefix) :] if prefix and rel.startswith(prefix) else rel
        if "/" in sub:
            top = sub.split("/", 1)[0]
            child_dirs[top] = child_dirs.get(top, 0) + 1
    if child_dirs:
        top_items = sorted(child_dirs.items(), key=lambda item: (-item[1], item[0]))[:5]
        responsibilities.append(
            "Contains directories " + ", ".join(f"`{name}` ({count})" for name, count in top_items) + "."
        )
    if module.manifests:
        responsibilities.append("Declared by " + ", ".join(f"`{item}`" for item in module.manifests[:4]) + ".")
    if not responsibilities:
        responsibilities.append("Contains repository files tracked under this module.")
    key_files = list(module.entry_points[:6])
    for path in file_list:
        if path not in key_files and path.rsplit("/", 1)[-1] in MANIFEST_NAMES:
            key_files.append(path)
        if len(key_files) >= 8:
            break
    if not key_files:
        key_files = file_list[:6]
    return {
        "summary": summary,
        "responsibilities": responsibilities,
        "key_files": key_files[:8],
        "references": list(module.references),
    }


class ModuleDetector:
    """Heuristic module discovery using manifests, entry points, and imports."""

    def __init__(
        self,
        workspace: Path | str,
        *,
        max_import_files: int = 60,
        max_file_bytes: int = 65536,
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.max_import_files = max(1, int(max_import_files))
        self.max_file_bytes = max(1024, int(max_file_bytes))

    def _candidate_roots(self, files: Sequence[str]) -> set[str]:
        roots: set[str] = set()
        directories: set[str] = set()
        for rel in files:
            parts = rel.split("/")
            for index in range(1, len(parts)):
                directories.add("/".join(parts[:index]))
        top_dirs = {rel.split("/", 1)[0] for rel in files if "/" in rel}
        for top in top_dirs:
            if top in CONTAINER_DIRS:
                immediate_subs = {
                    directory.split("/")[1]
                    for directory in directories
                    if directory.startswith(top + "/") and len(directory.split("/")) == 2
                }
                has_direct_files = any(
                    rel.startswith(top + "/") and len(rel.split("/")) == 2 for rel in files
                )
                if immediate_subs:
                    roots.update(f"{top}/{sub}" for sub in immediate_subs)
                    if has_direct_files:
                        roots.add(top)
                else:
                    roots.add(top)
            else:
                roots.add(top)
        # Nested manifests become their own module boundaries.
        for rel in files:
            parts = rel.split("/")
            if parts[-1] in MANIFEST_NAMES and len(parts) > 2:
                roots.add("/".join(parts[:-1]))
        if any("/" not in rel for rel in files):
            roots.add(".")
        return roots

    def _assign(self, files: Sequence[str], roots: set[str]) -> dict[str, str]:
        ordered_roots = sorted(
            roots,
            key=lambda value: (0 if value == "." else -len(value.split("/")), value.lower()),
        )
        assignments: dict[str, str] = {}
        for rel in files:
            for root in ordered_roots:
                if root == "." or rel == root or rel.startswith(root + "/"):
                    assignments[rel] = root
                    break
            else:
                assignments[rel] = "."
        return assignments

    def _package_json_entries(self, module_path: str, module_files: Sequence[str]) -> list[str]:
        manifest = _joined(module_path, "package.json")
        if manifest not in module_files:
            return []
        try:
            data = json.loads(_safe_read_text(self.workspace, manifest, self.max_file_bytes))
        except (ValueError, TypeError):
            return []
        if not isinstance(data, dict):
            return []
        found: list[str] = []
        candidates: list[Any] = [data.get("main"), data.get("module")]
        bin_value = data.get("bin")
        if isinstance(bin_value, str):
            candidates.append(bin_value)
        elif isinstance(bin_value, dict):
            candidates.extend(bin_value.values())
        prefix = "" if module_path == "." else module_path + "/"
        for candidate in candidates:
            if not isinstance(candidate, str) or not candidate.strip():
                continue
            rel = posixpath.normpath(posixpath.join(module_path, candidate.strip().replace("\\", "/")))
            if rel in module_files and not rel.startswith("../"):
                found.append(rel)
            elif prefix and rel.startswith("../"):
                continue
        return found

    def detect(self, files: Sequence[str], *, read_sources: bool = True) -> DetectionResult:
        cleaned = sorted({rel for rel in files if isinstance(rel, str) and rel}, key=str.lower)
        if not cleaned:
            return DetectionResult()
        roots = self._candidate_roots(cleaned)
        assignment = self._assign(cleaned, roots)
        grouped: dict[str, list[str]] = {}
        for rel, root in assignment.items():
            grouped.setdefault(root, []).append(rel)

        modules: list[ModuleRecord] = []
        used_slugs: set[str] = set()
        ordered_roots = sorted(grouped, key=lambda value: (0 if value == "." else 1, value.lower()))
        for root in ordered_roots:
            module_files = sorted(grouped[root], key=str.lower)
            if not module_files:
                continue
            module_id = "root" if root == "." else root
            name = "root" if root == "." else root.rsplit("/", 1)[-1]
            base_slug = _slugify("root" if root == "." else root)
            slug = base_slug
            suffix = 2
            while slug in used_slugs:
                slug = f"{base_slug}-{suffix}"
                suffix += 1
            used_slugs.add(slug)

            manifests = [rel for rel in module_files if rel.rsplit("/", 1)[-1] in MANIFEST_NAMES]
            entry_points = [
                rel
                for rel in module_files
                if rel.rsplit("/", 1)[-1] in ENTRY_POINT_NAMES
                and (
                    root == "."
                    or rel.rsplit("/", 1)[-1] != "index.tsx"
                    or _dirname(rel) == root
                )
            ]
            if read_sources:
                for extra in self._package_json_entries(root, module_files):
                    if extra not in entry_points:
                        entry_points.append(extra)
            entry_points = sorted(set(entry_points), key=str.lower)
            immediate_files = {
                rel.rsplit("/", 1)[-1]
                for rel in module_files
                if (root == "." and "/" not in rel) or _dirname(rel) == root
            }
            if root == ".":
                kind = "root"
            elif any(item in PACKAGE_MANIFESTS for item in immediate_files) or "__init__.py" in immediate_files:
                kind = "package"
            elif entry_points:
                kind = "application"
            else:
                kind = "directory"
            module = ModuleRecord(
                id=module_id,
                name=name,
                path=root,
                slug=slug,
                kind=kind,
                entry_points=entry_points,
                manifests=manifests,
                doc=f".pico/modules/{slug}.md",
                file_count=len(module_files),
            )
            modules.append(module)

        module_map = {module.id: module for module in modules}
        root_to_id = {module.path: module.id for module in modules}
        file_modules = {rel: root_to_id[assignment[rel]] for rel in cleaned}
        if read_sources:
            self._analyze_imports(modules, module_map, file_modules, cleaned, grouped)
        for module in modules:
            findings = fallback_findings(module, grouped[module.path])
            module.summary = findings["summary"]
            module.responsibilities = list(findings["responsibilities"])
            module.key_files = list(findings["key_files"])
        return DetectionResult(modules=modules, file_modules=file_modules)

    def _analyze_imports(
        self,
        modules: list[ModuleRecord],
        module_map: dict[str, ModuleRecord],
        file_modules: dict[str, str],
        all_files: Sequence[str],
        grouped: dict[str, list[str]],
    ) -> None:
        alias_to_module: dict[str, str] = {}
        for module in sorted(modules, key=lambda item: item.path.count("/")):
            if module.path == ".":
                for rel in grouped.get(".", ()):
                    if "/" not in rel and rel.endswith(".py"):
                        alias_to_module.setdefault(rel[:-3], module.id)
            else:
                base = module.path.rsplit("/", 1)[-1]
                alias_to_module.setdefault(base, module.id)
                if "/" in module.path:
                    alias_to_module.setdefault(module.path.replace("/", "."), module.id)
        known_files = set(all_files)
        known_dirs = build_known_dirs(all_files)
        for module in modules:
            module_files = sorted(grouped.get(module.path, []), key=str.lower)
            code_files = [rel for rel in module_files if rel.endswith(_SOURCE_EXTS)]
            priority = [rel for rel in module.entry_points if rel in code_files]
            samples = priority + [rel for rel in code_files if rel not in priority]
            samples = samples[: self.max_import_files]
            imports: set[str] = set()
            dependencies: set[str] = set()
            references: set[str] = set()
            for rel in samples:
                text = _safe_read_text(self.workspace, rel, self.max_file_bytes)
                if not text:
                    continue
                references.update(
                    extract_path_references(rel, text, known_files, known_dirs)
                )
                if rel.endswith(_PYTHON_EXTS):
                    for spec in _python_import_specifiers(text):
                        target = alias_to_module.get(spec)
                        if target is not None and target != module.id:
                            imports.add(spec)
                            dependencies.add(target)
                            references.add(target)
                if rel.endswith(_JS_EXTS):
                    for match in _JS_IMPORT_RE.finditer(text):
                        spec = match.group(1)
                        if not spec.startswith("."):
                            continue
                        target_file = _resolve_js_relative(rel, spec, known_files)
                        if target_file is None:
                            continue
                        references.add(target_file)
                        target = file_modules.get(target_file)
                        if target is not None and target != module.id:
                            imports.add(spec)
                            dependencies.add(target)
            module.imports = sorted(imports)
            module.depends_on = sorted(dependencies)
            module.references = sorted(
                (
                    ref
                    for ref in references
                    if ref not in {module.id, module.path}
                ),
                key=str.lower,
            )[:MAX_MODULE_REFERENCES]


__all__ = [
    "CONTAINER_DIRS",
    "DetectionResult",
    "ENTRY_POINT_NAMES",
    "MANIFEST_NAMES",
    "ModuleDetector",
    "fallback_findings",
]
