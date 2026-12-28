"""Repository mapping and selective refresh orchestration."""

from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..config import Config
from ..providers.llm import LLMProvider
from ..core.subagent import SubagentManager, SubagentResult, SubagentTask
from ..telemetry import get_telemetry
from .documentation_generator import DocumentationGenerator
from .freshness_detector import FreshnessReport
from .index_manager import RepositoryIndexManager
from .models import (
    FileSignature,
    MappingResult,
    ModuleRecord,
    RepositoryIndex,
    RepositoryScan,
    utc_now,
)
from .module_detector import DetectionResult, ModuleDetector, fallback_findings
from .references import (
    MAX_MODULE_REFERENCES,
    build_known_dirs,
    normalize_reference,
    resolve_target_module,
)
from .scanner import RepositoryScanner

MAX_PROMPT_FILES = 80
MAX_KEY_FILES = 12
MAX_RESPONSIBILITIES = 12
MAX_DEPENDENCIES = 20


def _stat_signature(workspace: Path, rel: str, module_id: str) -> FileSignature | None:
    try:
        info = os.stat(workspace / rel, follow_symlinks=False)
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode):
        return None
    return FileSignature(
        size=int(info.st_size),
        mtime_ns=int(info.st_mtime_ns),
        module_id=module_id,
    )


def _extract_json_object(text: str) -> dict[str, Any] | None:
    if not isinstance(text, str) or not text.strip():
        return None
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    decoder = json.JSONDecoder()
    for index, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            value, _end = decoder.raw_decode(stripped[index:])
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _normalize_candidate_path(module: ModuleRecord, raw: Any, files: Sequence[str]) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    candidate = raw.strip().replace("\\", "/")
    while candidate.startswith("./"):
        candidate = candidate[2:]
    known = set(files)
    if candidate in known:
        return candidate
    if module.path != "." and not candidate.startswith(module.path + "/"):
        joined = f"{module.path}/{candidate}"
        if joined in known:
            return joined
    return None


class RepositoryMapper:
    """Maps modules through temporary exploration agents and writes docs/index."""

    def __init__(
        self,
        workspace: Path | str,
        config: Config,
        *,
        provider: LLMProvider | None = None,
        subagent_manager: SubagentManager | None = None,
        scanner: RepositoryScanner | None = None,
        detector: ModuleDetector | None = None,
        documentation: DocumentationGenerator | None = None,
        index_manager: RepositoryIndexManager | None = None,
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.config = config
        self.provider = provider
        self.subagent_manager = subagent_manager
        self.scanner = scanner or RepositoryScanner(
            self.workspace,
            ignore_dirs=(
                tuple(config.extra_ignore_dirs)
                + tuple(config.repository_intelligence_ignore_dirs)
            ),
            ignore_patterns=config.repository_intelligence_ignore_patterns,
        )
        self.detector = detector or ModuleDetector(self.workspace)
        self.documentation = documentation or DocumentationGenerator(self.workspace)
        self.index_manager = index_manager or RepositoryIndexManager(self.workspace)

    # ------------------------------------------------------------------ helpers
    def _populate_signatures(
        self,
        index: RepositoryIndex,
        file_modules: Mapping[str, str],
        files: Sequence[str],
    ) -> None:
        signatures: dict[str, FileSignature] = {}
        for rel in files:
            module_id = file_modules.get(rel)
            if module_id is None:
                continue
            signature = _stat_signature(self.workspace, rel, module_id)
            if signature is None:
                continue
            signatures[rel] = signature
        index.files = signatures
        counts: dict[str, int] = {}
        for signature in signatures.values():
            counts[signature.module_id] = counts.get(signature.module_id, 0) + 1
        for module in index.modules:
            module.file_count = counts.get(module.id, 0)

    def _task_for_module(
        self, module: ModuleRecord, files: Sequence[str]
    ) -> SubagentTask:
        priority = list(module.entry_points) + list(module.key_files)
        sample: list[str] = []
        for rel in priority + sorted(files, key=str.lower):
            if rel in files and rel not in sample:
                sample.append(rel)
        sample = sample[:MAX_PROMPT_FILES]
        listing = "\n".join(f"- {rel}" for rel in sample)
        if len(files) > len(sample):
            listing += f"\n- ... ({len(files) - len(sample)} more files in this module)"
        manifests = ", ".join(module.manifests[:8]) or "(none detected)"
        entries = ", ".join(module.entry_points[:8]) or "(none detected)"
        deps = ", ".join(module.depends_on[:12]) or "(none detected)"
        prompt = (
            "You are a temporary repository exploration agent. Analyze exactly one logical module "
            "and return concise repository documentation findings.\n"
            "You may only use read_file, list_dir, search_files, and find_files. Do not modify anything. "
            "Do not read every file: start with entry/key files and follow only relevant references "
            "into other folders or modules; never scan the entire repository or repeat identical searches.\n\n"
            f"Module id: {module.id}\n"
            f"Module name: {module.name}\n"
            f"Module path: {module.path}\n"
            f"Detected kind: {module.kind}\n"
            f"Manifests: {manifests}\n"
            f"Detected entry points: {entries}\n"
            f"Detected local dependencies: {deps}\n"
            f"Candidate files ({len(files)} total):\n{listing}\n\n"
            "Return ONLY one JSON object, with no Markdown fences or extra prose, using these keys:\n"
            '{"summary": "2-4 sentence purpose and architecture summary", '
            '"responsibilities": ["short responsibility", "..."], '
            '"key_files": ["repository-relative/path", "..."], '
            '"entry_points": ["repository-relative/path", "..."], '
            '"dependencies": ["module-id", "..."], '
            '"references": ["verified repository-relative file/directory path or module id referenced from this module"], '
            '"notes": "optional caveats"}'
        )
        return SubagentTask(
            id=module.id,
            title=f"Explore module {module.id}",
            prompt=prompt,
            max_steps=8,
            metadata={"module": module.id, "path": module.path},
        )

    def _fallback_findings(
        self, module: ModuleRecord, files: Sequence[str]
    ) -> dict[str, Any]:
        return fallback_findings(module, files)

    def _clean_agent_findings(
        self,
        raw: Mapping[str, Any],
        module: ModuleRecord,
        files: Sequence[str],
        valid_module_ids: set[str],
    ) -> dict[str, Any]:
        fallback = self._fallback_findings(module, files)
        summary_raw = raw.get("summary")
        summary = (
            " ".join(str(summary_raw).split())
            if isinstance(summary_raw, str) and summary_raw.strip()
            else ""
        )
        notes_raw = raw.get("notes")
        if isinstance(notes_raw, str) and notes_raw.strip():
            notes = " ".join(notes_raw.split())
            if len(notes) > 600:
                notes = notes[:597].rstrip() + "..."
            summary = f"{summary}\n\nNotes: {notes}" if summary else f"Notes: {notes}"
        if not summary:
            summary = str(fallback["summary"])
        if len(summary) > 2400:
            summary = summary[:2397].rstrip() + "..."

        def string_items(key: str, max_items: int, item_limit: int = 320) -> list[str]:
            value = raw.get(key)
            if not isinstance(value, list):
                return []
            result: list[str] = []
            for item in value:
                if not isinstance(item, str):
                    continue
                cleaned = " ".join(item.split())
                if not cleaned:
                    continue
                if len(cleaned) > item_limit:
                    cleaned = cleaned[: item_limit - 3].rstrip() + "..."
                if cleaned not in result:
                    result.append(cleaned)
                if len(result) >= max_items:
                    break
            return result

        responsibilities = string_items("responsibilities", MAX_RESPONSIBILITIES)
        if not responsibilities:
            responsibilities = list(fallback["responsibilities"])
        key_files: list[str] = []
        raw_key_files = raw.get("key_files")
        if isinstance(raw_key_files, list):
            for item in raw_key_files:
                rel = _normalize_candidate_path(module, item, files)
                if rel is not None and rel not in key_files:
                    key_files.append(rel)
                if len(key_files) >= MAX_KEY_FILES:
                    break
        if not key_files:
            key_files = list(fallback["key_files"])
        entry_points: list[str] = []
        raw_entries = raw.get("entry_points")
        if isinstance(raw_entries, list):
            for item in raw_entries:
                rel = _normalize_candidate_path(module, item, files)
                if rel is not None and rel not in entry_points:
                    entry_points.append(rel)
                if len(entry_points) >= MAX_KEY_FILES:
                    break
        if not entry_points:
            entry_points = list(module.entry_points)
        dependencies = set(module.depends_on)
        raw_dependencies = raw.get("dependencies")
        if isinstance(raw_dependencies, list):
            for item in raw_dependencies:
                if isinstance(item, str) and item.strip() in valid_module_ids:
                    target = item.strip()
                    if target != module.id:
                        dependencies.add(target)
        known_dirs = build_known_dirs(files)
        references = [
            ref
            for ref in module.references
            if ref not in {module.id, module.path}
        ]
        raw_references = raw.get("references")
        if isinstance(raw_references, list):
            for item in raw_references:
                ref = normalize_reference(
                    item,
                    module_path=module.path,
                    files=files,
                    known_dirs=known_dirs,
                    module_ids=valid_module_ids,
                )
                if ref is None or ref in {module.id, module.path}:
                    continue
                if ref not in references:
                    references.append(ref)
        return {
            "summary": summary,
            "responsibilities": responsibilities,
            "key_files": key_files,
            "entry_points": entry_points,
            "depends_on": sorted(dependencies)[:MAX_DEPENDENCIES],
            "references": references[:MAX_MODULE_REFERENCES],
        }

    def _apply_findings(
        self, module: ModuleRecord, findings: Mapping[str, Any]
    ) -> None:
        module.summary = str(findings.get("summary") or module.summary)
        if isinstance(findings.get("responsibilities"), list):
            module.responsibilities = [
                str(item) for item in findings["responsibilities"] if str(item).strip()
            ][:MAX_RESPONSIBILITIES]
        if isinstance(findings.get("key_files"), list):
            module.key_files = [str(item) for item in findings["key_files"] if str(item).strip()][
                :MAX_KEY_FILES
            ]
        if isinstance(findings.get("entry_points"), list):
            module.entry_points = [str(item) for item in findings["entry_points"] if str(item).strip()][
                :MAX_KEY_FILES
            ]
        if isinstance(findings.get("depends_on"), list):
            module.depends_on = [str(item) for item in findings["depends_on"] if str(item).strip()][
                :MAX_DEPENDENCIES
            ]
        if isinstance(findings.get("references"), list):
            module.references = [
                str(item) for item in findings["references"] if str(item).strip()
            ][:MAX_MODULE_REFERENCES]

    def _recompute_referenced_by(self, index: RepositoryIndex) -> None:
        module_map = index.module_map()
        known_dirs = build_known_dirs(index.files.keys())
        inbound: dict[str, set[str]] = {module.id: set() for module in index.modules}
        for module in index.modules:
            targets = list(dict.fromkeys([*module.depends_on, *module.references]))
            for ref in targets:
                target_id, _kind = resolve_target_module(
                    ref,
                    module_map=module_map,
                    files=index.files,
                    known_dirs=known_dirs,
                )
                if target_id and target_id != module.id and target_id in inbound:
                    inbound[target_id].add(module.id)
        for module in index.modules:
            module.referenced_by = sorted(
                inbound.get(module.id, ()), key=str.lower
            )[:MAX_MODULE_REFERENCES]

    def _explore(
        self,
        modules: Sequence[ModuleRecord],
        *,
        module_files: Mapping[str, Sequence[str]],
        valid_module_ids: set[str],
        use_agents: bool,
    ) -> tuple[dict[str, dict[str, Any]], list[str], dict[str, int]]:
        telemetry = get_telemetry()
        if not getattr(telemetry, "active", False):
            return self._explore_inner(
                modules,
                module_files=module_files,
                valid_module_ids=valid_module_ids,
                use_agents=use_agents,
            )
        module_ids = [module.id for module in modules]
        with telemetry.observation(
            "discovery.repository",
            as_type="span",
            input={
                "modules": module_ids,
                "module_count": len(module_ids),
                "use_agents": bool(use_agents),
            },
            metadata={
                "provider": getattr(self.config, "provider", None),
                "model": getattr(self.config, "model", None),
                "use_agents": bool(use_agents),
                "agents_available": bool(use_agents and self.provider is not None),
                "tool_catalog": [
                    "read_file",
                    "list_dir",
                    "search_files",
                    "find_files",
                ],
                "file_counts": {
                    module_id: len(module_files.get(module_id, ()))
                    for module_id in module_ids
                },
            },
        ) as observation:
            findings, warnings, metrics = self._explore_inner(
                modules,
                module_files=module_files,
                valid_module_ids=valid_module_ids,
                use_agents=use_agents,
            )
            observation.update(
                output={
                    "modules": list(findings.keys()),
                    "warnings": warnings,
                    "metrics": metrics,
                },
                metadata={
                    "result_modules": len(findings),
                    "warnings": len(warnings),
                    "llm_calls": metrics.get("llm_calls", 0),
                    "files_read": metrics.get("files_read", 0),
                    "tool_calls": metrics.get("tool_calls", 0),
                },
                level="WARNING" if warnings else None,
                status_message=(warnings[0] if warnings else None),
            )
            return findings, warnings, metrics

    def _explore_inner(
        self,
        modules: Sequence[ModuleRecord],
        *,
        module_files: Mapping[str, Sequence[str]],
        valid_module_ids: set[str],
        use_agents: bool,
    ) -> tuple[dict[str, dict[str, Any]], list[str], dict[str, int]]:
        warnings: list[str] = []
        metrics = {"llm_calls": 0, "files_read": 0, "tool_calls": 0}
        findings: dict[str, dict[str, Any]] = {}
        if not modules:
            return findings, warnings, metrics
        if not use_agents or self.provider is None:
            for module in modules:
                findings[module.id] = self._fallback_findings(
                    module, module_files.get(module.id, ())
                )
            return findings, warnings, metrics

        manager = self.subagent_manager or SubagentManager(
            workspace=self.workspace,
            config=self.config,
            provider=self.provider,
            max_concurrency=self.config.repository_intelligence_max_agents,
        )
        tasks = [
            self._task_for_module(module, module_files.get(module.id, ()))
            for module in modules
        ]
        results = manager.run_many(
            tasks, max_concurrency=self.config.repository_intelligence_max_agents
        )
        result_by_id: dict[str, SubagentResult] = {result.task_id: result for result in results}
        for result in results:
            metrics["llm_calls"] += max(0, int(result.steps))
            metrics["files_read"] += len(result.files_read)
            metrics["tool_calls"] += max(0, int(result.tool_calls))
        for module in modules:
            files = module_files.get(module.id, ())
            fallback = self._fallback_findings(module, files)
            result = result_by_id.get(module.id)
            if result is None:
                findings[module.id] = fallback
                warnings.append(
                    f"No exploration result for module {module.id}; using static summary."
                )
                continue
            if not result.ok:
                findings[module.id] = fallback
                warnings.append(
                    f"Exploration failed for module {module.id}: {result.error or 'unknown error'}; using static summary."
                )
                continue
            raw = _extract_json_object(result.content)
            if raw is None:
                findings[module.id] = fallback
                warnings.append(
                    f"Could not parse exploration findings for module {module.id}; using static summary."
                )
                continue
            findings[module.id] = self._clean_agent_findings(
                raw, module, files, valid_module_ids
            )
        return findings, warnings, metrics

    def _write_outputs(
        self,
        index: RepositoryIndex,
        *,
        generate_module_ids: set[str] | None,
        warnings: list[str],
    ) -> tuple[list[str], list[str], bool, bool]:
        docs_written: list[str] = []
        docs_skipped: list[str] = []
        module_lookup = index.module_map()
        for module in index.modules:
            existing_doc = self.index_manager.read_generated_markdown(module.doc)
            should_generate = generate_module_ids is None or module.id in generate_module_ids
            if not should_generate and existing_doc is not None:
                continue
            content = self.documentation.generate_module_doc(
                module,
                index.module_files(module.id),
                generated_at=index.generated_at,
                git=index.git,
                module_lookup=module_lookup,
            )
            try:
                outcome = self.index_manager.write_generated_markdown(module.doc, content)
            except Exception as exc:
                warnings.append(f"Could not write {module.doc}: {exc}")
                docs_skipped.append(module.doc)
                continue
            if outcome.status == "written":
                docs_written.append(outcome.path)
            elif outcome.status == "skipped-unowned":
                warnings.append(outcome.message)
                docs_skipped.append(outcome.path)

        router_content = self.documentation.generate_router(
            index.modules,
            generated_at=index.generated_at,
            git=index.git,
        )
        router_written = False
        try:
            router_outcome = self.index_manager.write_generated_markdown(
                self.index_manager.router_rel, router_content
            )
        except Exception as exc:
            warnings.append(f"Could not write .pico/PICO-ROUTER.md: {exc}")
        else:
            if router_outcome.status in {"written", "unchanged"}:
                router_written = True
                if router_outcome.status == "written":
                    docs_written.append(router_outcome.path)
            else:
                warnings.append(router_outcome.message)
                docs_skipped.append(router_outcome.path)
        index.warnings = list(dict.fromkeys(warnings))
        index_saved = False
        try:
            self.index_manager.save_index(index)
            index_saved = True
        except Exception as exc:
            warnings.append(f"Could not write .pico/index.json: {exc}")
        return docs_written, docs_skipped, router_written, index_saved

    # ------------------------------------------------------------------ full map
    def map(
        self,
        *,
        use_agents: bool | None = None,
        read_sources: bool = True,
    ) -> MappingResult:
        started = time.monotonic()
        warnings: list[str] = []
        agents_enabled = (
            self.config.repository_intelligence_use_agents
            if use_agents is None
            else bool(use_agents)
        )
        scan: RepositoryScan = self.scanner.scan(include_git=True)
        warnings.extend(scan.warnings)
        detection: DetectionResult = self.detector.detect(
            scan.files, read_sources=read_sources
        )
        timestamp = utc_now()
        index = RepositoryIndex(
            workspace=str(self.workspace),
            generated_at=timestamp,
            git=scan.git_dict(),
            modules=list(detection.modules),
            files={},
            warnings=[],
        )
        self._populate_signatures(index, detection.file_modules, scan.files)
        module_files = {module.id: index.module_files(module.id) for module in index.modules}
        valid_ids = {module.id for module in index.modules}
        findings, explore_warnings, metrics = self._explore(
            index.modules,
            module_files=module_files,
            valid_module_ids=valid_ids,
            use_agents=agents_enabled,
        )
        warnings.extend(explore_warnings)
        for module in index.modules:
            if module.id in findings:
                self._apply_findings(module, findings[module.id])
            module.mapped_at = timestamp
        self._recompute_referenced_by(index)
        docs_written, docs_skipped, router_written, index_saved = self._write_outputs(
            index, generate_module_ids=None, warnings=warnings
        )
        ok = bool(router_written and index_saved)
        return MappingResult(
            ok=ok,
            action="mapped",
            modules=list(index.modules),
            refreshed_modules=[module.id for module in index.modules],
            warnings=list(dict.fromkeys(warnings)),
            duration_ms=(time.monotonic() - started) * 1000.0,
            llm_calls=metrics["llm_calls"],
            files_scanned=len(scan.files),
            files_read_by_agents=metrics["files_read"],
            tool_calls=metrics["tool_calls"],
            docs_written=docs_written,
            docs_skipped=docs_skipped,
            index_saved=index_saved,
            router_written=router_written,
            index=index,
            files=list(scan.files),
        )

    # ---------------------------------------------------------------- selective refresh
    def refresh(
        self,
        index: RepositoryIndex,
        freshness: FreshnessReport,
        *,
        use_agents: bool | None = None,
        read_sources: bool = True,
    ) -> MappingResult:
        started = time.monotonic()
        warnings: list[str] = []
        agents_enabled = (
            self.config.repository_intelligence_use_agents
            if use_agents is None
            else bool(use_agents)
        )
        old_map = index.module_map()
        scan: RepositoryScan = self.scanner.scan(include_git=True)
        warnings.extend(scan.warnings)
        detection: DetectionResult = self.detector.detect(
            scan.files, read_sources=read_sources
        )
        affected_ids: set[str] = set(freshness.stale_module_ids)
        detection_ids = {module.id for module in detection.modules}
        affected_ids.update(detection_ids - set(old_map))

        timestamp = utc_now()
        merged_modules: list[ModuleRecord] = []
        for detected in detection.modules:
            previous = old_map.get(detected.id)
            if previous is not None and detected.id not in affected_ids:
                # Preserve findings for unaffected modules; refresh only cheap static fields.
                detected.summary = previous.summary
                detected.responsibilities = list(previous.responsibilities)
                detected.key_files = list(previous.key_files)
                detected.references = list(previous.references)
                detected.mapped_at = previous.mapped_at
                if previous.entry_points and not detected.entry_points:
                    detected.entry_points = list(previous.entry_points)
            merged_modules.append(detected)
        new_index = RepositoryIndex(
            workspace=str(self.workspace),
            generated_at=timestamp,
            git=scan.git_dict(),
            modules=merged_modules,
            files={},
            warnings=[],
        )
        self._populate_signatures(new_index, detection.file_modules, scan.files)
        module_files = {
            module.id: new_index.module_files(module.id) for module in new_index.modules
        }
        explore_modules = [
            module
            for module in new_index.modules
            if module.id in affected_ids or module.id not in old_map
        ]
        valid_ids = {module.id for module in new_index.modules}
        findings, explore_warnings, metrics = self._explore(
            explore_modules,
            module_files=module_files,
            valid_module_ids=valid_ids,
            use_agents=agents_enabled,
        )
        warnings.extend(explore_warnings)
        for module in explore_modules:
            if module.id in findings:
                self._apply_findings(module, findings[module.id])
            module.mapped_at = timestamp
        old_inbound = {
            module.id: tuple(module.referenced_by) for module in old_map.values()
        }
        self._recompute_referenced_by(new_index)
        inbound_changed = {
            module.id
            for module in new_index.modules
            if module.id in old_map
            and tuple(module.referenced_by) != old_inbound.get(module.id, ())
        }
        # Modules that disappeared are removed from the index; generated docs are cleaned up.
        removed_docs: list[str] = []
        for old_id, old_module in old_map.items():
            if old_id in valid_ids:
                continue
            if old_module.doc and self.index_manager.remove_generated_markdown(old_module.doc):
                removed_docs.append(old_module.doc)

        generate_ids = {module.id for module in explore_modules} | inbound_changed
        docs_written, docs_skipped, router_written, index_saved = self._write_outputs(
            new_index, generate_module_ids=generate_ids, warnings=warnings
        )
        docs_written.extend(removed_docs)
        refreshed = sorted(module.id for module in explore_modules)
        ok = bool(router_written and index_saved)
        return MappingResult(
            ok=ok,
            action="refreshed",
            modules=list(new_index.modules),
            refreshed_modules=refreshed,
            warnings=list(dict.fromkeys(warnings)),
            duration_ms=(time.monotonic() - started) * 1000.0,
            llm_calls=metrics["llm_calls"],
            files_scanned=len(scan.files),
            files_read_by_agents=metrics["files_read"],
            tool_calls=metrics["tool_calls"],
            docs_written=docs_written,
            docs_skipped=docs_skipped,
            index_saved=index_saved,
            router_written=router_written,
            index=new_index,
            files=list(scan.files),
        )


__all__ = ["RepositoryMapper"]
