"""Lightweight discovery for skills, prompt templates, and AGENTS.md context."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .codebase import (
    CodebaseInfo,
    ProjectContextDiagnostic,
    ProjectContextFile,
    discover_agents_files,
    global_pico_config_dirs,
)
from .skills import Skill, SkillRegistry
from .templates import PromptTemplate, PromptTemplateRegistry


@dataclass(frozen=True)
class ResourceDiagnostic:
    """One non-fatal resource discovery warning/error."""

    kind: str  # skill | prompt_template | agents_md
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "path": self.path, "message": self.message}

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


@dataclass(frozen=True)
class ResourceSnapshot:
    """Current resource metadata and diagnostics."""

    skills: tuple[Skill, ...] = ()
    prompt_templates: tuple[PromptTemplate, ...] = ()
    agents_files: tuple[ProjectContextFile, ...] = ()
    diagnostics: tuple[ResourceDiagnostic, ...] = ()

    @property
    def warnings(self) -> tuple[ResourceDiagnostic, ...]:
        return self.diagnostics


class ResourceLoader:
    """Discover Pico's file-backed resources without coupling to the agent loop."""

    def __init__(
        self,
        workspace: Path | str,
        *,
        config: Any | None = None,
        skill_registry: SkillRegistry | None = None,
        codebase: CodebaseInfo | None = None,
        extra_skill_dirs: Iterable[Path | str] | None = None,
        skills_enabled: bool | None = None,
        user_config_dirs: Iterable[Path | str] | None = None,
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.config = config
        if skills_enabled is None:
            skills_enabled = bool(getattr(config, "skills_enabled", True))
        self.skills_enabled = bool(skills_enabled)
        self.codebase = codebase
        self._user_config_dirs: tuple[Path, ...] | None = (
            tuple(Path(directory).expanduser().resolve() for directory in user_config_dirs)
            if user_config_dirs is not None
            else None
        )
        if not self.skills_enabled:
            self.skill_registry: SkillRegistry | None = None
        elif skill_registry is not None:
            self.skill_registry = skill_registry
        else:
            extras: list[Path] = []
            if extra_skill_dirs is not None:
                candidates = [Path(item) for item in extra_skill_dirs]
            else:
                candidates = []
                for raw in getattr(config, "extra_skill_dirs", ()) or ():
                    candidate = Path(str(raw)).expanduser()
                    if not candidate.is_absolute():
                        candidate = self.workspace / candidate
                    candidates.append(candidate)
            extras.extend(candidates)
            if self._user_config_dirs is not None:
                self.skill_registry = SkillRegistry(
                    self.workspace,
                    user_dir=(self._user_config_dirs[0] / "skills") if self._user_config_dirs else self.workspace / ".pico" / "no_user_skills",
                    extra_dirs=extras,
                )
            else:
                self.skill_registry = SkillRegistry(self.workspace, extra_dirs=extras)
        config_dirs = self._user_config_dirs if self._user_config_dirs is not None else global_pico_config_dirs()
        self._global_config_dirs = tuple(config_dirs)
        self.template_registry = PromptTemplateRegistry(
            self.workspace,
            user_dirs=[directory / "prompts" for directory in self._global_config_dirs],
        )
        self._agents_files: tuple[ProjectContextFile, ...] = tuple(
            getattr(codebase, "agents_files", ()) or ()
        )
        self._agents_diagnostics: tuple[ProjectContextDiagnostic, ...] = tuple(
            getattr(codebase, "agents_diagnostics", ()) or ()
        )
        self._initialized = False

    @property
    def initialized(self) -> bool:
        return self._initialized

    def _ensure_initialized(self) -> None:
        if not self._initialized:
            self.refresh(force=False, reload_context=True)

    def _collect_diagnostics(self) -> tuple[ResourceDiagnostic, ...]:
        diagnostics: list[ResourceDiagnostic] = []
        if self.skill_registry is not None:
            for item in getattr(self.skill_registry, "diagnostics", ()) or ():
                diagnostics.append(ResourceDiagnostic("skill", item.path, item.message))
        for item in getattr(self.template_registry, "diagnostics", ()) or ():
            diagnostics.append(ResourceDiagnostic("prompt_template", item.path, item.message))
        for item in self._agents_diagnostics:
            diagnostics.append(ResourceDiagnostic("agents_md", item.path, item.message))
        return tuple(diagnostics)

    @property
    def skills(self) -> tuple[Skill, ...]:
        self._ensure_initialized()
        return tuple(self.skill_registry.all_skills()) if self.skill_registry is not None else ()

    @property
    def prompt_templates(self) -> tuple[PromptTemplate, ...]:
        self._ensure_initialized()
        return tuple(self.template_registry.all_templates())

    @property
    def agents_files(self) -> tuple[ProjectContextFile, ...]:
        self._ensure_initialized()
        return self._agents_files

    @property
    def diagnostics(self) -> tuple[ResourceDiagnostic, ...]:
        self._ensure_initialized()
        return self._collect_diagnostics()

    def snapshot(self) -> ResourceSnapshot:
        self._ensure_initialized()
        return ResourceSnapshot(
            skills=tuple(self.skill_registry.all_skills()) if self.skill_registry is not None else (),
            prompt_templates=tuple(self.template_registry.all_templates()),
            agents_files=self._agents_files,
            diagnostics=self._collect_diagnostics(),
        )

    def refresh(
        self, *, force: bool = False, reload_context: bool = True
    ) -> ResourceSnapshot:
        """Rescan configured resources; failures become diagnostics, never crashes."""
        if self.skill_registry is not None:
            try:
                self.skill_registry.refresh(force=force)
            except Exception:
                pass
        try:
            self.template_registry.refresh(force=force)
        except Exception:
            pass
        should_load_context = reload_context or not bool(
            getattr(self.codebase, "agents_loaded", False)
        )
        if should_load_context:
            try:
                files, diagnostics = discover_agents_files(
                    self.workspace,
                    global_config_dirs=self._global_config_dirs,
                )
            except Exception as exc:
                files = []
                diagnostics = [
                    ProjectContextDiagnostic(
                        "AGENTS.md",
                        f"Could not discover AGENTS.md files: {exc.__class__.__name__}",
                    )
                ]
            self._agents_files = tuple(files)
            self._agents_diagnostics = tuple(diagnostics)
            if self.codebase is not None:
                self.codebase.agents_files = list(self._agents_files)
                self.codebase.agents_diagnostics = list(self._agents_diagnostics)
                self.codebase.agents_loaded = True
        self._initialized = True
        return ResourceSnapshot(
            skills=tuple(self.skill_registry.all_skills()) if self.skill_registry is not None else (),
            prompt_templates=tuple(self.template_registry.all_templates()),
            agents_files=self._agents_files,
            diagnostics=self._collect_diagnostics(),
        )

    def discover(self) -> ResourceSnapshot:
        """Initial discovery alias."""
        return self.refresh(force=True, reload_context=True)

    def reload(self) -> ResourceSnapshot:
        """Force a full reload of skills, prompt templates, and AGENTS.md files."""
        return self.refresh(force=True, reload_context=True)


__all__ = [
    "ResourceDiagnostic",
    "ResourceLoader",
    "ResourceSnapshot",
]
