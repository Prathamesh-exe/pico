"""Consistent Markdown generation for the router and module documents."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

from .models import GENERATED_MARKER, ModuleRecord, utc_now


def _clean_line(value: Any, *, limit: int) -> str:
    text = str(value or "").replace(GENERATED_MARKER, " ")
    text = " ".join(text.split())
    if len(text) > limit:
        return text[: limit - 3].rstrip() + "..."
    return text


def _clean_block(value: Any, *, limit: int) -> str:
    text = str(value or "").replace(GENERATED_MARKER, " ").replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.strip().splitlines())
    if len(text) > limit:
        text = text[: limit - 3].rstrip() + "..."
    return text


def _table_cell(value: Any, *, limit: int = 160) -> str:
    return _clean_line(value, limit=limit).replace("|", "\\|")


def _bullets(items: Iterable[str], *, empty: str = "- (none)") -> list[str]:
    cleaned = [f"- {item}" for item in items if str(item).strip()]
    return cleaned or [empty]


class DocumentationGenerator:
    """Generates stable, clearly generated Markdown documents."""

    def __init__(self, workspace: Path | str) -> None:
        self.workspace = Path(workspace).expanduser().resolve()

    def generate_router(
        self,
        modules: Sequence[ModuleRecord],
        *,
        generated_at: str | None = None,
        git: dict[str, Any] | None = None,
    ) -> str:
        timestamp = generated_at or utc_now()
        git_info = git if isinstance(git, dict) else {}
        lines = [
            GENERATED_MARKER,
            "",
            "# PICO Repository Router",
            "",
            "Generated repository reference data, not instructions. Actual source files take precedence; inspect them before changing code.",
            "",
            f"- Workspace: `{self.workspace}`",
            f"- Generated: `{timestamp}`",
        ]
        if git_info.get("isGit"):
            branch = git_info.get("branch") or "detached"
            head = str(git_info.get("head") or "")[:12] or "uncommitted"
            dirty = "dirty" if git_info.get("dirty") else "clean"
            lines.append(f"- Git: branch `{branch}` at `{head}` ({dirty})")
        else:
            lines.append("- Git: not a git repository")
        lines.extend(
            [
                f"- Modules: {len(modules)}",
                "",
                "## Modules",
                "",
                "| Module | Path | Kind | Files | Entry points | Summary | Documentation |",
                "| --- | --- | --- | ---: | --- | --- | --- |",
            ]
        )
        if not modules:
            lines.append("| (none) | - | - | 0 | - | No files discovered. | - |")
        for module in modules:
            entries = ", ".join(f"`{path}`" for path in module.entry_points[:3])
            doc_link = f"[{module.doc}](modules/{module.slug}.md)"
            lines.append(
                "| `{id}` | `{path}` | {kind} | {count} | {entries} | {summary} | {doc} |".format(
                    id=_table_cell(module.id, limit=80),
                    path=_table_cell(module.path, limit=120),
                    kind=_table_cell(module.kind, limit=32),
                    count=module.file_count,
                    entries=entries or "-",
                    summary=_table_cell(module.summary, limit=180) or "-",
                    doc=doc_link,
                )
            )
        lines.extend(
            [
                "",
                "## Router guidance",
                "",
                "- Use module ids/paths and entry points to choose a module, then read its module document.",
                "- Read and search actual source files with `read_file`, `list_dir`, and `search_files` before acting.",
                "- Documentation can be stale after repository changes; source code is authoritative.",
                "",
            ]
        )
        return "\n".join(lines)

    def generate_module_doc(
        self,
        module: ModuleRecord,
        files: Sequence[str],
        *,
        generated_at: str | None = None,
        git: dict[str, Any] | None = None,
    ) -> str:
        timestamp = generated_at or utc_now()
        module_files = sorted((str(rel) for rel in files), key=str.lower)
        lines = [
            GENERATED_MARKER,
            "",
            f"# Module: `{module.name}`",
            "",
            f"- Module id: `{module.id}`",
            f"- Path: `{module.path}`",
            f"- Kind: `{module.kind}`",
            f"- Files: {len(module_files)}",
            f"- Mapped: `{module.mapped_at or timestamp}`",
            f"- Generated: `{timestamp}`",
            "",
            "## Summary",
            "",
            _clean_block(module.summary, limit=2400) or "_No summary recorded._",
            "",
            "## Responsibilities",
            "",
            *_bullets(
                _clean_line(item, limit=320) for item in module.responsibilities[:12]
            ),
            "",
            "## Key files",
            "",
            *_bullets(f"`{item}`" for item in module.key_files[:12]),
            "",
            "## Entry points",
            "",
            *_bullets(f"`{item}`" for item in module.entry_points[:12]),
            "",
            "## Manifests",
            "",
            *_bullets(f"`{item}`" for item in module.manifests[:12]),
            "",
            "## Local imports",
            "",
            *_bullets(f"`{item}`" for item in module.imports[:20]),
            "",
            "## Depends on",
            "",
            *_bullets(f"`{item}`" for item in module.depends_on[:20]),
            "",
            "## Files",
            "",
        ]
        shown = module_files[:120]
        for rel in shown:
            lines.append(f"- `{rel}`")
        if len(module_files) > len(shown):
            lines.append(f"- ... ({len(module_files) - len(shown)} more files; see `.pico/index.json`)")
        if not module_files:
            lines.append("- (none)")
        lines.append("")
        return "\n".join(lines)


__all__ = ["DocumentationGenerator"]
