"""Consistent Markdown generation for the router and module documents."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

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
        module_by_id = {module.id: module for module in modules}
        relationships: list[str] = []
        for module in modules:
            targets = list(dict.fromkeys([*module.depends_on, *module.references]))
            rendered: list[str] = []
            for ref in targets:
                if ref in {module.id, module.path}:
                    continue
                target = module_by_id.get(ref)
                if target is not None:
                    rendered.append(f"`{ref}` (module at `{target.path}`)")
                else:
                    rendered.append(f"`{ref}`")
                if len(rendered) >= 8:
                    break
            if rendered:
                relationships.append(f"- `{module.id}` -> " + ", ".join(rendered))
            if module.referenced_by:
                inbound = ", ".join(f"`{item}`" for item in module.referenced_by[:8])
                relationships.append(f"- `{module.id}` <- referenced by {inbound}")
        if len(relationships) > 80:
            relationships = relationships[:80] + [
                "- ... (more relationships in module documents and `.pico/index.json`)"
            ]
        if not relationships:
            relationships = [
                "- (none recorded; follow module documents and filesystem tools to discover relationships)"
            ]
        lines.extend(
            [
                "",
                "## Module relationships",
                "",
                *relationships,
                "",
                "## Router guidance",
                "",
                "- Start here: use module ids/paths, summaries, and entry points to choose the first module, then read its module document.",
                "- Module documents include Related locations and Referenced by. Follow relevant references across folders and modules when the task requires it; a module boundary is a navigation hint, not an architectural boundary.",
                "- Read and search actual source files with `read_file`, `list_dir`, `search_files` (grep), and `find_files` (glob) before acting. Prefer documented paths/references over broad scans; avoid repeatedly searching already inspected directories and loading unrelated modules.",
                "- Documentation can be stale after repository changes; source code is authoritative. If exploration reveals missing relationships or locations, report them and refresh with `/map refresh` or `/map`.",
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
        module_lookup: Mapping[str, ModuleRecord] | None = None,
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
            "## Related locations",
            "",
            *_bullets(
                [
                    (
                        f"`{ref}` - module at `{module_lookup[ref].path}` (doc `{module_lookup[ref].doc or '(none)'}`)"
                        if module_lookup and ref in module_lookup
                        else f"`{ref}` - referenced file or directory"
                    )
                    for ref in module.references[:24]
                ],
                empty="- (none recorded; expand exploration with `list_dir`, `search_files`, or `find_files`)",
            ),
            "",
            "## Referenced by",
            "",
            *_bullets(
                [
                    (
                        f"`{ref}` - module at `{module_lookup[ref].path}` (doc `{module_lookup[ref].doc or '(none)'}`)"
                        if module_lookup and ref in module_lookup
                        else f"`{ref}`"
                    )
                    for ref in module.referenced_by[:20]
                ],
                empty="- (none recorded yet)",
            ),
            "",
            "## Navigation",
            "",
            "- Use Related locations and Referenced by to continue into other folders when this module does not contain enough context; verify findings in source.",
            "- If documentation is insufficient or missing a relationship, explore progressively with `list_dir`, `search_files`, and `find_files`, and refresh with `/map refresh` or `/map`.",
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
