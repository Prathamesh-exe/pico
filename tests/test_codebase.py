from __future__ import annotations

from pathlib import Path

from pico_core.workspace.codebase import (
    PICO_MD_MAX_CHARS,
    discover_files,
    find_pico_md,
    is_binary_file,
    iter_project_files,
    scan_workspace,
)


def _write(root: Path, rel: str, content: str = "x\n") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_discover_files_respects_gitignore_and_skips_defaults(tmp_path: Path) -> None:
    _write(tmp_path, "main.py", "print('hi')\n")
    _write(tmp_path, "debug.log", "ignored\n")
    _write(tmp_path, "important.log", "not ignored\n")
    _write(tmp_path, ".env", "SECRET=1\n")
    _write(tmp_path, "secret.txt", "hidden\n")
    _write(tmp_path, "src/app.py", "x = 1\n")
    _write(tmp_path, "src/cache.tmp", "tmp\n")
    _write(tmp_path, "src/keep.tmp", "keep\n")
    _write(tmp_path, "ignored_dir/file.py", "ignored dir\n")
    _write(tmp_path, "generated/file.py", "extra ignored\n")
    _write(tmp_path, "node_modules/pkg/index.js", "skipped by default\n")
    _write(tmp_path, ".git/config", "skipped by default\n")
    _write(tmp_path, "__pycache__/main.cpython-313.pyc", "binary\n")
    (tmp_path / ".gitignore").write_text(
        "*.log\n!important.log\nsecret.txt\nignored_dir/\n",
        encoding="utf-8",
    )
    (tmp_path / "src" / ".gitignore").write_text("*.tmp\n!keep.tmp\n", encoding="utf-8")

    files = discover_files(tmp_path, ignore_dirs=["generated"])
    assert files == [
        ".env",
        ".gitignore",
        "important.log",
        "main.py",
        "src/.gitignore",
        "src/app.py",
        "src/keep.tmp",
    ]


def test_iter_project_files_limit_and_order(tmp_path: Path) -> None:
    for name in ("b.py", "A.py", "dir/c.py", "dir/a.py"):
        _write(tmp_path, name)
    all_files = list(iter_project_files(tmp_path))
    assert len(all_files) == 4
    assert set(all_files) == {"b.py", "A.py", "dir/c.py", "dir/a.py"}
    assert len(discover_files(tmp_path, limit=2)) == 2
    # discover_files sorts its (limited) result
    assert discover_files(tmp_path) == ["A.py", "b.py", "dir/a.py", "dir/c.py"]


def test_scan_workspace_loads_pico_md_and_handles_truncation(tmp_path: Path) -> None:
    _write(tmp_path, "a.py", "a = 1\n")
    _write(tmp_path, "b.py", "b = 2\n")
    _write(tmp_path, "PICO.md", "# Rules\nUse pytest.\n")

    info = scan_workspace(tmp_path, limit=1)
    assert info.root == tmp_path
    assert len(info.files) == 1
    assert info.truncated is True
    assert info.pico_md == "# Rules\nUse pytest.\n"
    assert info.pico_md_path == "PICO.md"

    full = scan_workspace(tmp_path, limit=10)
    assert full.files == ["a.py", "b.py", "PICO.md"]
    assert full.truncated is False


def test_find_pico_md_missing_and_truncated(tmp_path: Path) -> None:
    assert find_pico_md(tmp_path) == (None, None)
    _write(tmp_path, "PICO.md", "x" * (PICO_MD_MAX_CHARS + 50))
    text, path = find_pico_md(tmp_path)
    assert path == "PICO.md"
    assert text is not None
    assert text.startswith("x" * PICO_MD_MAX_CHARS)
    assert "PICO.md truncated" in text
    assert len(text) < PICO_MD_MAX_CHARS + 200


def test_is_binary_file(tmp_path: Path) -> None:
    _write(tmp_path, "text.txt", "hello world\n")
    _write(tmp_path, "empty.txt", "")
    (tmp_path / "data.bin").write_bytes(b"abc\x00def")
    (tmp_path / "latin.txt").write_bytes(b"caf\xe9")
    assert is_binary_file(tmp_path / "text.txt") is False
    assert is_binary_file(tmp_path / "empty.txt") is False
    assert is_binary_file(tmp_path / "data.bin") is True
    assert is_binary_file(tmp_path / "latin.txt") is True
    assert is_binary_file(tmp_path / "missing.txt") is True
