from __future__ import annotations

from pathlib import Path

import pytest

from pico_core.errors import ToolError
from pico_core.permissions import ApprovalDecision
from pico_core.tools.files import edit_file, find_files, list_dir, read_file, search_files, write_file
from tests.helpers import RecordingApprover, make_ctx


def test_read_file_full_range_and_empty(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("one\ntwo\nthree\n", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    ctx = make_ctx(tmp_path)

    result = read_file({"path": "a.txt"}, ctx)
    assert result.ok is True
    assert "a.txt (lines 1-3 of 3):" in result.content
    assert "1 | one" in result.content
    assert "3 | three" in result.content
    assert result.summary == "a.txt · lines 1-3"

    ranged = read_file({"path": "a.txt", "start_line": 2, "end_line": 2}, ctx)
    assert "lines 2-2 of 3" in ranged.content
    assert "2 | two" in ranged.content
    assert "one" not in ranged.content
    assert ranged.summary == "a.txt · lines 2-2"

    empty = read_file({"path": "empty.txt"}, ctx)
    assert empty.ok is True
    assert "(empty file)" in empty.content


def test_read_file_default_limit_and_clamping(tmp_path: Path) -> None:
    (tmp_path / "many.txt").write_text("\n".join(f"line {i}" for i in range(1, 301)) + "\n", encoding="utf-8")
    ctx = make_ctx(tmp_path)

    first = read_file({"path": "many.txt"}, ctx)
    assert "lines 1-250 of 300" in first.content
    assert "250 | line 250" in first.content
    assert "251 | line 251" not in first.content

    page = read_file({"path": "many.txt", "start_line": 251, "end_line": 999}, ctx)
    assert "lines 251-300 of 300" in page.content
    assert "300 | line 300" in page.content

    capped = read_file({"path": "many.txt", "start_line": 1, "end_line": 900}, ctx)
    assert "lines 1-300 of 300" in capped.content


def test_read_file_errors(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("one\ntwo\n", encoding="utf-8")
    (tmp_path / "binary.bin").write_bytes(b"abc\x00def")
    (tmp_path / "latin.txt").write_bytes(b"caf\xe9")
    outside = tmp_path.parent / "outside_pico_test.txt"
    outside.write_text("secret\n", encoding="utf-8")
    sub = tmp_path / "dir"
    sub.mkdir()
    ctx = make_ctx(tmp_path)

    try:
        cases = [
            ({"path": "missing.txt"}, "does not exist"),
            ({"path": "dir"}, "Not a file"),
            ({"path": "../outside_pico_test.txt"}, "outside the workspace"),
            ({"path": str(outside)}, "outside the workspace"),
            ({"path": "binary.bin"}, "binary"),
            ({"path": "latin.txt"}, "binary"),
            ({"path": "a.txt", "start_line": 5}, "past the end"),
            ({"path": "a.txt", "start_line": 2, "end_line": 1}, "greater than or equal"),
            ({"path": "a.txt", "start_line": 0}, ">= 1"),
            ({"path": "a.txt", "bogus": 1}, "Unknown argument"),
            ({}, "required"),
            ({"path": "   "}, "cannot be empty"),
        ]
        for args, fragment in cases:
            with pytest.raises(ToolError, match=fragment):
                read_file(args, ctx)
    finally:
        outside.unlink(missing_ok=True)


def test_read_file_too_large(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_bytes(b"a" * 100)
    ctx = make_ctx(tmp_path)
    import pico_core.tools.files as files_module

    original = files_module.READ_MAX_BYTES
    files_module.READ_MAX_BYTES = 50
    try:
        with pytest.raises(ToolError, match="too large"):
            read_file({"path": "big.txt"}, ctx)
    finally:
        files_module.READ_MAX_BYTES = original


def test_write_file_creates_and_overwrites_with_approval(tmp_path: Path) -> None:
    approver = RecordingApprover()
    ctx = make_ctx(tmp_path, approver=approver)

    created = write_file({"path": "notes/new.txt", "content": "hello\nworld\n"}, ctx)
    assert created.ok is True
    assert created.summary == "wrote notes/new.txt"
    assert (tmp_path / "notes" / "new.txt").read_text(encoding="utf-8") == "hello\nworld\n"
    assert len(approver.requests) == 1
    request = approver.requests[0]
    assert request.tool == "write_file"
    assert request.action == "Create notes/new.txt"
    assert "+hello" in request.preview

    overwritten = write_file({"path": "notes/new.txt", "content": "changed\n"}, ctx)
    assert overwritten.ok is True
    assert (tmp_path / "notes" / "new.txt").read_text(encoding="utf-8") == "changed\n"
    assert len(approver.requests) == 2
    assert approver.requests[1].action == "Overwrite notes/new.txt"
    assert "-hello" in approver.requests[1].preview
    assert "+changed" in approver.requests[1].preview

    unchanged = write_file({"path": "notes/new.txt", "content": "changed\n"}, ctx)
    assert unchanged.ok is True
    assert "No change" in unchanged.content
    assert len(approver.requests) == 2  # no approval needed for a no-op


def test_write_file_empty_content_and_binary_overwrite(tmp_path: Path) -> None:
    approver = RecordingApprover()
    ctx = make_ctx(tmp_path, approver=approver)
    empty = write_file({"path": "empty.txt", "content": ""}, ctx)
    assert empty.ok is True
    assert (tmp_path / "empty.txt").read_bytes() == b""

    (tmp_path / "blob.bin").write_bytes(b"\x00\x01\x02")
    replaced = write_file({"path": "blob.bin", "content": "now text\n"}, ctx)
    assert replaced.ok is True
    assert (tmp_path / "blob.bin").read_text(encoding="utf-8") == "now text\n"
    assert "binary" in approver.requests[-1].preview


def test_write_file_denied_or_blocked(tmp_path: Path) -> None:
    from tests.helpers import ScriptedApprover

    approver = ScriptedApprover([ApprovalDecision.DENY])
    ctx = make_ctx(tmp_path, approver=approver)
    denied = write_file({"path": "no.txt", "content": "nope\n"}, ctx)
    assert denied.ok is False
    assert "Permission denied" in denied.content
    assert denied.summary == "denied"
    assert not (tmp_path / "no.txt").exists()
    assert len(approver.requests) == 1

    with pytest.raises(ToolError, match="outside the workspace"):
        write_file({"path": "../escape.txt", "content": "x"}, ctx)
    assert len(approver.requests) == 1  # rejected before asking

    (tmp_path / "adir").mkdir()
    with pytest.raises(ToolError, match="is a directory"):
        write_file({"path": "adir", "content": "x"}, ctx)
    with pytest.raises(ToolError, match="Unknown argument"):
        write_file({"path": "x.txt", "content": "x", "extra": True}, ctx)


def test_edit_file_replaces_unique_text_and_preserves_crlf(tmp_path: Path) -> None:
    (tmp_path / "crlf.txt").write_bytes(b"line1\r\nline2\r\nline3\r\n")
    approver = RecordingApprover()
    ctx = make_ctx(tmp_path, approver=approver)

    result = edit_file(
        {"path": "crlf.txt", "old_text": "line1\nline2", "new_text": "line1\nchanged\nline2"},
        ctx,
    )
    assert result.ok is True
    assert result.summary == "edited crlf.txt"
    assert "replaced 1 occurrence" in result.content
    assert (tmp_path / "crlf.txt").read_bytes() == b"line1\r\nchanged\r\nline2\r\nline3\r\n"
    assert approver.requests[0].tool == "edit_file"
    assert "+changed" in approver.requests[0].preview
    assert "line1" in approver.requests[0].preview


def test_edit_file_replace_all_and_deletion(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("foo bar foo\nfoo\n", encoding="utf-8")
    ctx = make_ctx(tmp_path)

    single_error = None
    try:
        edit_file({"path": "a.txt", "old_text": "foo", "new_text": "baz"}, ctx)
    except ToolError as exc:
        single_error = str(exc)
    assert single_error is not None and "matched 3 times" in single_error
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "foo bar foo\nfoo\n"

    result = edit_file({"path": "a.txt", "old_text": "foo", "new_text": "baz", "replace_all": True}, ctx)
    assert result.ok is True
    assert "replaced 3 occurrences" in result.content
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "baz bar baz\nbaz\n"

    deleted = edit_file({"path": "a.txt", "old_text": "baz bar baz\n", "new_text": ""}, ctx)
    assert deleted.ok is True
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "baz\n"


def test_edit_file_errors_noops_and_denial(tmp_path: Path) -> None:
    from tests.helpers import ScriptedApprover

    (tmp_path / "a.txt").write_text("hello world\n", encoding="utf-8")
    denied_approver = ScriptedApprover([ApprovalDecision.DENY])
    ctx = make_ctx(tmp_path, approver=denied_approver)

    unchanged = edit_file({"path": "a.txt", "old_text": "hello", "new_text": "hello"}, ctx)
    assert unchanged.ok is True
    assert "No change" in unchanged.content
    assert len(denied_approver.requests) == 0

    denied = edit_file({"path": "a.txt", "old_text": "hello", "new_text": "bye"}, ctx)
    assert denied.ok is False
    assert "Permission denied" in denied.content
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "hello world\n"

    cases = [
        ({"path": "a.txt", "old_text": "missing", "new_text": "x"}, "was not found"),
        ({"path": "a.txt", "old_text": "   ", "new_text": "x"}, "cannot be empty"),
        ({"path": "missing.txt", "old_text": "x", "new_text": "y"}, "does not exist"),
        ({"path": "a.txt", "old_text": "hello", "new_text": "x", "replace_all": "yes"}, "must be a boolean"),
        ({"path": "a.txt", "old_text": "hello"}, "required"),
    ]
    for args, fragment in cases:
        with pytest.raises(ToolError, match=fragment):
            edit_file(args, ctx)


def test_list_dir(tmp_path: Path) -> None:
    (tmp_path / "src" / "sub").mkdir(parents=True)
    (tmp_path / "src" / "a.py").write_text("12345", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("hidden", encoding="utf-8")
    (tmp_path / ".env").write_text("secret", encoding="utf-8")
    (tmp_path / "empty").mkdir()
    ctx = make_ctx(tmp_path)

    root_listing = list_dir({}, ctx)
    assert root_listing.ok is True
    assert "src/" in root_listing.content
    assert "empty/" in root_listing.content
    assert ".env  (6 B)" in root_listing.content
    assert ".git" not in root_listing.content

    src_listing = list_dir({"path": "src"}, ctx)
    assert "a.py  (5 B)" in src_listing.content
    assert "sub/" in src_listing.content

    empty = list_dir({"path": "empty"}, ctx)
    assert "(empty directory)" in empty.content

    with pytest.raises(ToolError, match="Not a directory"):
        list_dir({"path": "src/a.py"}, ctx)
    with pytest.raises(ToolError, match="Unknown argument"):
        list_dir({"path": ".", "show_hidden": True}, ctx)


def test_search_files_regex_include_ignore_and_limits(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("def hello():\n    return 'Hello World'\n", encoding="utf-8")
    (tmp_path / "src" / "util.py").write_text("HELLO = 1\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Hello\n", encoding="utf-8")
    (tmp_path / "ignored.txt").write_text("hello ignored\n", encoding="utf-8")
    (tmp_path / "blob.bin").write_bytes(b"\x00hello")
    (tmp_path / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    ctx = make_ctx(tmp_path)

    found = search_files({"pattern": "hello"}, ctx)
    assert found.ok is True
    assert "src/app.py:2:" in found.content
    assert "src/util.py:1:" in found.content
    assert "README.md:1:" in found.content
    assert "ignored.txt" not in found.content
    assert "blob.bin" not in found.content
    assert "Found 4 matches" in found.content

    only_py = search_files({"pattern": "hello", "include": "*.py"}, ctx)
    assert "README.md" not in only_py.content
    assert "src/app.py" in only_py.content and "src/util.py" in only_py.content

    scoped = search_files({"pattern": "hello", "path": "src"}, ctx)
    assert "README.md" not in scoped.content
    assert "src/app.py" in scoped.content

    sensitive = search_files({"pattern": "HELLO", "case_sensitive": True}, ctx)
    assert "src/util.py" in sensitive.content
    assert "src/app.py" not in sensitive.content
    assert "README.md" not in sensitive.content

    regex = search_files({"pattern": r"def\s+hello\b", "max_results": 1}, ctx)
    assert "src/app.py:1:" in regex.content
    assert "limit 1 reached" in regex.content

    no_match = search_files({"pattern": "zzz-not-there"}, ctx)
    assert no_match.ok is True
    assert "No matches" in no_match.content
    assert no_match.summary == "0 matches"

    single = search_files({"pattern": "World", "path": "src/app.py"}, ctx)
    assert "src/app.py:2:" in single.content


def test_find_files_globs_scoping_ignore_and_limits(tmp_path: Path) -> None:
    (tmp_path / "src" / "nested").mkdir(parents=True)
    (tmp_path / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src" / "util.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "src" / "nested" / "deep.py").write_text("z = 3\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Readme\n", encoding="utf-8")
    (tmp_path / "ignored.py").write_text("ignored\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "hidden.py").write_text("hidden\n", encoding="utf-8")
    ctx = make_ctx(tmp_path)

    py_files = find_files({"pattern": "*.py"}, ctx)
    assert py_files.ok is True
    assert "src/app.py" in py_files.content
    assert "src/util.py" in py_files.content
    assert "src/nested/deep.py" in py_files.content
    assert "ignored.py" not in py_files.content
    assert ".git/hidden.py" not in py_files.content
    assert "Found 3 files" in py_files.content

    nested = find_files({"pattern": "src/**/*.py"}, ctx)
    assert "src/app.py" in nested.content
    assert "src/util.py" in nested.content
    assert "src/nested/deep.py" in nested.content
    assert "README.md" not in nested.content

    scoped = find_files({"pattern": "*.py", "path": "src"}, ctx)
    assert "src/app.py" in scoped.content
    assert "README.md" not in scoped.content and "docs" not in scoped.content

    single = find_files({"pattern": "README.md"}, ctx)
    assert "Found 1 file" in single.content and "README.md" in single.content

    limited = find_files({"pattern": "*.py", "max_results": 1}, ctx)
    assert "limit 1 reached" in limited.content
    assert limited.summary == "1 file"

    no_match = find_files({"pattern": "*.rs"}, ctx)
    assert no_match.ok is True
    assert "No files matching" in no_match.content
    assert no_match.summary == "0 files"

    with pytest.raises(ToolError, match="required"):
        find_files({}, ctx)
    with pytest.raises(ToolError, match="Unknown argument"):
        find_files({"pattern": "*.py", "glob": "*.py"}, ctx)
    with pytest.raises(ToolError, match="must be >= 1"):
        find_files({"pattern": "*.py", "max_results": 0}, ctx)
    with pytest.raises(ToolError, match="must be <= 500"):
        find_files({"pattern": "*.py", "max_results": 501}, ctx)
    with pytest.raises(ToolError, match="does not exist"):
        find_files({"pattern": "*.py", "path": "missing"}, ctx)


def test_search_files_errors(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    ctx = make_ctx(tmp_path)
    with pytest.raises(ToolError, match="Invalid regular expression"):
        search_files({"pattern": "("}, ctx)
    with pytest.raises(ToolError, match="does not exist"):
        search_files({"pattern": "x", "path": "missing"}, ctx)
    with pytest.raises(ToolError, match=">= 1"):
        search_files({"pattern": "x", "max_results": 0}, ctx)
    with pytest.raises(ToolError, match="Unknown argument"):
        search_files({"pattern": "x", "glob": "*.py"}, ctx)
    with pytest.raises(ToolError, match="required"):
        search_files({}, ctx)
