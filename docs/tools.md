# Tools

Pico exposes seven tools to the model as OpenAI function-calling definitions. All tool implementations live in `pico_core/tools/` and are registered by `build_default_registry()`.

| Tool | Mutating | Allowed in Plan mode | Needs approval | Handler file |
| --- | --- | --- | --- | --- |
| [`read_file`](#read_file) | No | Yes | No | `tools/files.py` |
| [`write_file`](#write_file) | **Yes** | No | **Yes** | `tools/files.py` |
| [`edit_file`](#edit_file) | **Yes** | No | **Yes** | `tools/files.py` |
| [`list_dir`](#list_dir) | No | Yes | No | `tools/files.py` |
| [`search_files`](#search_files) | No | Yes | No | `tools/files.py` |
| [`run_shell`](#run_shell) | **Yes** | No | **Yes** | `tools/shell.py` |
| [`update_plan`](#update-plan) | No | Yes | No | `tools/plan_tool.py` |

Schemas are sent in that stable order. In Plan mode, `write_file`, `edit_file`, and `run_shell` are not sent at all; if the model calls one anyway, `Agent._execute_tool` rejects it before the handler runs.

---

## How tool calling works

1. The provider's tool schemas are sent with each request:
   ```json
   {
     "type": "function",
     "function": {
       "name": "read_file",
       "description": "Read a UTF-8 text file ...",
       "parameters": {"type": "object", "properties": {...}, "required": ["path"], "additionalProperties": false}
     }
   }
   ```
2. The model streams `tool_calls[]`; fragments are assembled by index into `ToolCall(id, name, arguments, raw_arguments, parse_error)`.
3. `ToolRegistry.get(name)` looks up the handler. The agent prints a tool-start line, validates, and calls `handler(args, ctx)`.
4. A handler returns `ToolResult(content, ok, summary)`:
   - `content` is what the model receives as the `tool` message (complete text).
   - `ok` and `summary` are for UI/telemetry; they are not sent separately.
5. Expected failures raise `ToolError(message)`. The agent converts that to `content="Error: <message>"`, `ok=False`, with the message as the UI summary (first 90 chars). Unexpected exceptions become `Error: <Type>: <message>` with `summary="tool failed"`.
6. `PermissionManager.require(ApprovalRequest(...))` is called **inside** each mutating handler, after building the diff/command and before any side effect. Denials return a normal `ToolResult` with `ok=False, summary="denied"` and a "Permission denied" message for the model.

### Shared argument rules

All handlers use validators from `tools/base.py`:

- `args` must be a JSON object; unknown top-level arguments raise `ToolError("Unknown argument(s): ...")`.
- Required strings must be present, non-empty (unless whitespace is explicitly allowed, as with `write_file.content` / `edit_file.new_text`), and of the right type.
- Integer/number/boolean options are type-checked (booleans are not accepted as integers); bounds are enforced where listed below.
- JSON parsing errors detected by the provider become `ToolCall.parse_error`; the handler is never called, and the model sees:
  `Error: could not parse arguments for <name>: <error>. Pass a valid JSON object that matches the tool schema.`

### Shared path rules

Every path parameter goes through `resolve_workspace_path`:

1. The raw value must be a non-empty string. `~` is expanded.
2. Relative paths are joined to the resolved workspace; absolute paths are allowed only if they resolve inside the workspace.
3. `Path.resolve()` follows symlinks, then the result must be inside the workspace (`relative_to`). Otherwise:
   `ToolError("Path '<raw>' is outside the workspace (<resolved workspace>).")`
4. `must_exist=True` adds `Path does not exist: '<raw>'`.
5. `allow_root=False` rejects the workspace directory itself for file-only tools.
6. File tools return paths relative to the workspace in messages (POSIX separators, `.` for the root).

`run_shell` has no path argument: commands always run with `cwd` set to the resolved workspace.

### Shared limits

| Limit | Value | Where |
| --- | --- | --- |
| Readable file size | 2,000,000 bytes | `read_file` |
| Default read window | 250 lines | `read_file` |
| Maximum read lines per call | 500 lines | `read_file` |
| Diff preview lines | 120 diff lines | `write_file`, `edit_file` |
| Directory listing entries | 200 | `list_dir` |
| Searched file size cap | 2,000,000 bytes | `search_files` |
| Search result lines | 50 default; 1–200 allowed | `search_files` |
| Search line snippet length | 300 characters | `search_files` |
| Shell output | ~30,000 characters total (20,000 head + marker + 8,000 tail) | `run_shell` |
| Shell timeout | `shell_timeout` default 120 s; explicit range 0.1–600 s | `run_shell` |
| Todo list length | 30 items; 240 characters each | `update_plan` |

---

## read_file

Read a UTF-8 text file and return numbered lines. Read-only; available in Plan mode; no approval.

**Schema**

```json
{
  "type": "object",
  "properties": {
    "path": {"type": "string", "description": "File path relative to the workspace root."},
    "start_line": {"type": "integer", "description": "First line to return (1-based). Defaults to 1.", "minimum": 1},
    "end_line": {"type": "integer", "description": "Last line to return (inclusive).", "minimum": 1}
  },
  "required": ["path"],
  "additionalProperties": false
}
```

**Behaviour**

- Resolves the path inside the workspace and requires an existing regular file (`allow_root=False`).
- Rejects files larger than 2 MB (`... is too large to read safely ...; Use search_files ...`).
- Rejects binary/non-UTF-8 files (`is_binary_file`) and invalid UTF-8 with a clear error.
- Reads with universal newlines and splits into lines (trailing newline does not create an extra empty numbered line).
- `start_line` defaults to 1. `end_line` defaults to `start_line + 249`, capped at `min(total_lines, start_line + 499)`.
- If `end_line < start_line`: `end_line must be greater than or equal to start_line.`
- If `start_line > total_lines`: `start_line N is past the end of <path> (T lines).`
- Output format:
  ```text
  src/app.py (lines 1-3 of 120):
  1 | import os
  2 | ...
  3 | ...
  ```
  Numbers are right-aligned to the width of the last returned line number.
- Empty file: `<rel>: (empty file)`.

**ToolResult summary:** `<rel> · lines <start>-<end>` (or `<rel> · empty`).

**Typical errors:** unknown argument, missing file, directory instead of file, outside workspace, binary/non-UTF-8, too large, bad range.

---

## write_file

Create or completely overwrite a UTF-8 file. **Mutating — requires approval.** Not available in Plan mode.

**Schema**

```json
{
  "type": "object",
  "properties": {
    "path": {"type": "string", "description": "File path relative to the workspace root."},
    "content": {"type": "string", "description": "Complete new contents of the file."}
  },
  "required": ["path", "content"],
  "additionalProperties": false
}
```

**Behaviour**

- Empty `content` is valid (creates/truncates to an empty file); `path` cannot be empty; unknown args are rejected.
- Refuses a target that is an existing directory.
- If the file exists and is UTF-8 text with identical content: returns success `No change: <rel> already has this content.` **without asking for approval**.
- Existing binary/non-UTF-8 files can still be overwritten after approval; the preview says the file will be replaced.
- Creates parent directories on write.
- Writes UTF-8 bytes exactly as supplied: `open("w", encoding="utf-8", newline="")`, so `\n` vs `\r\n` in `content` is preserved literally.
- Approval request:
  - `tool="write_file"`, `target=<rel>`
  - `action`: `Create <rel>` or `Overwrite <rel>`
  - `preview`: unified diff (`--- a/<rel>`, `+++ b/<rel>`, `@@ ... @@`) truncated to 120 diff lines; new empty file shows `(create empty file)`; binary overwrite shows a notice.
- If denied: no write; result `Permission denied: writing <rel> was not approved. Do not retry the same write; adjust your approach or ask the user how to proceed.` (`ok=False`, `summary="denied"`).
- Success result: `Wrote <rel> (N lines, B bytes).`, summary `wrote <rel>`.

**ToolResult summary:** `wrote <rel>`, `unchanged <rel>`, or `denied`.

---

## edit_file

Replace an exact text snippet inside an existing UTF-8 file. **Mutating — requires approval.** Not available in Plan mode.

**Schema**

```json
{
  "type": "object",
  "properties": {
    "path": {"type": "string", "description": "File path relative to the workspace root."},
    "old_text": {"type": "string", "description": "Exact existing text to replace."},
    "new_text": {"type": "string", "description": "Replacement text (may be empty to delete)."},
    "replace_all": {"type": "boolean", "description": "Replace every occurrence instead of requiring a unique match."}
  },
  "required": ["path", "old_text", "new_text"],
  "additionalProperties": false
}
```

**Behaviour**

- Target must exist, be a regular file, be readable as UTF-8, and be inside the workspace (`allow_root=False`).
- `old_text` must not be empty/whitespace-only. `new_text` may be empty (deletion); `replace_all` defaults to `false`.
- **Line endings:** the file is read with `newline=""`. If it contains `\r\n`, CRLF is the target EOL; otherwise LF. Both `old_text` and the file are normalized to `\n` for matching, then the result is converted back to the detected EOL before writing. This lets `old_text` written with `\n` match a CRLF file while preserving CRLF on disk. A file with mixed endings is normalized to CRLF if any `\r\n` was present.
- Match count checks:
  - 0 matches → `old_text was not found in <rel>. Read the file again and copy the exact text, including whitespace.`
  - more than 1 match and `replace_all=false` → `old_text matched N times in <rel>. Add more surrounding context to make it unique, or set replace_all=true.`
- No-op (`old_text` replaced by identical text): returns `No change: <rel> already contains the requested text.` without approval.
- Otherwise builds a unified diff, asks for approval (`tool="edit_file"`, action `Edit <rel> (N replacement[s])`, target `<rel>`, 120-line-truncated preview), and writes the file if allowed.
- Denial: no write; `Permission denied: editing <rel> was not approved. Do not retry the same edit; adjust your approach or ask the user how to proceed.` (`summary="denied"`).
- Success result: `Edited <rel>: replaced N occurrence(s) (+A/-B lines).`, summary `edited <rel>`.

**ToolResult summary:** `edited <rel>`, `unchanged <rel>`, or `denied`.

---

## list_dir

List immediate children of a directory inside the workspace. Read-only; available in Plan mode; no approval.

**Schema**

```json
{
  "type": "object",
  "properties": {
    "path": {"type": "string", "description": "Directory relative to the workspace root. Defaults to '.'."}
  },
  "additionalProperties": false
}
```

**Behaviour**

- `path` defaults to `.`; must exist and be a directory (`Not a directory: <rel>` otherwise).
- Entries are sorted case-insensitively; only `.git` is hidden. Other hidden files such as `.env` are listed as ordinary files.
- Directories are displayed as `name/`; files as `name  (size)` where size is formatted as `B`, `KB` (1 decimal), or `MB` (1 decimal). Symlinks are shown according to `is_dir()`/`stat()` on the link; broken entries fall back to just the name.
- At most 200 entries are listed; more produce `... (N more entries)`.
- Empty directory: `<rel>: (empty directory)`.
- Output header: `<rel> (N entries):`.

**ToolResult summary:** `<shown> entries in <rel>` (or `empty directory`).

---

## search_files

Regex content search over workspace files. Read-only; available in Plan mode; no approval.

**Schema**

```json
{
  "type": "object",
  "properties": {
    "pattern": {"type": "string", "description": "Python regular expression to search for."},
    "path": {"type": "string", "description": "File or directory to search, relative to the workspace root. Defaults to '.'."},
    "include": {"type": "string", "description": "Optional shell-style glob for file names or relative paths, e.g. '*.py'."},
    "max_results": {"type": "integer", "description": "Maximum matching lines to return (1-200). Defaults to 50.", "minimum": 1, "maximum": 200},
    "case_sensitive": {"type": "boolean", "description": "Match case-sensitively. Defaults to false."}
  },
  "required": ["pattern"],
  "additionalProperties": false
}
```

**Behaviour**

- `pattern` is compiled with Python `re`; `0` flags by default (case-insensitive with `re.IGNORECASE` unless `case_sensitive` is true). Invalid regex → `Invalid regular expression in 'pattern': <error>`.
- `path` defaults to `.`, must exist, and may be a file or directory (root allowed).
  - If `path` is a file: only that file is searched, even if `.gitignore` would normally hide it.
  - If `path` is a directory: candidate files come from `iter_project_files(workspace, ignore_dirs=extra_ignore_dirs)` filtered to the directory prefix. `.gitignore` rules (including nested files), skipped directories, `extra_ignore_dirs`, and symlink skipping apply.
- `include` is matched with `fnmatch` against the workspace-relative POSIX path **or** the file name, so `*.py` matches nested Python files and `src/*.ts` works as a path filter. Matching is case-sensitive on POSIX and case-insensitive on Windows (platform `fnmatch` semantics).
- Each candidate file is skipped if:
  - its size exceeds 2,000,000 bytes;
  - `is_binary_file` says it is binary/non-UTF-8;
  - it cannot be opened.
- Files are read with `utf-8` and `errors="replace"`. Matching is per line. Each match becomes:
  `<workspace-relative path>:<1-based line number>: <trimmed line>` with lines longer than 300 characters truncated and suffixed with `...`.
- Stops as soon as `max_results` matches are collected; `limit_reached` adds `(limit M reached)` to the header. Note: reaching the limit exactly is still labelled as reached.
- No matches: `No matches for '<pattern>'` (plus `in <path>` when not the workspace root), summary `0 matches`.
- Matches header: `Found N match(es) for '<pattern>'< (limit M reached)>:`, summary `N match(es)`.

**Typical errors:** missing pattern, invalid regex, non-existent path, `max_results` outside 1–200, unknown argument (`glob` is not accepted; use `include`).

---

## run_shell

Run a shell command in the workspace root. **Mutating — requires approval.** Not available in Plan mode.

**Schema**

```json
{
  "type": "object",
  "properties": {
    "command": {"type": "string", "description": "The shell command to run."},
    "timeout": {
      "type": "number",
      "description": "Optional timeout in seconds (0.1-600). Defaults to the configured shell_timeout.",
      "minimum": 0.1,
      "maximum": 600
    }
  },
  "required": ["command"],
  "additionalProperties": false
}
```

**Shell selection**

- Windows: `pwsh` if found on `PATH`, otherwise `powershell`/`powershell.exe`. Invocation:
  ```text
  <exe> -NoLogo -NoProfile -NonInteractive -OutputFormat Text -EncodedCommand <base64(UTF-16LE(script))>
  ```
  where `script` is the user command followed by:
  ```powershell
  if ($null -ne $LASTEXITCODE) { exit $LASTEXITCODE }
  ```
  `-EncodedCommand` avoids quoting/escaping corruption through `CreateProcess`; the suffix makes PowerShell return the native exit code of the last external command instead of collapsing it to `1`. A command that calls `exit N` itself exits with `N`. Commands are PowerShell syntax (`& "C:\Program Files\...\python.exe" -c "..."` requires `&` when quoted, `$env:NAME` for env vars, etc.).
- Other platforms: `/bin/bash -c <command>` if present, otherwise `/bin/sh -c <command>`.
- The shell starts with no profile/startup file loaded, `cwd=workspace`, `stdin=DEVNULL`, `stdout=PIPE`, `stderr=STDOUT`. A new process group/session is created so the whole tree can be killed.

**Environment**

The child inherits the parent environment except these names are removed:

- `ctx.config.api_key_env` (e.g. `OPENCODE_API_KEY`),
- `OPENCODE_API_KEY` (always),
- `PICO_API_KEY`.

`PICO=1` and `PICO_WORKSPACE=<resolved workspace>` are added. Other environment variables, `.env` files, and files in the workspace remain accessible to approved commands; approval is the security boundary.

**Approval**

`ApprovalRequest(tool="run_shell", action="Run shell command", target=<command>, preview="cwd: <workspace>")`. Denied commands are not executed and return `Permission denied: the command was not approved. Do not retry the same command; adjust your approach or ask the user how to proceed.` (`summary="denied"`).

**Timeout and cancellation**

- `timeout` defaults to `config.shell_timeout` (120 s by default); explicit values must be between 0.1 and 600 s. A configured default above 600 is clamped to 600 for execution.
- On timeout, the whole process tree is killed (`taskkill /F /T /PID` on Windows; `killpg` + `SIGKILL` on POSIX, then `process.kill()`), and Pico reads remaining output for up to 5 seconds.
- On Ctrl+C during execution, the process tree is killed and `KeyboardInterrupt` is re-raised; the agent treats the turn as cancelled.

**Output and results**

Output combines stdout and stderr in arrival order (not guaranteed to be strictly interleaved). If longer than 30,000 characters, Pico keeps the first 20,000, appends `\n... [N characters omitted] ...\n`, and keeps the last 8,000.

| Outcome | `ok` | `content` | `summary` |
| --- | --- | --- | --- |
| Exit code 0 | `True` | `Exit code: 0\n<output or (no output)>` | `exit 0` |
| Non-zero exit | `False` | `Command exited with code N.\n<output or (no output)>` | `exit N` |
| Timeout | `False` | `Command timed out after Xs (exit code N).\n<output or (no output)>` | `timed out after Xs` |
| Approval denied | `False` | permission message | `denied` |
| Start failure | raises `ToolError` | `Error: Could not start shell: ...` | error text |

Non-zero exit codes are returned as a tool result (`ok=False`), not raised, so the model can read the output and adjust (fix tests, retry with different flags, etc.). A successful tool result (`ok=True`) requires exit code 0.

---

## update_plan

Create or replace the visible todo list. Read-only with respect to the workspace; allowed in Plan and Act modes; no approval.

**Schema**

```json
{
  "type": "object",
  "properties": {
    "explanation": {"type": "string", "description": "Optional short note about this update."},
    "todos": {
      "type": "array",
      "description": "The full todo list, in order.",
      "items": {
        "type": "object",
        "properties": {
          "content": {"type": "string", "description": "Short, concrete, verifiable task."},
          "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}
        },
        "required": ["content", "status"],
        "additionalProperties": false
      }
    }
  },
  "required": ["todos"],
  "additionalProperties": false
}
```

**Behaviour**

- Top-level keys allowed: `todos` (required), `explanation` (optional, may be empty, validated as a string, ignored otherwise).
- `Plan.set_items` validates the **entire** new list before changing state:
  - `todos` must be a list; at most 30 items.
  - Each item must be an object with a non-empty string `content`. Content is normalized with `" ".join(content.split())` (collapses whitespace) and capped at 240 characters.
  - `status` must be `pending`, `in_progress`, or `completed` (defaults to `pending` if omitted; `null` is invalid).
  - Only the first `in_progress` item stays `in_progress`; later ones are demoted to `pending` automatically.
  - Empty `todos: []` clears the list.
  - Extra fields inside individual todo objects are ignored; extra top-level arguments are rejected by `check_keys`.
- On validation failure, `PlanError` → `ToolError`; the previous plan and UI stay unchanged.
- On success, `ui.on_todos_updated(plan)` renders the Rich todo panel. The tool result is:
  ```text
  Todo list updated (1/3 completed):
  [x] 1. Inspect project
  [~] 2. Write fix
  [ ] 3. Run tests
  ```
  or `Todo list cleared.` for an empty list.
- `ToolResult.summary` is `todos <completed>/<total>`.

**Prompting contract**

The system prompt asks the model to use `update_plan` for multi-step work: 3–7 verifiable items, exactly one `in_progress`, mark items `completed` promptly, send the full list each time, and finish with everything completed (or explain why an item was blocked). In Plan mode, the plan recorded with `update_plan` is what the user reviews before switching to `/act`.

**Rendering**

RichUI shows a panel titled `Todos  C/T completed` with `✔` completed (dim), `◐` in progress (bold yellow), and `○` pending entries. The interactive prompt toolbar shows `todos C/T`. `/todos` re-renders the panel.

---

## Approval request format

Mutation handlers build this dataclass and pass it to `PermissionManager.require`:

```python
@dataclass
class ApprovalRequest:
    tool: str        # "write_file" | "edit_file" | "run_shell"
    action: str      # e.g. "Edit app.py (1 replacement)" or "Run shell command"
    target: str = "" # relative path, or the shell command
    preview: str = "" # unified diff (file tools) or cwd line (shell)
```

`RichUI.render_approval` renders a yellow bordered panel titled `Approval needed · <action>`, the target in bold, then the preview with colouring (`+` green, `-` red, `@@` cyan, file headers dim). The UI shows at most **80 preview lines**; file-tool previews are already capped at 120 diff lines, so the UI may truncate further and adds `... (N more lines)`.

Prompt answers:

- `y`/`yes` → allow once (`ApprovalDecision.ALLOW`);
- `n`/`no`/empty/EOF → deny (`ApprovalDecision.DENY`);
- `a`/`always` → allow now and add the tool name to `PermissionManager.session_allowed` (`ApprovalDecision.ALLOW_SESSION`), skipping future prompts for that tool for the rest of the session;
- anything else re-prompts;
- non-TTY stdin → warning + denial (never hangs);
- Ctrl+C → propagates as cancellation for the current turn.

`--approval auto` / `/approval auto` bypasses the approver for every mutating tool.

---

## Adding a tool

1. Write a handler `def my_tool(args: dict, ctx: ToolContext) -> ToolResult` in a module under `pico_core/tools/`. Validate arguments with `check_keys` and the typed helpers; resolve paths with `resolve_workspace_path`.
2. If it changes files, starts processes, or otherwise mutates state:
   - call `ctx.permissions.require(ApprovalRequest(...))` before doing anything;
   - mark the `Tool` with `mutating=True`.
3. Set `plan_allowed=False` if Plan mode must not use it.
4. Define the `Tool(name, description, parameters, handler, mutating, plan_allowed)` with a clear description and JSON schema (`additionalProperties: false`), then add it to the list in `build_default_registry()` (`pico_core/tools/__init__.py`).
5. Add unit tests for success, validation errors, outside-workspace paths, and approval behaviour. Add end-to-end coverage if it changes interactive behaviour.
6. Update this file, the README feature table, and `PICO.md` if invariants changed.

See [development.md](development.md) for the uv and test workflow.
