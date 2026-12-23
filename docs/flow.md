# Flow and Project Structure

This page explains how Pico is put together and what happens from the moment you type `pico` until a turn finishes. Deeper references live in separate files:

| Document | Covers |
| --- | --- |
| [agent-loop.md](agent-loop.md) | The model/tool loop, termination, cancellation, streaming client, retries. |
| [compaction.md](compaction.md) | System prompt assembly, history format, token estimation, context trimming. |
| [tools.md](tools.md) | Every tool's schema, limits, approvals, and error behaviour. |
| [configuration.md](configuration.md) | All config fields, environment variables, and CLI flags. |
| [development.md](development.md) | uv workflow, test layout, and how to extend Pico. |

## Project structure

```text
pico/
├── pico.py                     # Main entry point: CLI, startup, banner, one-shot, REPL launch
├── pyproject.toml              # Package metadata, dependencies, dev group, `pico` script
├── uv.lock                     # Locked dependency graph (managed by uv)
├── pico.example.json           # Example configuration with every field
├── .env.example                # Template for the gitignored .env (API key only)
├── PICO.md                     # Instructions Pico loads when working on this repo
├── README.md                   # User-facing overview and quick start
├── .gitignore                  # Ignores .venv, caches, local .pico config, env files
├── pico_core/
│   ├── __init__.py             # __version__
│   ├── errors.py               # PicoError, ConfigError, PlanError, ToolError, LLMError
│   ├── config.py               # Config dataclass, layered loading, env parsing, validation
│   ├── codebase.py             # .gitignore-aware discovery, PICO.md loading, binary detection
│   ├── planner.py              # TodoItem, Plan, atomic todo validation
│   ├── prompts.py              # System prompt sections and assembly
│   ├── context.py              # History storage, message serialization, compaction
│   ├── permissions.py          # ApprovalRequest, approvers, PermissionManager
│   ├── llm.py                  # LLMProvider ABC, OpenAICompatibleProvider, SSE, retries
│   ├── agent.py                # Agent.run_turn and tool dispatch
│   ├── ui.py                   # NullUI and RichUI (streaming, panels, approvals, summaries)
│   ├── repl.py                 # prompt_toolkit session, bottom toolbar, slash commands
│   └── tools/
│       ├── __init__.py         # build_default_registry() with all eight tools
│       ├── base.py             # Tool, ToolResult, ToolContext, ToolRegistry, validators, path sandbox
│       ├── files.py            # read_file, write_file, edit_file, list_dir, search_files
│       ├── web_search.py       # web_search tool + SearchProvider/DuckDuckGoProvider (ddgs)
│       ├── shell.py            # run_shell
│       └── plan_tool.py        # update_plan
├── docs/
│   ├── flow.md                 # This file
│   ├── agent-loop.md           # Agent loop, streaming, retries, cancellation
│   ├── compaction.md           # Context budget and compaction
│   ├── tools.md                # Tool reference
│   ├── configuration.md        # Config / env / CLI reference
│   └── development.md          # Development, tests, extension guides
└── tests/
    ├── helpers.py              # FakeUI, FakeProvider, scripted approvers, factories
    ├── test_config.py          # Layering, env parsing, validation, masking
    ├── test_codebase.py        # .gitignore discovery, limits, PICO.md, binary detection
    ├── test_planner.py         # Todo validation and progress
    ├── test_context_permissions.py  # Approvals and context compaction
    ├── test_tools_files.py     # File tool behaviours and edge cases
    ├── test_tools_web_search.py # web_search args, URL safety, errors, ddgs mocking
    ├── test_tools_shell_plan.py     # Shell execution, timeout, env scrub, update_plan
    ├── test_llm.py             # Payload, headers, SSE parsing, retries, errors
    ├── test_agent.py           # Loop, termination, cancellation, plan mode, todos
    ├── test_repl_ui.py         # RichUI rendering and slash commands
    └── test_e2e.py             # Subprocess runs against a local mock OpenCode server
```

Dependency direction is one-way: `pico.py` → `pico_core.repl` / `pico_core.agent` → `pico_core.llm`, `pico_core.context`, `pico_core.tools`, `pico_core.permissions`; `ui.py` only consumes data models from `permissions.py` and `planner.py`. Nothing in the core prints directly to stdout; presentation goes through the UI callback object.

## The big picture

```text
                 ┌─────────────────── terminal / user ───────────────────┐
                 │  pico.py  ──►  RichUI (output) + PromptSession (input) │
                 └──────────────┬────────────────────────────────────────┘
                                │ Agent.run_turn(text)
                                ▼
                 ┌──────────────────────────────────────┐
                 │ Agent (agent.py)                     │
                 │  ┌───────────────────────────────┐   │
                 │  │ loop: model → tools → model   │   │
                 │  └───────────────────────────────┘   │
                 └───┬──────────────┬───────────────┬───┘
                     │              │               │
        build_messages()     execute tools     UI callbacks
                     │              │               │
                     ▼              ▼               ▼
        ┌─────────────────┐  ┌───────────────┐  streaming text/reasoning,
        │ ContextManager  │  │ ToolRegistry  │  tool start/end, todos,
        │ system+history  │  │ 8 tools       │  approvals, summaries
        └────────┬────────┘  └───────┬───────┘
                 │                   │ PermissionManager.require()
                 │ messages+tools    │ asks the human for mutations
                 ▼                   ▼
        ┌──────────────────────────────────────┐
        │ OpenAICompatibleProvider (llm.py)    │
        │ HTTP POST /chat/completions, SSE     │
        └──────────────────┬───────────────────┘
                           │  HTTPS + Bearer key + x-opencode-session
                           ▼
        ┌────────────────────────────────────────────────────────┐
        │ OpenCode Go API: https://opencode.ai/inference/go/openai/v1 │
        │ Model: deepseek-v4.1-flash (DeepSeek V4.1 Flash 1214)       │
        └────────────────────────────────────────────────────────┘
```

## Step-by-step: from command line to exit

### 1. Process start and argument parsing

`pico.py`:

- Builds an `argparse` parser with an optional positional `prompt` (nargs `*`, joined with spaces) and flags for workspace, config, model, provider, base URL, approval policy, Plan mode, reasoning display, `--check`, and `--version`.
- `--version` prints `pico 0.1.0` and exits without loading anything else.

### 2. Workspace resolution

`_resolve_workspace` picks `--cwd/-C` or the current process directory, resolves it (following symlinks), and requires an existing directory. Errors become a startup error panel and exit code `2`.

The resolved workspace is the root for all file tools, shell commands, `.gitignore` evaluation, project config, `PICO.md`, and the project snapshot.

### 3. Configuration assembly

`load_config(workspace, explicit_path=args.config, overrides=<CLI flags>)` layers:

1. Built-in defaults (DeepSeek V4.1 Flash 1214, OpenCode Go endpoint, reasoning effort omitted so the model default applies, approval `ask`, etc.).
2. `~/.config/pico/config.json` if present.
3. `<workspace>/.pico/config.json` if present.
4. `--config FILE` if given (must exist).
5. `PICO_*` environment variables (non-empty values only).
6. CLI flags.

Unknown keys, bad JSON, wrong types, invalid URLs, or invalid ranges raise `ConfigError`. `validate_config` normalizes values in place (strips names, lowercases provider/approval, maps reasoning `none/off` to `None`, converts `extra_ignore_dirs` to a tuple, drops blank ignore entries). Any config error prints a red "Configuration error" panel and exits `2`.

### 4. API key check

During `load_config`, the API key is resolved once (first non-empty wins): explicit `config.api_key` from config files, then the real environment variable named by `api_key_env` (default `OPENCODE_API_KEY`), then `<workspace>/.env`, then `~/.config/pico/.env`. The value is stored in memory on `config.api_key`. Empty `.env` values count as unset, so a blank workspace entry falls through to the user-level `.env`.

Only the variable named by `api_key_env` is read from `.env`; `PICO_*` settings and other values there are ignored and never merged into `os.environ`. This prevents a repository's `.env` from changing the base URL or approval policy. If no source yields a key, Pico prints an "OpenCode API key required" panel with `.env` and environment setup instructions and exits `2`. No network call is made yet.

### 5. Workspace scan

`scan_workspace(workspace, ignore_dirs=config.extra_ignore_dirs)`:

- Walks the workspace with `pathspec`-based `.gitignore` support (details in [compaction.md](compaction.md) and [tools.md](tools.md)).
- Skips default heavy/internal directories and anything named in `extra_ignore_dirs`.
- Stops collecting at 5,000 files (`truncated = True` if more exist).
- Loads `PICO.md` / `pico.md` up to 24,000 characters and records its filename.

The result is a `CodebaseInfo` used by the banner, system prompt, and `--check`.

### 6. Early exits: `--check` and missing TTY

- `--check` prints a table (model, base URL, key status, workspace, mode, approvals, file count, `PICO.md`) and returns `0`, without creating a provider or calling the API.
- With no positional prompt and stdin not a TTY, Pico prints "Nothing to do" with an example one-shot command and returns `2`.

### 7. Building the runtime

For normal runs:

```text
RichUI(show_reasoning=config.show_reasoning)
InteractiveApprover(ui)
PermissionManager(config.approval, approver)
create_provider(config, on_retry=ui.on_retry)   # OpenAICompatibleProvider
build_default_registry(search_provider=None)   # 8 Tool objects (injectable search provider)
Agent(config, workspace, provider, registry, permissions, ui, codebase, plan_mode)
```

`Agent.__init__` creates:

- a fresh `Plan`;
- a `ContextManager` bound to the codebase snapshot, plan, config, and plan mode;
- a `ToolContext` (workspace, config, permissions, plan, UI) passed to every tool handler.

### 8. One-shot mode

If a prompt was provided:

```text
result = agent.run_turn(prompt_text)
```

- `complete` → exit `0`.
- `max_steps` → warning already printed by the agent; exit `1`.
- `cancelled` → prints "Cancelled."; exit `130`.
- `LLMError` → red error panel with the hint; exit `1`.
- Unexpected exception → friendly error panel (traceback only when `PICO_DEBUG` is set); exit `1`.

The provider is closed in `finally`.

### 9. Interactive mode

Otherwise Pico prints the welcome banner and enters `run_repl(agent, ui)`:

1. A `PromptSession` is created with `FileHistory` at `~/.config/pico/history` (or `PICO_HISTORY`), auto-suggest from history, and a bottom toolbar returning `mode | model | approval policy | todos completed/total`.
2. The prompt `pico > ` is green in Act mode and yellow in Plan mode.
3. At idle:
   - Ctrl+D (EOF) or `/exit` / `/quit` → "Bye." and exit `0`.
   - First Ctrl+C → warning; second consecutive Ctrl+C → exit `0`.
   - Empty input → next prompt.
4. Lines starting with `/` go to `_handle_command`:
   - Most commands are handled locally and return `("handled", None)`.
   - `/exit` and `/quit` return `("exit", None)`.
   - `/plan <task>` enables Plan mode and returns `("send", task)` so the task becomes a normal turn.
5. Normal lines go to `_run_turn(agent, ui, text)`:
   - `LLMError` → `ui.error(message, hint)`; the REPL stays alive.
   - Unexpected errors → friendly panel; traceback only with `PICO_DEBUG`.
   - `result.stop_reason == "cancelled"` → `ui.warn("Cancelled.")`.
   - Otherwise the stream, tool lines, todo panels, and the token/time summary have already been rendered through callbacks.
6. Loop back to the prompt.

In both modes the provider is closed when Pico exits.

## What happens inside a normal turn

This is the common path; the exhaustive rules are in [agent-loop.md](agent-loop.md).

```text
User: "Fix the failing test in tests/test_math.py and run pytest"

1. context.add_user(text)
2. Agent calls provider.stream_chat(messages, tools):
     messages = [system prompt] + history
     tools    = schemas for all tools allowed in the current mode
     stream   = reasoning deltas → muted "let me cook" block
                content deltas   → "Pico" answer block
                tool_calls       → collected silently
3. Model responds with tool call update_plan(todos=[...]):
     history += assistant(tool_calls=[call_1])
     update_plan executes (no approval), plan updates
     UI renders "Todos 0/3 completed"
     history += tool(call_1, "Todo list updated (0/3 completed): ...")
4. Next model request includes the tool result and the updated system prompt.
   Model responds with read_file(path="tests/test_math.py"):
     history += assistant(tool_calls=[call_2])
     read_file executes (no approval)
     UI prints tool start + result
     history += tool(call_2, numbered lines)
5. Next request. Model responds with edit_file(path=..., old_text=..., new_text=...):
     history += assistant(tool_calls=[call_3])
     handler builds a unified diff, calls permissions.require():
       UI shows the approval panel with the diff; user presses y / n / a
     if allowed: file written, history += tool(call_3, "Edited ...")
     if denied: history += tool(call_3, "Permission denied: ...")
6. Next request. Model marks todo 1 completed, todo 2 in_progress (update_plan).
   UI re-renders the todo panel.
7. Model calls run_shell(command="pytest -q tests/test_math.py"):
     approval panel shows command + cwd; on approval pytest runs in the workspace
     stdout+stderr captured, exit code recorded, output capped at ~30k chars
     history += tool(call_7, "Exit code: 0\n...")
8. Model marks remaining todos completed (update_plan), then replies with a
   final assistant message and no tool calls:
     history += assistant(content="...", reasoning_content="...")
     finish_reason == "stop" → complete
     UI prints the summary footer: steps · elapsed · tokens
9. Prompt returns. Context is kept for the next user message (until /clear).
```

If the model keeps calling tools until `max_steps` (30 by default) is reached, Pico stops and asks the user to send another message rather than looping forever.

## Where each responsibility lives

| Question | Module | Key entry points |
| --- | --- | --- |
| How are flags parsed and startup wired? | `pico.py` | `build_parser`, `main`, `_print_banner`, `_print_check` |
| How does a turn advance? | `pico_core/agent.py` | `Agent.run_turn`, `Agent._execute_tool`, `Agent._ensure_tool_results` |
| What is sent to OpenCode and how is the stream read? | `pico_core/llm.py` | `OpenAICompatibleProvider.stream_chat`, `_stream_once`, `_ResponseAccumulator` |
| How are settings merged and validated? | `pico_core/config.py` | `load_config`, `validate_config`, `Config` |
| How is history stored and trimmed? | `pico_core/context.py` | `ContextManager.build_messages`, `_compact`, `split_turns` |
| What does the model get told? | `pico_core/prompts.py` | `build_system_prompt` |
| How are todos represented? | `pico_core/planner.py` | `Plan.set_items`, `Plan.render_lines`, `Plan.feedback` |
| Who approves mutations? | `pico_core/permissions.py` + `ui.py` | `PermissionManager.require`, `RichUI.render_approval`, `prompt_approval` |
| What can the model do? | `pico_core/tools/` | `build_default_registry`, handlers, schemas, `web_search.py` (`SearchProvider` / `DuckDuckGoProvider`) |
| What does the user see? | `pico_core/ui.py` | `RichUI`, `NullUI` |
| How is interactive input handled? | `pico_core/repl.py` | `run_repl`, `_handle_command`, `_run_turn` |
| What files are known about? | `pico_core/codebase.py` | `iter_project_files`, `discover_files`, `scan_workspace`, `find_pico_md` |

## Data and control flow summary

- **Configuration** flows inward: defaults → files → env → CLI → `Config` → provider, UI, agent, tools.
- **Workspace context** is read once at startup: `CodebaseInfo` (`files`, `truncated`, `pico_md`, `pico_md_path`) feeds the banner and every system prompt.
- **Conversation state** lives in `Agent`: `ContextManager.history`, `Plan`, `plan_mode`, `PermissionManager.session_allowed`, and provider `session_id`. `/clear` resets all of these except `plan_mode` and configuration.
- **Tool permissions** flow through one gate: every mutating handler calls `PermissionManager.require`; the agent itself does not pre-approve anything. Plan mode is enforced separately by hiding schemas and rejecting blocked calls in `_execute_tool`.
- **Events out** go through the UI callback interface, never `print`/`console` in the core:
  - stream: `on_stream_start` → `on_reasoning_delta` / `on_text_delta` → `on_stream_end`;
  - retries: `on_retry`;
  - tools: `on_tool_start` → `on_tool_end`;
  - planning: `on_todos_updated`;
  - turn end: `turn_summary`.
- **Errors** are separated: configuration errors stop startup (`2`); model errors use `LLMError` with hints (retried when safe); tool errors are values returned to the model; plan validation errors become `ToolError`s; unexpected tool exceptions become tool results with `summary="tool failed"` so the loop can recover.

### Terminal output safety

`RichUI` reads the output stream encoding and passes dynamic text through `safe_text` before rendering, so Unicode from model output, paths, or diffs cannot crash a legacy Windows/cp1252 console. When the stream cannot encode the preferred glyphs or rounded box characters, icons fall back to ASCII (`*`, `+`, `x`, `->`) and panels use `box.ASCII`. The `prompt_toolkit` style uses only valid color names (`ansigreen`, `ansiyellow`, `#1f2937`, `#9ca3af`). `pico._startup_error` applies the same sanitization for early errors. Regression tests cover a strict cp1252 buffer and prompt-style construction.

## Startup, one-shot, and exit codes at a glance

| Situation | Output | Exit code |
| --- | --- | --- |
| `pico --version` | `pico 0.1.0` | `0` |
| `pico --check` with config and key | "pico 0.1.0 is ready" table | `0` |
| Bad config / bad workspace | "Configuration error" panel (stderr) | `2` |
| Missing API key | "OpenCode API key required" panel (stderr) | `2` |
| No prompt and stdin not a TTY | "Nothing to do" panel (stderr) | `2` |
| One-shot turn completes | streamed output + summary | `0` |
| One-shot hits `max_steps` | warning + summary | `1` |
| One-shot `LLMError` / unexpected error | error panel | `1` |
| One-shot cancelled by Ctrl+C | "Cancelled." | `130` |
| Interactive `/exit`, `/quit`, Ctrl+D, double Ctrl+C | "Bye." | `0` |

## Next reads

- [agent-loop.md](agent-loop.md) — details of the loop, provider streaming, retries, termination, cancellation invariants.
- [compaction.md](compaction.md) — why the system prompt is rebuilt each step and how history is trimmed.
- [tools.md](tools.md) — tool contracts and safety rules.
- [configuration.md](configuration.md) — full settings reference.
- [development.md](development.md) — how to run, test, and extend the project.
