# Development

Pico is a plain Python package managed entirely with [uv](https://docs.astral.sh/uv/). There is no build step beyond installing the package; the runtime dependencies are `httpx`, `pathspec`, `prompt-toolkit`, and `rich`, with `pytest` in the development dependency group.

## Setup

From the project root (`C:\Users\admin\Desktop\work\dev\pico`):

```powershell
uv sync                 # create .venv, install runtime deps + dev group, refresh uv.lock
uv run pytest -q        # offline test suite
uv run python pico.py --help
uv run pico --version   # editable console-script entry point
```

Install or refresh the global `pico` command:

```powershell
uv tool install --editable .          # first install
uv tool install --editable . --force  # refresh if the command is stale
uv tool list                          # shows pico-agent and its bin path
uv tool dir --bin                     # directory containing pico.exe / pico
```

Make sure the directory printed by `uv tool dir --bin` is on `PATH` (usually `~/.local/bin`). `uv tool uninstall pico-agent` removes the global command.

> **Moved the folder?** `.venv` and tool launchers embed absolute paths. Recreate the environment with `Remove-Item .venv -Recurse -Force; uv sync`, then re-run `uv tool install --editable . --force`.

### Dependency management

```powershell
uv add <package>            # add a runtime dependency (updates pyproject.toml + uv.lock)
uv add --dev <package>      # add to the [dependency-groups] dev group
uv lock                     # refresh the lockfile after editing pyproject.toml
uv sync                     # install exactly what the lockfile says
uv sync --locked            # fail if uv.lock is out of date
```

Runtime dependencies are deliberately few. Add a dependency only when the standard library or an existing package would require substantially more code; mention the reason in the commit/description.

`pyproject.toml` also defines the console script and pytest defaults:

```toml
[project.scripts]
pico = "pico:main"

[tool.setuptools]
py-modules = ["pico"]

[tool.setuptools.packages.find]
include = ["pico_core*"]
```

`pico.py` is installed as a top-level module so the script entry point can be `pico:main` while the internals remain importable as `pico_core.*`.

## Running from source

```powershell
uv run python pico.py --check
uv run python pico.py --approval auto "list the test files"
uv run pico                          # interactive, via editable install
$env:PICO_DEBUG = "1"; uv run python pico.py "..."   # tracebacks for unexpected errors
```

The CLI requires an API key before it will start. The key comes from config `api_key`, a real environment variable named by `api_key_env`, `<workspace>/.env`, or `~/.config/pico/.env`. For a no-network sanity check without a real key:

```powershell
$env:PICO_API_KEY_ENV = "MY_API_KEY"; $env:MY_API_KEY = "dummy"; uv run python pico.py --check
```

`--check` never calls the API; it only validates configuration and prints the resolved values. Test runs isolate `HOME`/`USERPROFILE`, so a developer's real `.env` or environment key never leaks into tests.

## Test suite

All tests are offline and deterministic. No real network requests are made, and no real API key is needed. The suite currently has **228 tests**.

```powershell
uv run pytest -q                      # all tests
uv run pytest tests/test_agent.py -q  # one file
uv run pytest -q -k "cancel and tool" # selected tests
uv run pytest -vv                     # verbose failures
```

| File | Covers |
| --- | --- |
| `tests/helpers.py` | Shared fakes: `FakeUI`, `FakeProvider`, `ScriptedApprover`, `RecordingApprover`, `make_config`, `make_ctx`, `make_response`, `make_call`. |
| `tests/test_config.py` | Defaults, key resolution (env, workspace/user `.env`, config), dotenv parsing and isolation, normalization, invalid values, all file/env/override precedence, strict-file errors, key masking. |
| `tests/test_planner.py` | Todo validation, atomic failures, in-progress normalization, progress, feedback, clearing. |
| `tests/test_codebase.py` | `.gitignore` (root + nested + negation), default skipped dirs, extra ignores, sorting/limits, `PICO.md`, truncation, binary detection. |
| `tests/test_context_permissions.py` | Approval decisions/grants/policies, system prompt sections (`PICO.md`, snapshot, todos, Plan mode), message serialization, token estimate, turn grouping, tool-output clipping, turn dropping, protocol validity, `/clear`-equivalent reset. |
| `tests/test_tools_files.py` | `read_file` ranges/errors, `write_file` create/overwrite/no-op/binary/denial, `edit_file` CRLF handling/ambiguity/replace_all/deletion/no-op/denial, `list_dir`, `search_files` regex/include/ignore/limits/errors. |
| `tests/test_tools_web_search.py` | `web_search` metadata/registration, structured JSON output, defaults/bounds, URL safety validation/filtering (localhost, private/internal hosts, bad schemes), empty results, malformed arguments, timeout/rate-limit/network/provider error mapping, mocked `DDGS` response and error mapping, injected provider. |
| `tests/test_tools_shell_plan.py` | `run_shell` success/cwd, non-zero exit + stderr, denial, API-key stripping, timeout, argument validation; `update_plan` updates/validation. |
| `tests/test_llm.py` | Headers/payload/session rotation, SSE text+reasoning+usage, comments, no `[DONE]` with finish reason, fragmented and invalid tool calls, non-stream JSON, every retry path and no-retry-after-output rule, error hints, unknown provider. |
| `tests/test_agent.py` | Plain turn streaming, tool loop, multiple tool calls, approvals/session grants/auto, Plan mode filtering and blocking, todo progress, unknown/invalid tools, unexpected tool exceptions, `max_steps`, length warning, cancellation during tools/streaming with transcript repair, `LLMError` propagation, reset, web search invoked multiple times across the loop, graceful search failure, web search allowed in Plan mode. |
| `tests/test_repl_ui.py` | Rich streaming output, hidden reasoning, tool/retry/banner/error/todo/approval rendering, cp1252 fallback encoding, valid prompt style, approval prompt inputs and non-TTY denial, slash commands, `_run_turn` error/cancel handling. |
| `tests/test_e2e.py` | Real `pico.py` subprocess against a local `ThreadingHTTPServer`: one-shot write tool + `PICO.md` + headers/payload, Plan mode todo loop, `--check` with project config, `.env` key loading, missing key, retry display. |

### End-to-end test design

`tests/test_e2e.py` starts a local HTTP server on `127.0.0.1` with port `0` (random free port) in a daemon thread. Each request's body and headers are recorded; scripted responses are raw SSE byte streams (or `(status, headers, body)` tuples for error tests). Pico runs as a subprocess with:

- `HOME` and `USERPROFILE` pointed at a temporary directory, isolating user config, user `.env`, and history;
- all inherited `PICO_*`, provider API-key variables, and proxy variables removed;
- a dummy API key variable set unless the test checks the missing-key path;
- `NO_PROXY=127.0.0.1,localhost`, `PYTHONIOENCODING=utf-8`, `NO_COLOR=1`, and a wide `COLUMNS` so Rich output is easy to assert.

This exercises argument parsing, config loading, workspace scanning, the real HTTP client, SSE parsing, the agent loop, approvals (`--approval auto` or Plan mode), Rich UI, and exit codes together without touching the network.

For interactive/manual checks that the automated tests cannot cover (real prompt_toolkit input and terminal rendering), use a disposable project:

```powershell
mkdir $env:TEMP\pico-demo; cd $env:TEMP\pico-demo
# configure api_key_env and put the matching key in .env, or set it in the environment
pico --check
pico
```

## Manual API smoke test (uses your key)

Create `.env` in the current workspace (or put it in `~/.config/pico/.env`) with your configured API key variable, then:

```powershell
uv run python pico.py --check
uv run python pico.py "Reply with exactly: PONG"
uv run python pico.py --plan "Propose a tiny improvement to this repository"
uv run python pico.py --no-reasoning "List the files here and summarize each in one line"
```

The first real request verifies the API key, endpoint entitlement, streaming, and the provider session header. If you see `HTTP 401`, check the key; `403`, check subscription/workspace permissions; `429`, wait for limits to reset.

## Debugging

- `PICO_DEBUG=1` — show full tracebacks for unexpected exceptions in the CLI and REPL. (Expected `LLMError`s still show the friendly panel plus hint.)
- `pico --check` — print resolved model, base URL, key env status, workspace, mode, approvals, file count, and `PICO.md` presence.
- `/status` in chat — model, provider, base URL, workspace, mode, approval policy + session grants, todos, message count, last context token estimate, trimmed-turn count, reasoning effort.
- `/clear` — reset history, plan, session grants, and provider session ID without changing config or mode.
- `--no-reasoning` — quiet long reasoning streams while debugging output.
- `PICO_HISTORY` — point REPL history at a throwaway file.
- `uv run pytest tests/test_agent.py -vv` or `tests/test_llm.py` to isolate loop vs. transport problems.
- Compile check without running: `uv run python -m compileall -q pico.py pico_core`.

## Code style and conventions

- Python 3.10+; all modules start with `from __future__ import annotations`.
- Use dataclasses for state (`Config`, `Tool`, `ToolContext`, `ApprovalRequest`, `ToolCall`, `LLMResponse`, `TurnResult`, `Plan`, `TodoItem`).
- User-facing failures use `ConfigError`, `PlanError`, `ToolError`, or `LLMError`; handlers return `ToolResult` for normal outcomes and raise `ToolError` for expected failures.
- Keep presentation out of `pico_core/agent.py`, `context.py`, `llm.py`, and `tools/` — go through the UI callback object.
- No secrets in code, tests, config examples, or logs.
- Deterministic ordering everywhere (sorted discovery, fixed tool order) helps both tests and prompt caching.
- When changing behaviour, update the matching doc page (`flow.md`, `agent-loop.md`, `compaction.md`, `tools.md`, `configuration.md`) and `PICO.md` if the workflow or invariant changed.

## Adding a tool

1. **Handler** — create a function `handler(args: dict[str, Any], ctx: ToolContext) -> ToolResult` in the appropriate module under `pico_core/tools/` (or a new module).

   ```python
   from .base import (
       Tool, ToolContext, ToolResult, check_keys, require_str,
       resolve_workspace_path, relative_display,
   )
   from ..errors import ToolError


   def count_lines(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
       check_keys(args, {"path"})
       path = resolve_workspace_path(ctx, require_str(args, "path"), must_exist=True, allow_root=False)
       rel = relative_display(ctx, path)
       if not path.is_file():
           raise ToolError(f"Not a file: {rel}")
       try:
           lines = path.read_text(encoding="utf-8").splitlines()
       except (OSError, UnicodeDecodeError) as exc:
           raise ToolError(f"Could not read {rel}: {exc}") from exc
       return ToolResult(content=f"{rel} has {len(lines)} line(s).", summary=f"{len(lines)} lines")


   COUNT_LINES_TOOL = Tool(
       name="count_lines",
       description="Count lines in a UTF-8 text file inside the workspace.",
       parameters={
           "type": "object",
           "properties": {"path": {"type": "string", "description": "File relative to the workspace root."}},
           "required": ["path"],
           "additionalProperties": False,
       },
       handler=count_lines,
       mutating=False,
       plan_allowed=True,
   )
   ```

2. **Mutating tools** must call `ctx.permissions.require(ApprovalRequest(...))` before changing anything and set `mutating=True`, `plan_allowed=False`. Keep the approval preview informative (diff or command + cwd).
3. **Register** it in `build_default_registry()` in `pico_core/tools/__init__.py` (import the `Tool` constant and add it to the list). Tool order is the order offered to the model.
4. **Test** success, validation errors (`check_keys`, required/typed args, bounds), outside-workspace paths, approval denial, and Plan mode availability. Use `make_ctx` from `tests/helpers.py`.
5. **Document** it in `docs/tools.md` (schema, behaviour, limits, approval) and the README tools table. Update `PICO.md` if it changes an invariant.

The agent loop automatically calls the new handler for matching `tool_calls` and renders `on_tool_start`/`on_tool_end` lines (add a description branch in `RichUI._describe_tool` if the default empty detail is not useful).

## Adding an LLM provider

1. Subclass `LLMProvider` in `pico_core/llm.py` (or a new module) and implement:

   ```python
   def stream_chat(self, messages, tools, *, on_text=None, on_reasoning=None) -> LLMResponse: ...
   ```

   Return a fully assembled `LLMResponse(content, reasoning, tool_calls, finish_reason, usage, model)`. Call `on_reasoning`/`on_text` as deltas arrive. Parse fragmented tool calls into `ToolCall` objects with `raw_arguments`, `arguments`, and `parse_error`. Optionally implement `new_session()` and `close()`.

2. Add the provider name to `SUPPORTED_PROVIDERS` in `config.py` so validation accepts it.
3. Extend `create_provider(config, ...)` to return the new implementation for that name. Keep `OpenAICompatibleProvider` for the built-in and `openai-compatible` presets.
4. Add `httpx.MockTransport` tests for request shape, streaming assembly, retries/cancellation semantics, and error hints. No real network calls.
5. Document its endpoint, config preset, and quirks in `docs/configuration.md` and `docs/flow.md`.

## Adding a config field

1. Add the field with a default to `Config` in `pico_core/config.py`.
2. If it should be settable by env var, add an entry to `_ENV_SPECS` and a parser if needed.
3. Add validation/normalization in `validate_config`.
4. If it is a CLI override, add an argument in `pico.py` and map it in `_cli_overrides`.
5. Add it to `pico.example.json`, the field table in `docs/configuration.md`, and `tests/test_config.py` (defaults + valid/invalid cases).
6. Update any module that must react to it.

## Changing compaction

Keep these invariants when editing `pico_core/context.py`:

- Never mutate stored `history` in `build_messages`; work on a copy.
- Drop whole turns only; never split a `tool` result from its `assistant.tool_calls`.
- Keep the newest user message.
- Keep the system prompt as `messages[0]`.
- Update `last_estimated_tokens` / `last_omitted_turns`, and document new notices/limits in `docs/compaction.md`.
- Extend `tests/test_context_permissions.py` for new clip/drop behaviour.

## Changing `pico.py` startup or exit codes

`pico.py` owns exit codes: `0` success, `1` runtime/model/max-step error, `2` config/key/usage error, `130` cancelled. If you add a new early-exit path, update `docs/flow.md` and the exit-code table in `docs/agent-loop.md`, and add an end-to-end test if it affects the CLI surface.

## Docs map

| Doc | Update when you change… |
| --- | --- |
| `README.md` | User-visible features, quickstart, commands, project layout summary, docs index. |
| `PICO.md` | Working agreements, invariants, commands, test expectations for agents editing this repo. |
| `docs/flow.md` | Startup, module layout, overall request flow, exit paths. |
| `docs/agent-loop.md` | `Agent.run_turn`, termination, tool dispatch, streaming/retry rules, UI callback contract. |
| `docs/compaction.md` | System prompt sections, token estimation, compaction algorithm, caps. |
| `docs/tools.md` | Any tool schema, behaviour, limit, or approval rule. |
| `docs/configuration.md` | Config fields, env vars, CLI flags, presets, key resolution. |
| `docs/development.md` | Tooling, tests, extension guides. |
