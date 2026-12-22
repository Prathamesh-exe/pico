# PICO.md — Working on Pico

Pico is a small terminal coding agent written in Python. This file is loaded automatically into Pico's system prompt when Pico runs in this repository. It is also a reference example for other projects: put conventions, commands, and boundaries in `PICO.md` at the workspace root.

## Commands

Use `uv` for everything (environment, tests, tools):

```powershell
uv sync                             # create/update .venv from pyproject.toml + uv.lock
uv run pytest -q                    # full offline test suite
uv run python pico.py --help        # run from the working tree
uv run python pico.py --check       # verify config/key resolution (needs OPENCODE_API_KEY)
uv run pico                         # run via the editable entry point
uv tool install --editable .        # expose/refresh the global `pico` command
uv lock                             # refresh uv.lock after editing dependencies
```

If `pico` resolves to an old build, reinstall it with `uv tool install --editable . --force` and confirm the bin directory from `uv tool dir --bin` is on `PATH`.

## Layout

- `pico.py` — thin main entry point: argparse, startup checks, banner, one-shot mode, REPL launch. Keep orchestration here and logic in `pico_core/`.
- `pico_core/agent.py` — the model/tool loop, tool dispatch, cancellation cleanup, token accounting.
- `pico_core/llm.py` — `LLMProvider` ABC, `OpenAICompatibleProvider`, SSE parsing, retries, error mapping.
- `pico_core/config.py` — `Config` dataclass, layering (`user < project < --config < env < flags`), validation.
- `pico_core/context.py` / `prompts.py` — history, system prompt assembly, context compaction.
- `pico_core/codebase.py` — `.gitignore`-aware discovery, binary detection, `PICO.md` loading.
- `pico_core/planner.py` — `Plan` / `TodoItem`, validated todo updates.
- `pico_core/permissions.py` — approval requests, policies, session grants.
- `pico_core/ui.py` / `repl.py` — Rich rendering and the prompt_toolkit chat loop.
- `pico_core/tools/` — tool definitions and handlers; `base.py` holds shared validation/path helpers.
- `docs/` — Markdown reference. Update it when behaviour changes.
- `tests/` — offline pytest suite; `tests/helpers.py` has fakes (`FakeUI`, `FakeProvider`, scripted approvers).

## Model and API defaults

- Default model: **DeepSeek V4.1 Flash 1214**, model ID `deepseek-v4.1-flash`.
- Default provider: `opencode-go` via `https://opencode.ai/inference/go/openai/v1` (OpenAI Chat Completions).
- Pay-as-you-go keys use `https://opencode.ai/inference/openai/v1` (override `base_url`/`provider`).
- Requests send `Authorization: Bearer <key>`, `User-Agent: pico/<version>`, a stable `x-opencode-session: ses_...`, `stream: true`, `stream_options.include_usage`, and `reasoning_effort`.
- DeepSeek-compatible history keeps `reasoning_content` on prior assistant messages (`send_reasoning: true`). Do not break this unless a config option controls it.
- API keys come from `config.api_key` or the env var named by `api_key_env` (default `OPENCODE_API_KEY`). Never log, print, or commit them. `run_shell` removes the configured key env vars from child processes.
- Do not make real network calls in tests; use `httpx.MockTransport` or the local mock server in `tests/test_e2e.py`.

## Non-negotiable invariants

1. **Approvals**: every mutating tool (`write_file`, `edit_file`, `run_shell`) must call `ctx.permissions.require(ApprovalRequest(...))` before doing anything. New mutating tools must do the same; `Tool.mutating` should be true.
2. **Workspace sandbox**: resolve every file path with `resolve_workspace_path` (or the same containment check). Never allow absolute paths, `..`, or symlinks to escape the workspace.
3. **Transcript validity**: after any `assistant` message with `tool_calls`, the history must contain a `tool` message for every call ID before the next model request. If a turn is cancelled, `Agent._ensure_tool_results` supplies the missing results. When reasoning is enabled, assistant messages include `reasoning_content`.
4. **Line endings**: `edit_file` matches on normalized `\n` text and restores the file's original EOL style (LF or CRLF). Do not silently convert CRLF files.
5. **Streaming callbacks**: `on_stream_end` must always run, even when the provider raises. Retries must not happen after visible text/reasoning has been emitted. Do not store partial assistant messages when a stream is interrupted.
6. **Plan mode**: only `read_file`, `list_dir`, `search_files`, and `update_plan` are exposed and allowed. Plan mode must never modify files or run commands.
7. **Context trimming** happens on a copy of history and drops whole turns; never leave orphaned tool results or drop the current user request.
8. **`update_plan`** replaces the whole list atomically, caps it at 30 items (240 chars each), and normalizes multiple `in_progress` entries to one. Do not mutate the plan on a failed update.

## Conventions

- Python 3.10+ syntax; start modules with `from __future__ import annotations`. Use dataclasses for data models and keep functions small.
- Keep dependencies minimal: `httpx`, `pathspec`, `prompt-toolkit`, `rich`, plus `pytest` in the dev group. Add runtime dependencies only with a clear reason, and update `pyproject.toml` + `uv.lock`.
- Raise `ConfigError`, `PlanError`, `ToolError`, or `LLMError` as appropriate. Tool handlers return `ToolResult`; expected tool failures raise `ToolError` so the agent converts them into an error result for the model instead of crashing.
- `RichUI` is presentation only. The agent calls the callback interface documented in `docs/agent-loop.md`; tests use `FakeUI` and `NullUI`.
- User-facing errors should include a concrete hint (e.g., missing API key, 401, 429, 404). Avoid raw tracebacks unless `PICO_DEBUG=1`.
- UI glyphs use Unicode with ASCII fallbacks via `RichUI._icon`.
- Shell execution on Windows uses PowerShell with `-EncodedCommand` and appends an `exit $LASTEXITCODE` guard so native exit codes survive; keep that behaviour when editing `tools/shell.py`.
- Prefer Markdown documentation in `README.md`, `PICO.md`, and `docs/*.md`. Update them when you add a tool, config field, CLI flag, or behaviour.

## Testing expectations

- Run `uv run pytest -q` before finishing. Keep the suite fully offline and deterministic.
- New tool: handler + `Tool` definition, registered in `build_default_registry()`, tests for success/validation/approval/path safety, and a section in `docs/tools.md` plus the README table.
- New config field: add to `Config`, environment specs, validation, `pico.example.json`, and `docs/configuration.md`; cover invalid values in `tests/test_config.py`.
- New provider: subclass `LLMProvider`, extend `create_provider`, update `SUPPORTED_PROVIDERS`/config validation, add transport-mocked tests, and document setup.
- End-to-end tests run `python pico.py` as a subprocess against a local HTTP server; keep them fast (they set `PICO_RETRY_BASE_DELAY=0` where needed) and compare streamed behaviour, not terminal colours.
- The current suite has 138 tests; adding tests is always preferred over loosening assertions.

## Definition of done

- [ ] `uv run pytest -q` is green.
- [ ] `uv run python pico.py --help` works and any new flags appear there.
- [ ] Mutating paths are approval-gated and workspace-confined.
- [ ] `README.md`, `PICO.md` (if workflow changed), and relevant `docs/*.md` pages are in sync with the code.
