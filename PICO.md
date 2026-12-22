# PICO.md

This file contains instructions for AI coding agents working on Pico. It is Pico's equivalent of `CLAUDE.md` / `AGENTS.md`: Pico loads it automatically into the system prompt when run in this repository. Read it before making changes.

## Project summary

Pico is a small terminal coding agent written in Python (>= 3.10) and managed with `uv`. It talks to **DeepSeek V4.1 Flash 1214** (`deepseek-v4.1-flash`) through OpenCode Go's OpenAI-compatible Chat Completions API at `https://opencode.ai/inference/go/openai/v1`.

## Commands

Use `uv` for everything:

```powershell
uv sync                             # create/update .venv from pyproject.toml + uv.lock
uv run pytest -q                    # full offline test suite; must stay green
uv run python pico.py --help        # run from the working tree
uv run python pico.py --check       # validate config/key (no network; needs a non-empty key or dummy value)
uv run pico                         # run via the editable entry point
uv tool install --editable . --force  # refresh the global `pico` command
uv add <package>                    # add runtime dependency (updates uv.lock)
uv add --dev <package>              # add dev dependency (updates uv.lock)
```

If `pico` resolves to an old build, check `uv tool dir --bin` is on `PATH`.

## Code map

- `pico.py` — thin main entry: argparse, startup checks, workspace scan, banner, one-shot mode, REPL launch. Keep orchestration here; put logic in `pico_core/`.
- `pico_core/agent.py` — model/tool loop, tool dispatch, termination, cancellation cleanup, token accounting.
- `pico_core/llm.py` — `LLMProvider` ABC, `OpenAICompatibleProvider`, request building, SSE assembly, retries, error hints.
- `pico_core/config.py` — `Config` dataclass, layering, environment parsing, validation.
- `pico_core/context.py` / `prompts.py` — history, system prompt assembly, compaction.
- `pico_core/codebase.py` — `.gitignore`-aware discovery, binary detection, `PICO.md` loading.
- `pico_core/planner.py` — validated todo list (`Plan` / `TodoItem`).
- `pico_core/permissions.py` — approval requests, policies, session grants.
- `pico_core/ui.py` / `repl.py` — Rich rendering and the prompt_toolkit chat loop.
- `pico_core/tools/` — tool schemas and handlers; `base.py` has shared validation and path helpers.
- `tests/` — offline pytest suite; `tests/helpers.py` provides fakes (`FakeUI`, `FakeProvider`, scripted approvers).
- `docs/` — detailed reference: `flow.md`, `agent-loop.md`, `compaction.md`, `tools.md`, `configuration.md`, `development.md`. Update the relevant page when behaviour changes.

## Invariants to preserve

1. **Approvals:** every mutating tool (`write_file`, `edit_file`, `run_shell`) must call `ctx.permissions.require(ApprovalRequest(...))` before any side effect. New mutating tools must do the same and set `mutating=True`.
2. **Workspace sandbox:** resolve file paths with `resolve_workspace_path`; never allow absolute paths, `..`, or symlinks to escape the workspace.
3. **Transcript validity:** after an assistant message with `tool_calls`, every call ID needs a matching `tool` message before the next request. Interrupted turns are repaired by `Agent._ensure_tool_results`. With `send_reasoning=True`, assistant messages include `reasoning_content`.
4. **Plan mode is read-only:** only `read_file`, `list_dir`, `search_files`, and `update_plan` may be exposed or executed. Approvals do not apply there because mutations never run.
5. **Streaming and retries:** `ui.on_stream_end()` always runs, even on errors. Never retry after reasoning/text has been emitted to the UI. Never store partial assistant messages from interrupted streams. Do not retry 400/401/403/404 or stream error events.
6. **Compaction:** operate on a copy of history; drop whole turns only; keep the system message first and the latest user request; keep stored history immutable.
7. **Line endings:** `edit_file` matches on normalized `\n` and restores the file's original EOL style (LF or CRLF).
8. **Shell execution (Windows):** `run_shell` uses PowerShell `-EncodedCommand` with a trailing `if ($null -ne $LASTEXITCODE) { exit $LASTEXITCODE }` guard. Keep native exit codes and process-tree killing intact.
9. **API compatibility:** keep OpenAI Chat Completions request shape, streaming tool-call assembly, stable `x-opencode-session` per conversation (rotated by `new_session()`), `User-Agent: pico/<version>`, and `reasoning_content` round-tripping for DeepSeek.

## Conventions

- Python 3.10+ syntax; start modules with `from __future__ import annotations`. Prefer dataclasses and small functions.
- Keep dependencies minimal (`httpx`, `pathspec`, `prompt-toolkit`, `rich`, dev `pytest`). Only add a dependency with a clear reason, via `uv add`.
- Raise `ConfigError`, `PlanError`, `ToolError`, or `LLMError` as appropriate. Tool handlers return `ToolResult`; expected failures raise `ToolError`, and the agent turns them into error results for the model. Unexpected tool exceptions become `summary="tool failed"` so the loop keeps running.
- `RichUI` is presentation only. Agent code communicates through the UI callback interface documented in `docs/agent-loop.md`; tests use `FakeUI` / `NullUI`.
- User-facing errors need actionable hints. Avoid raw tracebacks unless `PICO_DEBUG=1`.
- Never log, print, or commit API keys. Tests must make no real network calls: use `httpx.MockTransport` or the local mock server in `tests/test_e2e.py`.
- Use Unicode UI glyphs with ASCII fallbacks via `RichUI._icon`.

## Testing expectations

- Run `uv run pytest -q` before finishing. The suite is offline, deterministic, and currently has 138 tests; do not weaken assertions to make a change pass.
- New tool: handler + `Tool` definition + registration in `build_default_registry()`; tests for success, argument validation, outside-workspace paths, approval denial, and Plan-mode availability; update `docs/tools.md` and the README tools table.
- New config field: add to `Config`, `_ENV_SPECS` (if env-supported), `validate_config`, CLI mapping (if applicable), `pico.example.json`, `docs/configuration.md`, and `tests/test_config.py`.
- New provider: subclass `LLMProvider`, extend `create_provider`, update `SUPPORTED_PROVIDERS`, add transport-mocked tests, and document its endpoint/preset.
- End-to-end tests launch `pico.py` as a subprocess against a local HTTP server with isolated `HOME`/`USERPROFILE` and no real credentials. Keep them fast (for example `PICO_RETRY_BASE_DELAY=0`) and assert behaviour/output, not terminal colours.
- Manual check with a real key: `uv run python pico.py "Reply with exactly: PONG"`.

## Before finishing

- `uv run pytest -q` passes.
- `uv run python pico.py --help` works and any new flags appear there.
- Mutating paths remain approval-gated and workspace-confined.
- Relevant docs (`README.md`, `docs/*.md`) and this file are in sync with the code.
