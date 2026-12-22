# PICO.md

Agent instructions for this repository.

## Conversational style

- Keep answers short, direct, and technical. No filler, cheerleading, or emojis in code, docs, commits, or messages.
- When the user asks a question, answer it before making edits or running implementation commands.
- When responding to feedback, state whether you agree before describing what changed.
- Explain non-obvious decisions as problem, concrete example, then solution. Prefer concrete behavior over abstract lists.
- Report only what you changed and what you actually ran or verified.

## Commands

Use `uv` for everything; do not create ad-hoc `pip`/`venv` workflows.

```powershell
uv sync                              # create/update .venv from pyproject.toml + uv.lock
uv run pytest -q                     # full offline test suite; run before finishing
uv run pytest tests/test_agent.py -q # one module
uv run python pico.py --help         # run from source
uv run python pico.py --check        # validate config/key without network (key from config, env, or .env)
uv run python -m compileall -q pico.py pico_core
uv run pico                          # run via editable entry point
uv tool install --editable . --force # refresh global `pico` command after entry-point changes
uv add <package>                     # runtime dependency
uv add --dev <package>               # dev dependency
```

- Tests must stay offline and deterministic. Use `httpx.MockTransport` or the local mock server in `tests/test_e2e.py`; never call a real model API from tests.
- A live smoke test needs the user's API key (from `.env` or the environment); only run one when asked. `--check` never calls the API.
- Use PowerShell syntax for shell commands on Windows (the development host); keep code and tests portable to Linux/macOS.
- Write ad-hoc scripts to a temp file, run them, and remove them when done.

## Project map

- `pico.py` - thin CLI entry: args, startup checks, banner, one-shot mode, REPL launch.
- `pico_core/agent.py` - turn loop, tool dispatch, termination, cancellation cleanup, token accounting.
- `pico_core/llm.py` - `LLMProvider`, OpenAI-compatible streaming client, SSE assembly, retries.
- `pico_core/config.py` - `Config`, layered loading, env parsing, validation.
- `pico_core/context.py`, `prompts.py` - history, system prompt, compaction.
- `pico_core/codebase.py` - `.gitignore`-aware discovery, `PICO.md` loading, binary detection.
- `pico_core/planner.py` - validated todo list.
- `pico_core/permissions.py` - approval requests, policies, session grants.
- `pico_core/ui.py`, `repl.py` - Rich UI callbacks and interactive chat.
- `pico_core/tools/` - tool schemas and handlers; `base.py` has shared validation and path helpers.
- `tests/` - offline pytest suite. `docs/` - detailed reference (map below).

## Code rules

- Python 3.10+; start modules with `from __future__ import annotations`. Use dataclasses, explicit type hints, small focused functions, and top-level imports only.
- Keep `Any` to trust boundaries (tool arguments, parsed JSON, UI callback objects). Validate values only at boundaries: CLI/env/config input, model/tool arguments, file paths, subprocess output. Internal dataclasses are trusted; still enforce protocol invariants explicitly.
- Keep orchestration in `pico.py`; logic in `pico_core/`. Agent, context, LLM, and tool code never print directly - use the UI callback object. `RichUI` is presentation only. No hidden network calls outside `llm.py`.
- Raise `ConfigError`, `PlanError`, `ToolError`, or `LLMError` as appropriate. Tool handlers return `ToolResult`; expected tool failures raise `ToolError`; unexpected tool exceptions become `summary="tool failed"` so the loop continues. Add a concrete hint to user-facing errors. No raw tracebacks unless `PICO_DEBUG=1`.
- Keep dependencies minimal (`httpx`, `pathspec`, `prompt-toolkit`, `rich`; dev `pytest`). Prefer stdlib/existing packages; add via `uv add` and include `uv.lock` in the same change.
- Keep session state on `Agent`, `ContextManager`, `Plan`, and the provider. No module-level mutable caches. Do not add speculative modes, options, or layers; follow existing patterns first.
- Comments and docstrings explain non-obvious constraints or why; do not narrate the next line.
- API key resolution at config load: explicit config `api_key` > real env var named by `api_key_env` (default `OPENCODE_API_KEY`) > `<workspace>/.env` > `~/.config/pico/.env`; empty values fall through. `.env` supplies only that key variable and is never merged into `os.environ` or allowed to set `PICO_*`/other settings. `.env` is gitignored; commit only `.env.example`.
- Never print, log, or commit API keys. Never bypass approvals, path checks, or Plan-mode restrictions.

## Agent invariants

1. **Approvals:** every mutating tool (`write_file`, `edit_file`, `run_shell`) calls `ctx.permissions.require(ApprovalRequest(...))` before any side effect and has `mutating=True`. New mutating tools must do the same.
2. **Workspace sandbox:** resolve file paths with `resolve_workspace_path`; never allow absolute paths, `..`, or symlinks to escape the workspace. Discovery skips symlinks.
3. **Transcript validity:** every assistant message with `tool_calls` needs a matching `tool` result for each call ID before the next request. Interrupted turns are repaired by `Agent._ensure_tool_results`. With `send_reasoning=True`, assistant messages include `reasoning_content`.
4. **Plan mode is read-only:** only `read_file`, `list_dir`, `search_files`, and `update_plan` are exposed and executed. No mutations, no shell.
5. **Streaming and retries:** `ui.on_stream_end()` always runs. Never retry after reasoning/text has been emitted to the UI; never store partial assistant messages from interrupted streams. Retry only 408/409/425/429/5xx/transport or malformed chunks before output; not 400/401/403/404 or stream error events.
6. **Compaction:** trim a copy of history, never stored history. Drop whole turns only, keep the system message first and the latest user request. Stored history stays valid.
7. **Line endings:** `edit_file` matches normalized `\n` and restores the file's original EOL (LF or CRLF).
8. **Shell tool:** commands run in the workspace with stdin closed, timeout enforced, and process tree killed on timeout/Ctrl+C. On Windows use PowerShell `-EncodedCommand` plus the `if ($null -ne $LASTEXITCODE) { exit $LASTEXITCODE }` guard. Strip the configured API key env vars from child processes.
9. **API compatibility:** keep the Chat Completions request shape, streaming tool-call assembly, `reasoning_content` round-tripping for DeepSeek, `User-Agent: pico/<version>`, and a per-conversation `x-opencode-session` rotated by `new_session()`.
10. **Todos:** `update_plan` replaces atomically, caps at 30 items of 240 characters, and keeps only one `in_progress`.
11. **Terminal encoding:** sanitize dynamic UI text with `safe_text` and put every non-ASCII glyph behind `_icon` with an ASCII fallback; panels use `self._box` (ASCII when the stream encoding cannot represent rounded corners). `prompt_toolkit` style colors must be valid names (`ansigreen`, `ansiyellow`, not `ansigold`).

## Testing

- `uv run pytest -q` must pass (147 tests currently). Add a regression test for every bug fix; never weaken assertions or skip tests to make a change pass.
- Key/dotenv tests: parser quotes/comments, env > workspace `.env` > user `.env` > config precedence, empty workspace value falls through, `PICO_*`/other values in `.env` ignored and not exported, missing key exits cleanly.
- Unit tests use `tests/helpers.py` fakes (`FakeUI`, `FakeProvider`, scripted approvers); transport tests use `httpx.MockTransport` with injected sleep. `tests/test_e2e.py` runs `pico.py` as a subprocess against a local `ThreadingHTTPServer` with isolated `HOME`/`USERPROFILE`, no proxies, and a dummy key.
- E2E tests assert request headers/payloads and terminal behavior, not colours or timing.
- New tool: handler, schema, registration in `build_default_registry()`, tests for success, validation, outside-workspace paths, approval denial, and Plan-mode availability; update `docs/tools.md`.
- New config field: `Config`, `_ENV_SPECS` (if env-supported), `validate_config`, CLI mapping (if any), `pico.example.json`, `docs/configuration.md`, and `tests/test_config.py`.
- New provider: `LLMProvider` subclass, factory branch, `SUPPORTED_PROVIDERS`, mock-transport tests, docs.
- Compaction changes: preserve the invariants above and update `tests/test_context_permissions.py` plus `docs/compaction.md`.

## Docs

- `PICO.md` (this file) is for agents; keep it concise and rule-based. It is capped at 24,000 characters when loaded and is not hot-reloaded.
- `README.md` is user-facing and stays concise: overview, quickstart, usage, config summary, links. Put detail in `docs/`.
- Update the matching doc when behavior, tools, config, or CLI change:
  - `docs/flow.md` - startup, request lifecycle, project structure, exit codes.
  - `docs/agent-loop.md` - loop, termination, streaming, retries, UI callbacks.
  - `docs/compaction.md` - system prompt, budget, trimming.
  - `docs/tools.md` - tool schemas, limits, approvals.
  - `docs/configuration.md` - fields, env vars, flags, presets.
  - `docs/development.md` - uv workflow, tests, extension guides.
- No emojis in docs; keep examples valid and relative links working.

## Git

- Commit or push only when asked. Stage explicit paths (`git add <path>`), then check `git status` and the staged diff. Never use `git add -A`, `git reset --hard`, `git clean -fd`, `git stash`, force push, or `--no-verify`; never commit `.venv`, `.pico`, caches, `.env`, history files, or keys. `uv.lock` is committed with `pyproject.toml`.
- Commit messages: `<type>: <summary>` with `feat`, `fix`, `docs`, `test`, `refactor`, or `chore`; imperative, concise, no emojis. Run tests before committing.

## Before finishing

- `uv run pytest -q` passes; report the command and result.
- `uv run python pico.py --help` works and lists any new flags.
- Mutations are approval-gated and workspace-confined; Plan mode stays read-only; cancellation leaves valid history.
- Relevant docs are updated; changes contain no secrets or unrelated files.
