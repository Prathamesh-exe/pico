<p align="center">
  <img src="pico-logo.svg" alt="Pico — pixel PiCO wordmark in retro amber" width="380">
</p>

<p align="center">
  <strong>A small, effective terminal coding agent in Python with BYOK support for OpenAI-compatible, Anthropic-compatible, OpenRouter, and OpenCode Go APIs.</strong>
</p>

<p align="center">
  <code>Python 3.10+</code> · <code>Rich TUI</code> · <code>BYOK</code> · <code>OpenAI · Anthropic · OpenRouter · OpenCode Go</code>
</p>

Pico works in your terminal: it explores the project, streams answers, edits files, runs commands with your approval, and keeps a visible todo list for multi-step work.

```text
pico > add validation to the signup handler and run the tests

✻ let me cook
I'll inspect src/auth/signup.py and its tests first...

● Pico
I'll add the validation and verify it with pytest.

⚙ update_plan  3 items
╭─ Todos  1/3 completed ───────────────────────────────╮
│ ◐ Validate and normalize signup input                │
│ ○ Add tests for invalid email and short passwords    │
│ ○ Run the test suite                                 │
╰──────────────────────────────────────────────────────╯

⚙ edit_file  src/auth/signup.py
╭─ Approval needed · Edit src/auth/signup.py (1 replacement) ─╮
│ --- a/src/auth/signup.py                                    │
│ +++ b/src/auth/signup.py                                    │
│ @@ -18,3 +18,5 @@ def signup(request):                     │
│ -    email = request.json["email"]                          │
│ +    email = (request.json.get("email") or "").strip()      │
│ +    if "@" not in email:                                   │
│ +        return error("invalid email", 400)                 │
╰─────────────────────────────────────────────────────────────╯
  Allow? [y]es / [n]o / [a]lways this session: y
  ↳ ✓ edited src/auth/signup.py  (0.01s)
```

## Features

- **Agent loop** — streaming tool-calling loop with retries, a step limit, and transcript-safe Ctrl+C cancellation.
- **Model** — bring your own key; choose from built-in models for OpenAI-compatible, Anthropic-compatible, OpenRouter, or OpenCode Go APIs, or configure any model ID and endpoint.
- **Tools** — `read_file`, `write_file`, `edit_file`, `search_files`, `list_dir`, `web_search`, `run_shell`, and `update_plan`.
- **Web search** — DuckDuckGo via the `ddgs` library (no API key); structured JSON results, public-URL filtering, and a 10-second timeout.
- **Planning** — read-only Plan mode, todo lists, live todo panels, and progress in the prompt toolbar.
- **Safety** — `ask`/`auto` approval policies, diff previews, session grants, workspace sandbox, API key stripped from shell commands.
- **Codebase awareness** — `.gitignore` support, file discovery, startup snapshot, and `PICO.md` agent instructions.
- **Terminal UI** — Rich streaming output, reasoning stream, tool indicators, status summaries, history, and slash commands.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and your own API key for an OpenAI-compatible, Anthropic-compatible, OpenRouter, or OpenCode Go endpoint.

```powershell
cd C:\Users\admin\Desktop\work\dev\pico
uv sync
uv tool install --editable .
# copy .env.example to .env and add your provider key (OpenAI, Anthropic, OpenRouter, or OpenCode Go)
pico --list-models  # show built-in models for each provider
pico --check
pico
```

Make sure `uv tool dir --bin` is on your `PATH`. Pico reads the key from the workspace `.env` first, then `~/.config/pico/.env`; a real environment variable named by `api_key_env` overrides both. `.env` is gitignored. Only the API key is read from `.env`; `PICO_*` settings there are ignored.

Default provider is `openai` (OpenAI-compatible) with `gpt-4o-mini`. Use `--provider anthropic`, `--provider openrouter`, or `--provider opencode-go` for those APIs, or override `model`, `base_url`, and `api_key_env` via config, environment variables, or CLI flags. Pico starts without a key; in the REPL use `/providers` to switch and `/apikey <key>` to set a session key.

```powershell
pico --check                         # show resolved model, URL, workspace, and key status
pico --provider anthropic --check    # check the Anthropic-compatible setup
pico --provider openrouter --check   # check the OpenRouter setup
pico --provider opencode-go --check  # check the OpenCode Go setup
pico                                 # interactive chat
pico --version                       # print the installed version
```

## Usage

**One-shot mode:**

```powershell
pico "Add type hints to src/utils.py and run pytest"
pico --plan "Design a caching layer for the API"
pico --approval auto "Format the Python files under src/"
pico -C C:\work\my-app "Explain how authentication works"
pico --no-reasoning "Fix the failing test"
pico --provider anthropic -m claude-3-7-sonnet-latest "Review this diff"
pico --provider openrouter -m openai/o3 "Investigate this bug"
```

**Interactive commands:**

| Command | Purpose |
| --- | --- |
| `/help` | List commands. |
| `/providers [name\|number]` | List providers and prompt to switch (or switch directly by name/number). |
| `/models [number\|id\|provider]` | List model options and prompt to select (or select directly by number/ID). |
| `/model [number\|id]` | Show current model, prompt to select, or switch directly. |
| `/apikey [key\|clear]` | Show or set the provider API key for this session. |
| `/plan [on\|off]` / `/plan <task>` | Toggle or enter read-only Plan mode; optionally run a task. |
| `/act` | Switch to Act mode so edits and commands can run. |
| `/todos` / `/status` | Show the todo list / session status and context usage. |
| `/clear` | Clear history, todos, and session grants. |
| `/approval [ask\|auto]` | Show or change the approval policy. |
| `/exit`, `/quit` | Leave Pico (Ctrl+D also works). |

- **Plan mode** exposes only read-only tools plus `update_plan`; switch to `/act` to execute the plan.
- **Approvals** (`ask` by default): `y` allow once, `n` or Enter deny, `a` allow that tool for the session. `--approval auto` skips prompts.
- **Ctrl+C** cancels the current turn; at an idle prompt it warns once, then exits on a second press. **Ctrl+D** exits.

## PICO.md

`PICO.md` is **for the coding agent** — Pico's equivalent of `CLAUDE.md` or `AGENTS.md`. Put conventions, commands, and boundaries at the workspace root; Pico embeds it in the system prompt at startup.

```markdown
# PICO.md

- Run tests with `uv run pytest -q`.
- Keep API handlers in `src/api/` and business logic in `src/core/`.
- Never edit generated files under `src/generated/`.
```

Only `PICO.md` / `pico.md` / `Pico.md` is loaded (first match); `CLAUDE.md` and `AGENTS.md` are not read automatically. See the repository's own [`PICO.md`](PICO.md).

## Configuration

No config file is needed. Settings layer as: defaults → `~/.config/pico/config.json` → `<workspace>/.pico/config.json` → `--config FILE` → `PICO_*` env vars → CLI flags.

| Setting | Default |
| --- | --- |
| `provider` | `openai` (or `anthropic`, `openrouter`, `opencode-go`) |
| `model` | Provider default (`gpt-4o-mini` for OpenAI) |
| `base_url` | Provider endpoint (OpenAI, Anthropic, OpenRouter, or OpenCode Go) |
| `api_key_env` | `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `OPENROUTER_API_KEY` / `OPENCODE_API_KEY` |
| `reasoning_effort` | `null` (model default, field omitted) |
| `approval` | `ask` |
| `max_steps` | `30` |
| `max_retries` | `4` |
| `shell_timeout` | `120` |
| `max_context_tokens` | `128000` |

Built-in model options (5 per provider; OpenCode Go has 3, ordered lightweight → high token):

| Provider | Built-in models | Output caps |
| --- | --- | --- |
| `openai` | `gpt-4o-mini`, `gpt-4o`, `gpt-4.1-mini`, `gpt-4.1`, `o3` | 16k, 16k, 32k, 32k, 100k |
| `anthropic` | `claude-3-haiku-20240307`, `claude-3-5-haiku-latest`, `claude-3-5-sonnet-latest`, `claude-3-7-sonnet-latest`, `claude-sonnet-4-20250514` | 4k, 8k, 8k, 64k, 64k |
| `openrouter` | `meta-llama/llama-3.1-8b-instruct`, `google/gemini-2.0-flash-001`, `anthropic/claude-3.5-sonnet`, `openai/gpt-4o-mini`, `openai/o3` | 4k, 8k, 8k, 16k, 100k |
| `opencode-go` | `deepseek-v4.1-flash`, `deepseek-v4.1-flash-fast`, `deepseek-v4.1-pro` | 16k, 8k, 64k |

Full field, env, and CLI reference: [`docs/configuration.md`](docs/configuration.md). Example file: [`pico.example.json`](pico.example.json).

## Documentation

| Doc | What's inside |
| --- | --- |
| [`docs/flow.md`](docs/flow.md) | Whole flow, startup, request lifecycle, exit codes, and project structure. |
| [`docs/agent-loop.md`](docs/agent-loop.md) | Agent loop, streaming, retries, termination, and cancellation. |
| [`docs/compaction.md`](docs/compaction.md) | System prompt, token budget, and context compaction. |
| [`docs/tools.md`](docs/tools.md) | Tool schemas, limits, approvals, and error behaviour. |
| [`docs/configuration.md`](docs/configuration.md) | Configuration, environment variables, and CLI flags. |
| [`docs/development.md`](docs/development.md) | uv workflow, tests, and extension guides. |

## Development

```powershell
uv sync
uv run pytest -q          # 228 offline tests, including end-to-end subprocess runs
uv run python pico.py --help
uv tool install --editable . --force   # refresh the global `pico` command
```

