<p align="center">
  <img src="docs/banner.svg" alt="Pico — pixel PICO wordmark in amber on a dark retro terminal header" width="900">
</p>

<p align="center">
  <strong>A small, effective terminal coding agent in Python, powered by DeepSeek V4.1 Flash 1214 through the OpenCode Go API.</strong>
</p>

<p align="center">
  <code>Python 3.10+</code> · <code>Rich TUI</code> · <code>DeepSeek V4.1 Flash 1214</code> · <code>OpenCode Go</code>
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
- **Model** — DeepSeek V4.1 Flash 1214 (`deepseek-v4.1-flash`) via OpenCode Go; any OpenAI-compatible endpoint can be configured.
- **Tools** — `read_file`, `write_file`, `edit_file`, `search_files`, `list_dir`, `web_search`, `run_shell`, and `update_plan`.
- **Web search** — DuckDuckGo via the `ddgs` library (no API key); structured JSON results, public-URL filtering, and a 10-second timeout.
- **Planning** — read-only Plan mode, todo lists, live todo panels, and progress in the prompt toolbar.
- **Safety** — `ask`/`auto` approval policies, diff previews, session grants, workspace sandbox, API key stripped from shell commands.
- **Codebase awareness** — `.gitignore` support, file discovery, startup snapshot, and `PICO.md` agent instructions.
- **Terminal UI** — Rich streaming output, reasoning stream, tool indicators, status summaries, history, and slash commands.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and an OpenCode API key from [opencode.ai/console](https://opencode.ai/console) → **API keys**.

```powershell
cd C:\Users\admin\Desktop\work\dev\pico
uv sync
uv tool install --editable .
# create .env from .env.example and set OPENCODE_API_KEY=oc_sk_... in it
pico --check
pico
```

Make sure `uv tool dir --bin` is on your `PATH`. Pico reads the key from the workspace `.env` first, then `~/.config/pico/.env`; a real `OPENCODE_API_KEY` environment variable overrides both. `.env` is gitignored. Only the API key is read from `.env`; `PICO_*` settings there are ignored.

The default model needs an OpenCode Go subscription. For pay-as-you-go, pass `--base-url https://opencode.ai/inference/openai/v1`.

```powershell
pico --check        # show resolved model, URL, workspace, and key status
pico                # interactive chat
pico --version      # print the installed version
```

## Usage

**One-shot mode:**

```powershell
pico "Add type hints to src/utils.py and run pytest"
pico --plan "Design a caching layer for the API"
pico --approval auto "Format the Python files under src/"
pico -C C:\work\my-app "Explain how authentication works"
pico --no-reasoning "Fix the failing test"
```

**Interactive commands:**

| Command | Purpose |
| --- | --- |
| `/help` | List commands. |
| `/plan [on\|off]` / `/plan <task>` | Toggle or enter read-only Plan mode; optionally run a task. |
| `/act` | Switch to Act mode so edits and commands can run. |
| `/todos` / `/status` | Show the todo list / session status and context usage. |
| `/clear` | Clear history, todos, and session grants. |
| `/model [id]` | Show or change the model ID. |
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
| `model` | `deepseek-v4.1-flash` |
| `base_url` | `https://opencode.ai/inference/go/openai/v1` |
| `reasoning_effort` | `null` (model default, field omitted) |
| `approval` | `ask` |
| `max_steps` | `30` |
| `max_retries` | `4` |
| `shell_timeout` | `120` |
| `max_context_tokens` | `128000` |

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

## Limitations

- UTF-8 text files up to 2 MB for reads/searches; no image/PDF input.
- File tools are confined to the workspace; `run_shell` runs approved commands with your user privileges.
- `web_search` needs network access; results are untrusted external content, unsafe/private URLs are filtered, and result pages are never fetched.
- Tool calls run sequentially. Context trimming is deterministic (no summary model call).
- API keys resolve from config `api_key`, environment, workspace `.env`, or `~/.config/pico/.env`; missing keys exit with setup instructions.
