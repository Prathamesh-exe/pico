# Pico

**A small, effective terminal coding agent written in Python, powered by DeepSeek V4.1 Flash 1214 through the OpenCode Go API.**

Pico lives in your terminal, reads your project, streams answers, edits files, runs commands with your approval, and keeps a visible todo list for multi-step work. It is intentionally compact: a thin `pico.py` entry point and a handful of focused modules under `pico_core/`.

```text
pico > add input validation to the signup handler and run the tests
```

```text
✻ Thinking
The signup handler lives in src/auth/signup.py. I'll inspect it and the existing tests first...

● Pico
I'll add the validation and verify it with pytest.

⚙ update_plan  3 items
╭─ Todos  1/3 completed ───────────────────────────────╮
│ ◐ Validate and normalize signup input               │
│ ○ Add tests for invalid email and short passwords    │
│ ○ Run the test suite                                 │
╰──────────────────────────────────────────────────────╯

⚙ edit_file  src/auth/signup.py
╭─ Approval needed · Edit src/auth/signup.py (1 replacement) ─╮
│ src/auth/signup.py                                          │
│                                                             │
│ --- a/src/auth/signup.py                                    │
│ +++ b/src/auth/signup.py                                    │
│ @@ -18,6 +18,10 @@ def signup(request):                     │
│ -    email = request.json["email"]                          │
│ +    email = (request.json.get("email") or "").strip()      │
│ +    if "@" not in email:                                   │
│ +        return error("invalid email", 400)                 │
│                                                             │
╰─────────────────────────────────────────────────────────────╯
  Allow? [y]es / [n]o / [a]lways this session: y
  ↳ ✓ edited src/auth/signup.py  (0.01s)
```

---

## Features

| Category | What Pico does |
| --- | --- |
| **Agent core** | Streaming tool-calling loop, max-step termination, transcript-safe cancellation, retries with backoff. |
| **LLM integration** | `LLMProvider` abstraction + OpenAI-compatible streaming client preconfigured for OpenCode Go (`https://opencode.ai/inference/go/openai/v1`) and `deepseek-v4.1-flash`. |
| **Tools** | `read_file`, `write_file`, `edit_file`, `search_files`, `list_dir`, `run_shell`, and `update_plan`. |
| **Context** | Structured system prompt, chat history, startup project snapshot, `PICO.md` agent instructions, token-budget trimming. |
| **Planning** | Read-only **Plan mode**, todo lists via `update_plan`, live todo panels, progress in the prompt toolbar. |
| **Safety** | Human-in-the-loop approvals with diff previews, `ask`/`auto` policies, session grants, workspace path sandbox, API key stripped from shell commands. |
| **Terminal UI** | Rich streaming output, dim reasoning stream, tool start/finish indicators, todo panels, status summaries, coloured prompt + bottom toolbar. |
| **Codebase awareness** | Working-directory detection (`-C`/`--cwd`), `.gitignore` support (including nested `.gitignore` files), file discovery, binary detection, `PICO.md` loading. |
| **Developer experience** | Interactive chat, one-shot prompts, slash commands, Ctrl+C handling, actionable error hints, JSON config file, `--check` diagnostics, `uv`-managed environment. |

The project's own agent instructions live in [`PICO.md`](PICO.md) — Pico's equivalent of `CLAUDE.md` / `AGENTS.md`. Any workspace you run Pico in can have its own `PICO.md`, which is loaded automatically into the system prompt.

---

## Quick start

### Prerequisites

- [uv](https://docs.astral.sh/uv/) (Python 3.10+; `uv` can manage Python for you).
- An OpenCode API key from [opencode.ai/console](https://opencode.ai/console) → **API keys**.

> **Which key do I need?** The default model, DeepSeek V4.1 Flash 1214 (`deepseek-v4.1-flash`), is served through **OpenCode Go** at `https://opencode.ai/inference/go/openai/v1`. Use a key from a workspace with an active Go subscription. If you are on pay-as-you-go instead, pass `--base-url https://opencode.ai/inference/openai/v1`.

### Install

From the repository:

```powershell
cd C:\Users\admin\Desktop\work\dev\pico
uv sync
uv tool install --editable .
```

`uv tool install --editable .` exposes the global `pico` command (usually in `~/.local/bin`; make sure `uv tool dir --bin` is on your `PATH`). `uv sync` creates the local `.venv` used for development and tests.

Set your key for the current terminal:

```powershell
# PowerShell
$env:OPENCODE_API_KEY = "oc_sk_..."
```

```bash
# bash / zsh
export OPENCODE_API_KEY="oc_sk_..."
```

To persist it on Windows, run `setx OPENCODE_API_KEY "oc_sk_..."` and open a new terminal. On macOS/Linux, add the `export` line to your shell profile. You can also put `"api_key"` in `~/.config/pico/config.json`, but environment variables are safer.

### Run

```powershell
cd C:\path\to\your\project
pico
```

You can also run it without installing the global command:

```powershell
uv run pico          # from the pico repo, using the local .venv
uv run python pico.py  # same thing
```

First stop:

```powershell
pico --check         # show resolved model, URL, workspace, mode, and key status
pico "summarize this repository"
```

---

## Using Pico

### One-shot mode

Pass a prompt to run a single task and exit:

```powershell
pico "Add type hints to src/utils.py and run pytest"
pico --plan "Design a caching layer for the API"
pico --approval auto "Format the Python files under src/"
pico -C C:\work\my-app "Explain how authentication works"
pico --no-reasoning "Fix the failing test"
```

Exit codes: `0` success, `1` model/runtime error or unfinished max-step run, `2` configuration/key error, `130` cancelled.

### Interactive chat

Run `pico` with no prompt to get the prompt and bottom status bar:

```text
pico > ...
```

The toolbar shows mode, model, approval policy, and todo progress. Slash commands are handled locally:

| Command | What it does |
| --- | --- |
| `/help` | Show all commands. |
| `/plan` | Toggle read-only Plan mode. |
| `/plan on` / `/plan off` | Enable or disable Plan mode. |
| `/plan <task>` | Enter Plan mode and immediately run `<task>`. |
| `/act` | Switch to Act mode so edits and commands can run after approval. |
| `/todos` | Re-display the current todo list. |
| `/status` | Show model, provider, base URL, workspace, mode, approvals, todos, message count, context estimate, and reasoning effort. |
| `/clear` | Clear conversation history, todos, and session approvals; start a fresh routing session. |
| `/model [id]` | Show or change the model ID for the rest of the session. |
| `/approval [ask\|auto]` | Show or change the approval policy. |
| `/exit`, `/quit` | Leave Pico. |

Keyboard behaviour:

- **Enter** sends the line.
- **Ctrl+C while idle** warns once; a second consecutive Ctrl+C exits.
- **Ctrl+C while Pico is working** cancels the current turn (including a running shell command) and returns you to the prompt.
- **Ctrl+D** exits.
- Approval prompt: `y` allow once, `n` or **Enter** deny, `a` always allow that tool for this session.

### Plan mode and todos

For any multi-step task, Pico is instructed to call `update_plan` and keep a visible todo list. Plan mode makes this stricter:

```text
pico > /plan add retry logic to the API client
```

In Plan mode:

- Only `read_file`, `list_dir`, `search_files`, and `update_plan` are offered to the model.
- Mutating tools are also blocked in the agent loop if the model calls them anyway.
- Pico investigates read-only, records a todo plan, and tells you how to proceed.

When you are ready:

```text
pico > /act
pico > go ahead
```

In Act mode, Pico keeps using the same todo list, marks each item completed as it goes, and shows the panel each time the list changes.

### Safety and approvals

Every mutating action goes through the permission manager:

| Action | Approval by default? | Preview shown |
| --- | --- | --- |
| `read_file`, `list_dir`, `search_files`, `update_plan` | No | — |
| `write_file`, `edit_file` | **Yes** | Coloured unified diff |
| `run_shell` | **Yes** | Command and working directory |

Approval policies:

- `ask` (default) — ask before each mutating tool call. `a` grants that tool for the rest of the session.
- `auto` — approve everything automatically. Use `--approval auto` for scripts/CI, or `/approval auto` in chat.

In `ask` mode, if stdin is not interactive, mutations are denied instead of hanging. Pico also sandboxes file tools to the workspace root and does not pass its model API key into `run_shell` child environments.

---

## Configuration

Pico works with no configuration file. Settings are layered, lowest to highest:

1. Built-in defaults.
2. User config: `~/.config/pico/config.json`.
3. Project config: `<workspace>/.pico/config.json`.
4. Extra file: `--config FILE`.
5. Environment variables (`PICO_*`).
6. Command-line flags.

Example `~/.config/pico/config.json` (see [`pico.example.json`](pico.example.json) for all fields):

```json
{
  "model": "deepseek-v4.1-flash",
  "reasoning_effort": "high",
  "approval": "ask",
  "max_steps": 30,
  "show_reasoning": true
}
```

Common settings:

| Setting | Default | Notes |
| --- | --- | --- |
| `provider` | `opencode-go` | Also accepts `openai-compatible`. |
| `model` | `deepseek-v4.1-flash` | DeepSeek V4.1 Flash 1214. |
| `base_url` | `https://opencode.ai/inference/go/openai/v1` | Use `https://opencode.ai/inference/openai/v1` for pay-as-you-go. |
| `api_key_env` | `OPENCODE_API_KEY` | Name of the env var holding your key. |
| `reasoning_effort` | `high` | `low`, `high`, `max` for the default model; `none`/`null` omits it. |
| `approval` | `ask` | `ask` or `auto`. |
| `show_reasoning` | `true` | Stream the reasoning summary live; `--no-reasoning` / `PICO_SHOW_REASONING=false` hides it. |
| `max_steps` | `30` | Maximum model calls per user turn. |
| `max_retries` | `4` | Retries for 429/5xx/network errors before any output is shown. |
| `shell_timeout` | `120` | Default seconds for `run_shell` commands. |
| `max_context_tokens` | `128000` | Approximate context budget; older turns are trimmed. |

Every field, environment variable, and CLI flag is documented in [`docs/configuration.md`](docs/configuration.md).

### `PICO.md` (agent instructions)

`PICO.md` is **for the coding agent**, not for users. It is Pico's equivalent of `CLAUDE.md` (Claude Code) or `AGENTS.md` (other coding agents): instructions, conventions, commands, and boundaries that an AI agent should follow while working in the repository.

Place a `PICO.md` at the workspace root. Pico reads it at startup and embeds it in the system prompt with lower priority than safety, permissions, and the user's request. It is not hot-reloaded; restart Pico after editing it. A short example:

```markdown
# PICO.md

- Run tests with `uv run pytest -q`.
- Keep API handlers in `src/api/` and business logic in `src/core/`.
- Never edit generated files under `src/generated/`.
- Mutating operations need explicit user approval.
```

Pico recognizes `PICO.md` / `pico.md` / `Pico.md` (first match wins) and does not read `CLAUDE.md` or `AGENTS.md` automatically. The repository's own [`PICO.md`](PICO.md) is a complete working example.

---

## Project layout

```text
pico/
├── pico.py                   # main entry point: CLI, startup, one-shot runner, banner
├── PICO.md                   # project instructions loaded by Pico itself
├── pyproject.toml            # project metadata, dependencies, `pico` console script
├── uv.lock                   # uv lockfile
├── pico.example.json         # example config with every setting
├── pico_core/
│   ├── agent.py              # agent loop, tool dispatch, cancellation cleanup
│   ├── config.py             # layered config loading and validation
│   ├── codebase.py           # .gitignore-aware discovery, PICO.md, binary detection
│   ├── context.py            # history, system prompt assembly, context trimming
│   ├── prompts.py            # system prompt sections
│   ├── llm.py                # LLMProvider ABC + OpenCode-compatible streaming client
│   ├── planner.py            # validated todo list model
│   ├── permissions.py        # approval requests, policies, session grants
│   ├── ui.py                 # RichUI and NullUI callbacks
│   ├── repl.py               # interactive prompt, toolbar, slash commands
│   ├── errors.py             # ConfigError, LLMError, ToolError, PlanError
│   └── tools/
│       ├── base.py           # Tool registry, ToolContext, validation helpers
│       ├── files.py          # read/write/edit/list/search tools
│       ├── shell.py          # approved shell execution
│       └── plan_tool.py      # update_plan tool
├── docs/
│   ├── flow.md               # whole flow, startup, request lifecycle, project structure
│   ├── agent-loop.md         # agent loop, streaming, retries, termination, cancellation
│   ├── compaction.md         # system prompt, context budget, compaction algorithm
│   ├── tools.md              # every tool's schema, limits, and approval rules
│   ├── configuration.md      # full config/env/CLI reference
│   └── development.md        # uv workflow, tests, and extension guides
└── tests/                    # 138 offline tests, including end-to-end subprocess runs
```

---

## Architecture at a glance

```text
pico.py
  └─ Agent.run_turn(user_input)
       1. append user message
       2. ContextManager.build_messages()  ── system prompt + trimmed history
       3. provider.stream_chat(...)        ── SSE stream → reasoning/text callbacks
       4. if tool_calls:
            for each call:
              approve? → execute tool → append tool result
            loop back to 2
          else: finish turn
```

- **Agent core** knows nothing about Rich or HTTP; it talks to an `LLMProvider` and a UI callback object.
- **LLM client** sends OpenAI Chat Completions requests to OpenCode with streaming enabled, `stream_options.include_usage`, `reasoning_effort`, `User-Agent: pico/<version>`, and a stable `x-opencode-session` header.
- **Streaming parser** handles fragmented tool-call arguments, `reasoning_content`, usage-only final chunks, non-stream JSON fallbacks, SSE comments, and `[DONE]`.
- **Retries** cover 408/409/425/429/5xx and transport errors, honour `Retry-After`, use exponential backoff (capped at 30s), and never retry after output has already been streamed to the screen.
- **Context management** builds the system prompt fresh on every call (mode and todos stay current), then clips old tool output and drops oldest complete turns on a copy of history. Stored history is never mutated by trimming, and every assistant `tool_calls` message keeps its matching `tool` results.
- **Cancellation** is Ctrl+C-safe: if a turn is interrupted during tools, synthetic "Cancelled by user" tool results are inserted for every unanswered call so the next turn remains a valid chat transcript.

Detailed walkthrough of startup, requests, the REPL, exit codes, and every module: [`docs/flow.md`](docs/flow.md). Loop internals are in [`docs/agent-loop.md`](docs/agent-loop.md); context trimming is in [`docs/compaction.md`](docs/compaction.md).

---

## Tools

| Tool | Mutating | Plan mode | Purpose |
| --- | --- | --- | --- |
| `read_file` | No | Yes | Read numbered lines of a UTF-8 file (paged). |
| `write_file` | **Yes** | No | Create or overwrite a file; parents created automatically. |
| `edit_file` | **Yes** | No | Exact-snippet replacement with uniqueness checks. |
| `list_dir` | No | Yes | List a directory's files and subdirectories. |
| `search_files` | No | Yes | Regex content search respecting `.gitignore`. |
| `run_shell` | **Yes** | No | Run a command in the workspace (PowerShell on Windows, bash/sh elsewhere). |
| `update_plan` | No | Yes | Create/update the visible todo list. |

Schemas, limits, error behaviour, and examples are in [`docs/tools.md`](docs/tools.md).

---

## Limitations and notes

- **Text files only** — UTF-8 source files up to 2 MB for reads/searches; binary and non-UTF-8 files are skipped or rejected.
- **Workspace sandbox** — file tools reject paths outside the resolved workspace, including absolute paths and `..` traversal. Discovery never follows symlinks.
- **Shell is not sandboxed** — approved commands run with your user privileges in the workspace. Pico strips its configured API key env vars from the child process, but other environment variables and files remain accessible. Review approvals carefully.
- **Sequential tool calls** — calls in one model response run one after another, each mutation gated individually.
- **Deterministic context trimming** — no extra LLM call is made to summarise dropped turns; a note tells the model how many earlier turns were omitted.
- **No image/PDF input UI** — the API model can accept images, but Pico's tools currently operate on text files.
- **`.gitignore` semantics** — powered by `pathspec`'s `gitignore` pattern; default skipped directories include `.git`, `node_modules`, virtualenvs, caches, `dist`, `build`, and `target`. Add project-specific names with `extra_ignore_dirs`.
- **REPL history** is stored at `~/.config/pico/history` (override with `PICO_HISTORY`).

---

## Development

```powershell
uv sync                            # create .venv and install runtime + dev deps
uv run pytest -q                   # offline test suite
uv run python pico.py --help       # run from the working tree
uv run pico --check                # entry point from the editable install
uv tool install --editable .       # expose/refresh the global `pico` command
```

See [`docs/development.md`](docs/development.md) for test layout, debugging tips, and how to add tools or providers.

---

## Documentation

- [`PICO.md`](PICO.md) — agent instructions Pico loads when working on this repository (its `CLAUDE.md` / `AGENTS.md` equivalent).
- [`docs/flow.md`](docs/flow.md) — whole flow, project structure, startup, request lifecycle, exit codes.
- [`docs/agent-loop.md`](docs/agent-loop.md) — loop internals, streaming, retries, termination, cancellation.
- [`docs/compaction.md`](docs/compaction.md) — system prompt, token budget, and context compaction.
- [`docs/tools.md`](docs/tools.md) — tool reference.
- [`docs/configuration.md`](docs/configuration.md) — configuration, environment, and CLI reference.
- [`docs/development.md`](docs/development.md) — uv workflow, tests, and extension guides.
