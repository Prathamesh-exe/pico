<p align="center">
  <img src="pico-logo.svg" alt="Pico - pixel PiCO wordmark in retro amber" width="380">
</p>

<p align="center">
  <strong>A small, effective, model-agnostic terminal coding agent. Bring your own key and connect the model endpoint you choose.</strong>
</p>

<p align="center">
  <code>Small</code> · <code>Effective</code> · <code>Terminal-first</code> · <code>Model-agnostic</code>
</p>

Pico is a terminal coding agent. It explores your project, streams answers, edits files, runs commands with your approval, and keeps a visible todo list for multi-step work.

Provider presets, model IDs, endpoints, and API keys are configuration, so the same agent loop and tools work across supported model backends.

## Features

- One-shot prompts and an interactive REPL with streamed reasoning and answers.
- Workspace-aware file tools, approval-gated shell commands, web search, and todo tracking.
- Progressive tool discovery: core tools stay direct while specialized registered tools are discovered and activated on demand.
- Read-only Plan mode and persistent sessions with resume, branching, forking, and compaction.
- Repository exploration with built-in file tools (`list_dir`, `search_files`, `find_files`, `read_file`), progressive-disclosure Markdown skills, Markdown prompt templates, `AGENTS.md` project instructions, and durable project notes in `.pico/memory/`.
- Per-user installation, background update checks, self-update, and clean uninstall.
- Provider keys stay separate from config/conversation: use env/`.env` or gitignored `.pico/auth.json` (`pico auth set <provider>`); they are stripped from shell commands and never enter prompts, sessions, memory, logs, or UI.
- Optional Langfuse tracing for requests, model generations, tools, subagents, sessions, and compaction.

## Install

### One-command install (Linux and macOS)

```sh
curl -fsSL https://raw.githubusercontent.com/Prathamesh-exe/pico/main/install.sh | bash
```

Requires Python 3.10+ and `curl`. The installer verifies the release checksum and installs under `~/.local/share/pico/` with a launcher at `~/.local/bin/pico`, adding that directory to your Bash/Zsh `PATH` once if needed. No `sudo`, clone, or project-local files.

### Development checkout (any OS, including Windows)

```powershell
cd <path-to-pico>
uv sync
```

Optionally install it as an editable tool:

```powershell
uv tool install --editable .
```

Make sure `uv tool dir --bin` is on your `PATH`. `uv tool install pico-agent` and `pipx install pico-agent` also work.

## Usage

### After installing from curl

Open a new terminal if prompted, then set your provider API key directly in the terminal (no `.env` needed):

```sh
cd /path/to/your/project
pico auth set opencode-go    # or: openrouter, openai
pico --check
pico
```

`pico auth set <provider>` prompts with hidden input and stores the key in the current project's gitignored `.pico/auth.json`. Use `pico auth list`, `pico auth status`, and `pico auth remove <provider>` to manage stored keys. Inside Pico, use `/providers` and `/models` to choose your provider and model.

### From a development checkout

Run Pico from the checkout with `uv run python pico.py` (or use `uv tool install --editable . --force` and call `pico` instead):

```powershell
cd <path-to-pico>
uv run python pico.py auth set opencode-go
uv run python pico.py --check
uv run python pico.py
```

`cp .env.example .env` is also supported but optional; environment variables and `.env` take precedence over stored `.pico/auth.json` credentials.

### Common usage

Run `pico --list-models` to see provider presets and model options. Override `provider`, `model`, `base_url`, and `api_key_env` with config files, `PICO_*` environment variables, or CLI flags. For a development checkout, prefix `pico` commands with `uv run python pico.py` or use the editable install.

```powershell
pico auth set opencode-go   # once per project; hidden prompt, no .env required
pico --list-models
pico --check
pico -m <model-id> "Fix the failing test"
pico --provider <preset> --base-url <endpoint> "Run the test suite"
```

Store provider credentials without putting them in config or command history:

```powershell
pico auth set openrouter   # hidden prompt; writes .pico/auth.json atomically and ignores it in .gitignore
pico auth list             # provider names + configured status/source, never keys
pico auth status           # selected provider credential status
pico auth remove openrouter
```

Environment variables take precedence over `.pico/auth.json`. Custom OpenAI-compatible providers can be declared under `providers` in `.pico/config.json` with env references such as `"apiKey": "${MY_API_KEY}"` and optional custom headers; see `pico.example.json`.

In the REPL, use `/providers`, `/models`, `/model`, and `/apikey` to switch settings for the session.

### One-shot mode

```powershell
pico "Add type hints to src/utils.py and run pytest"
pico --plan "Design a caching layer for the API"
pico --approval auto "Format the source files under src/"
pico -C C:\work\my-app "Explain how authentication works"
pico --no-reasoning "Fix the failing test"
```

### Interactive mode

Run `pico` with no prompt to open the REPL.

| Command | Purpose |
| --- | --- |
| `/help` | List commands. |
| `/providers [name\|number]` | List or switch provider presets. |
| `/models [number\|id\|provider]` | List or select model options. |
| `/model [number\|id]` | Show, prompt for, or switch the current model. |
| `/apikey [key\|clear]` | Show credential status/source, or set/clear a session-only inline key. Use `pico auth set <provider>` for persistent storage. |
| `/skill:<name> [arguments]` | Load a skill and send the request with those arguments. |
| `/<template> [arguments]` | Expand a Markdown prompt template from `.pico/prompts/` or `~/.config/pico/prompts/` and send it as the request. |
| `/reload` | Reload skills, prompt templates, and `AGENTS.md` files; report resource warnings. |
| `/plan [on\|off]` / `/plan <task>` | Toggle or enter read-only Plan mode. |
| `/act` | Switch to Act mode so edits and commands can run. |
| `/todos` / `/status` | Show todos, status, and context usage. |
| `/session` | Show the active session id, path, and entry counts. |
| `/new` | Start a new session. |
| `/sessions` | List saved sessions for this workspace. |
| `/resume [number\|id]` | Resume a saved session. |
| `/tree [number\|entry-id]` | Show the session tree or switch the active branch point. |
| `/fork` | Copy the active branch into a new session. |
| `/compact` | Summarize older messages into a checkpoint; raw history is kept. |
| `/memory` | List durable project notes and memory status. |
| `/memory save [--file name] <text>` | Save a durable project note (default `notes.md`). |
| `/memory search <query>` | Search durable project memory. |
| `/update [check\|dismiss]` | Update Pico, check for a newer release, or dismiss the update notice. |
| `/clear` | Start a fresh session and clear todos and session grants. |
| `/approval [ask\|auto]` | Show or change the approval policy. |
| `/exit`, `/quit` | Leave Pico (`Ctrl+D` also works). |

- **Plan mode** is read-only: only inspection tools and `update_plan` are available.
- **Approvals** (`ask` by default): `y` allows once, `n`/Enter denies, `a` allows the tool for the session. `--approval auto` skips prompts.
- **Ctrl+C** cancels the current turn; at an idle prompt, press it twice to exit.
- Type `/help` inside Pico for the full command list, or see `pico --help` for CLI flags.

### Configuration

Settings layer as: defaults → `~/.config/pico/config.json` → `<workspace>/.pico/config.json` → `--config FILE` → `PICO_*` env vars → CLI flags.

| Setting | Default |
| --- | --- |
| `provider` | `opencode-go` preset |
| `model` | Provider preset default |
| `base_url` | Provider preset endpoint |
| `providers` | `{}` (additional/override OpenAI-compatible providers) |
| `api_key_env` | Provider preset key variable |
| `approval` | `ask` |
| `max_steps` | `30` |
| `max_tokens` | `16384` |
| `max_context_tokens` | `128000` |
| `shell_timeout` | `120` |
| `skills_enabled` | `true` |
| `compaction_enabled` | `true` |
| `memory_enabled` | `true` |
| `updates_enabled` | `true` |
| `updates_channel` | `stable` |
| `telemetry_enabled` | `true` (Langfuse via `.pico/auth.json`) |

See `pico.example.json` for every setting with defaults. Provider/model configuration stays in config JSON/env; provider credentials are never written to config/session/memory files. Use environment variables (or `.env`) or store keys in the gitignored `.pico/auth.json` with `pico auth set <provider>`; environment variables win over stored keys. Telemetry credentials also live in `.pico/auth.json` (preserved by auth commands); disable tracing with `telemetry_enabled: false`.

## Update and uninstall

- `pico update` updates in place; `pico update check` only reports whether a newer release exists; `pico --version` prints the installed version. In the REPL use `/update`, `/update check`, and `/update dismiss`.
- Pico checks for releases in the background at most once per 24 hours. When a newer release exists it shows one line: `Update available! Run /update to upgrade PICO.` Nothing is installed automatically.
- `uv` and `pipx` installs update through their package manager; development checkouts use `git pull` and `uv sync`.
- `pico uninstall` removes the installed application, launcher, and its PATH entry while keeping `~/.config/pico/` and `~/.pico/`. `pico uninstall --purge` also deletes those two directories after you type `yes` (`--yes` skips the prompt in scripts). Project `.pico/` data is never removed.
