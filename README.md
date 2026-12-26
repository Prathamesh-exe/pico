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

## What it does

- Streams model responses and reasoning in the terminal.
- Reads, writes, edits, searches, and lists files inside the workspace.
- Runs project commands with configurable approval (`ask` or `auto`).
- Supports a read-only Plan mode with todo tracking.
- Offers web search via `ddgs` and approval-gated shell commands.
- Supports one-shot prompts and an interactive REPL.
- Persists append-only JSONL sessions with branching, resume, fork, compaction, and structured LLM checkpoints.
- Builds an optional filesystem repository map under `.pico/` and routes requests to relevant module documentation.
- Discovers Markdown skills in `.pico/skills/` and `~/.pico/skills/`, exposing compact metadata and loading instructions on demand.
- Stores selective durable project notes under `.pico/memory/` and injects only relevant notes into requests.
- Installs per user with one command, checks for updates in the background, and supports self-update and clean uninstall.
- Keeps API keys out of shell commands spawned by the agent.

## Usage

Requires an API key for a supported model endpoint.

### Install (Linux and macOS)

```sh
curl -fsSL https://raw.githubusercontent.com/Prathamesh-exe/pico/main/install.sh | bash
```

The installer needs Python 3.10+ and `curl`. It detects Linux/macOS and `x86_64`/`arm64`, downloads the matching GitHub release, verifies its SHA-256 checksum, installs the application with vendored dependencies under `~/.local/share/pico/`, and creates a launcher at `~/.local/bin/pico`. It adds `~/.local/bin` once to your Bash or Zsh config if needed and never uses `sudo`, clones the repo, or writes project-local files. Open a new terminal if prompted, then verify with `pico --version` and `pico --check`. The installed command uses your current directory as the project workspace from anywhere; relative file paths and project discovery never resolve against the install directory. User config, credentials, sessions, and skills stay in `~/.config/pico/` and `~/.pico/`, separate from the application.

### Install from a checkout (any OS, including Windows)

```powershell
cd <path-to-pico>
uv sync
uv tool install --editable .
cp .env.example .env   # add your provider API key
pico --check
pico
```

Make sure `uv tool dir --bin` is on your `PATH`. `uv tool install pico-agent` and `pipx install pico-agent` are also detected by `pico update` and `pico uninstall`. Keys resolve from the process environment, then the workspace `.env`, then `~/.config/pico/.env`. `.env` is gitignored and only the configured API key is read from it.

### Updates

- `pico update` checks GitHub Releases, verifies the archive checksum, stages and verifies the new application, replaces a standalone install atomically, and rolls back on failure. `pico update check` only reports whether a newer release exists; `pico --version` prints the installed version.
- Standalone installs are updated in place. `uv` and `pipx` installs delegate to `uv tool upgrade pico-agent` or `pipx upgrade pico-agent`; development checkouts are told to `git pull` and `uv sync`.
- In the REPL, `/update` runs an update, `/update check` checks now, and `/update dismiss` suppresses the current notice. Restart Pico after an update.
- After startup Pico checks for releases in the background at most once per 24 hours. The result and notification state live in `~/.config/pico/update-metadata.json`; failures are silent and nothing is installed automatically. When a newer release exists, Pico shows one line: `Update available! Run /update to upgrade PICO.` It appears once per version, stays dismissed for that version, and appears again only for a newer release.
- Configure with `updates_enabled`, `updates_channel` (`stable` or `beta`), `updates_check_on_startup`, `updates_check_interval_hours` (default `24`), and `updates_notify_on_new_release`, or the matching `PICO_UPDATES_*` environment variables.

### Uninstall

`pico uninstall` removes only the globally installed application, managed launcher, installer metadata, and the installer's own PATH block. Configuration and credentials (`~/.config/pico/`), sessions, skills, memory under `~/.pico/`, and project `.pico/` directories are preserved. `pico uninstall --purge` additionally deletes `~/.config/pico/` and `~/.pico/` only after you type `yes` (`--yes` skips the prompt for scripts); project workspaces and their `.pico/` data are never touched. `uv` and `pipx` installs are removed through their package manager, and development checkouts must be removed manually.

### Select a provider or model

Run `pico --list-models` to see built-in provider presets and model options. Override `provider`, `model`, `base_url`, and `api_key_env` with config files, `PICO_*` environment variables, or CLI flags.

```powershell
pico --list-models
pico --check
pico -m <model-id> "Fix the failing test"
pico --provider <preset> --base-url <endpoint> "Run the test suite"
```

In the REPL, use `/providers`, `/models`, `/model`, and `/apikey` to switch configuration for the session.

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
| `/apikey [key\|clear]` | Show or set a session API key. |
| `/skill:<name> [arguments]` | Load a skill's full `SKILL.md` and send the request with those arguments. |
| `/plan [on\|off]` / `/plan <task>` | Toggle or enter read-only Plan mode. |
| `/act` | Switch to Act mode so edits and commands can run. |
| `/todos` / `/status` | Show todos, status, and context usage. |
| `/session` | Show the active session id, path, leaf, and entry counts. |
| `/new` | Start a new session. |
| `/sessions` | List saved sessions for this workspace. |
| `/resume [number\|id]` | Resume a saved session. |
| `/tree [number\|entry-id]` | Show the session tree or switch the active branch point. |
| `/fork` | Copy the active branch into a new session. |
| `/update [check|dismiss]` | Update Pico, check for a newer release, or dismiss the current update notice. |
| `/compact` | Summarize older messages into a structured LLM checkpoint; raw history is kept. |
| `/memory` | List `.pico/memory/` files and durable memory status. |
| `/memory save [--file name] <text>` | Explicitly save a durable project note (default `notes.md`). |
| `/memory search <query>` | Search durable project memory. |
| `/init` | Initialize repository intelligence under `.pico/` if missing. |
| `/map [status\|refresh]` | Generate the repository map, show its status, or refresh stale modules. |
| `/clear` | Start a fresh session and clear todos and session grants. |
| `/approval [ask\|auto]` | Show or change the approval policy. |
| `/exit`, `/quit` | Leave Pico (`Ctrl+D` also works). |

- **Sessions** are saved under `~/.pico/sessions/<project-hash>/<session-id>.jsonl` and are the durable transcript. Each branch keeps its own prompt and tool state; the active context is reconstructed from the latest compaction checkpoint plus retained messages. Compaction is non-destructive and appends records; original entries are never deleted or rewritten.
- **Compaction** runs before requests when estimated context tokens exceed the configured threshold (accounting for reserved output tokens), after large tool results, and for one bounded retry when a provider reports context overflow. Summaries are structured Markdown checkpoints produced by a separate LLM request with no tools; iterative compactions update the previous checkpoint. Summarization failures preserve the original context and are reported by `/compact` or the overflow error hint. `/compact` triggers manual compaction.
- **Durable memory** is selective, explicit, human-readable Markdown under `.pico/memory/` (`index.md`, `notes.md`, `decisions.md`, `architecture-notes.md`, `tasks.md`, or custom `.md` files). Only `/memory save` (or direct editing) writes notes; conversation turns are never auto-saved. Requests receive a compact memory index plus only task-relevant snippets as a separate untrusted `<memory_context>` block; full files are read on demand with `read_file`. This layer is separate from sessions, repository intelligence, and skills.
- **Repository intelligence** is optional and enabled by default. Generated files live in `.pico/PICO-ROUTER.md`, `.pico/index.json`, and `.pico/modules/`. Normal startup only loads the router/index and checks freshness without calling a model; `/init` or `/map` builds the map with bounded read-only exploration agents, and `/map refresh` updates only affected modules. Relevant module docs are added to each request as clearly-labeled untrusted reference context, never to session history. `repository_intelligence_auto_init` can build a static map without model calls.
- **Skills** are Markdown instruction packs at `.pico/skills/<name>/SKILL.md` (project) or `~/.pico/skills/<name>/SKILL.md` (user); project skills override same-named user skills. Only name, description, and location appear in the system prompt, as a separate "Available Skills" section. When relevant, the model reads the skill with `read_file`; `/skill:<name> [arguments]` loads the full instructions explicitly, even when `disable-model-invocation: true` hides the skill from the model list. Supporting `references/`, `scripts/`, and `assets/` files are read on demand and scripts are never executed automatically. `extra_skill_dirs` adds custom search directories after project and user skills.
- **Plan mode** exposes only read-only tools plus `update_plan`.
- **Approvals** (`ask` by default): `y` allows once, `n`/Enter denies, `a` allows the tool for the session. `--approval auto` skips prompts.
- **Ctrl+C** cancels the current turn; at an idle prompt, press it twice to exit.

### Configuration

Settings layer as: defaults → `~/.config/pico/config.json` → `<workspace>/.pico/config.json` → `--config FILE` → `PICO_*` env vars → CLI flags.

| Setting | Default |
| --- | --- |
| `provider` | Built-in default provider preset |
| `model` | Selected preset's default model |
| `base_url` | Selected preset's endpoint |
| `api_key_env` | Selected preset's API-key variable |
| `reasoning_effort` | `null` (model default) |
| `approval` | `ask` |
| `max_steps` | `30` |
| `max_tokens` | `16384` |
| `max_context_tokens` | `128000` |
| `shell_timeout` | `120` |
| `repository_intelligence` | `true` |
| `repository_intelligence_auto_init` | `false` |
| `repository_intelligence_lazy_refresh` | `false` |
| `repository_intelligence_max_agents` | `3` |
| `repository_intelligence_ignore_dirs` | `[]` |
| `repository_intelligence_ignore_patterns` | `[]` |
| `repository_intelligence_context_tokens` | `1600` |
| `repository_intelligence_use_agents` | `true` |
| `skills_enabled` | `true` |
| `extra_skill_dirs` | `[]` |
| `compaction_enabled` | `true` |
| `compaction_trigger_threshold` | `0.8` |
| `compaction_reserve_tokens` | `8192` |
| `compaction_keep_recent_tokens` | `16000` |
| `memory_enabled` | `true` |
| `memory_context_tokens` | `800` |
| `updates_enabled` | `true` |
| `updates_channel` | `stable` (or `beta`) |
| `updates_check_on_startup` | `true` |
| `updates_check_interval_hours` | `24` |
| `updates_notify_on_new_release` | `true` |
