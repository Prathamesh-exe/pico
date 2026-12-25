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
- Keeps API keys out of shell commands spawned by the agent.

## Usage

Requires `uv` and an API key for a supported model endpoint.

### Install

```powershell
cd <path-to-pico>
uv sync
uv tool install --editable .
cp .env.example .env   # add your provider API key
pico --check
pico
```

Make sure `uv tool dir --bin` is on your `PATH`. Keys resolve from the process environment, then the workspace `.env`, then `~/.config/pico/.env`. `.env` is gitignored and only the configured API key is read from it.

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
| `/plan [on\|off]` / `/plan <task>` | Toggle or enter read-only Plan mode. |
| `/act` | Switch to Act mode so edits and commands can run. |
| `/todos` / `/status` | Show todos, status, and context usage. |
| `/clear` | Clear history, todos, and session grants. |
| `/approval [ask\|auto]` | Show or change the approval policy. |
| `/exit`, `/quit` | Leave Pico (`Ctrl+D` also works). |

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
