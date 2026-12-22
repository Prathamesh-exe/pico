# Configuration

Pico is configured through layered JSON files, environment variables, and CLI flags. All fields are optional; the defaults target DeepSeek V4.1 Flash 1214 on OpenCode Go.

## Precedence

Lowest to highest (later layers override earlier ones):

1. Built-in defaults.
2. User config: `~/.config/pico/config.json` (`Path.home() / ".config" / "pico" / "config.json"`; on Windows typically `C:\Users\<you>\.config\pico\config.json`).
3. Project config: `<workspace>/.pico/config.json`.
4. Extra file: `--config FILE` (must exist; merged over the project/user files).
5. Environment variables (`PICO_*`, described below; empty values are ignored).
6. CLI flags (`-m`, `--base-url`, `--approval`, `--no-reasoning`, etc.).

If `--config` points at the same file as the project config, it is loaded once. Merging is field-by-field; a higher layer only replaces fields it sets.

Config files are strict JSON (UTF-8, optional BOM, no comments or trailing commas). Unknown keys, invalid JSON, type errors, or out-of-range values abort startup with a red **Configuration error** panel and exit code `2`.

TypeScript-style view of the full schema is in [`pico.example.json`](../pico.example.json).

---

## Fields

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `provider` | string | `"opencode-go"` | `opencode-go` or `openai-compatible`. Both use the same OpenAI-compatible streaming client; `openai-compatible` is intended for custom gateways/local servers. |
| `model` | string | `"deepseek-v4.1-flash"` | Model ID sent to the API. The default is DeepSeek V4.1 Flash 1214. |
| `base_url` | string | `"https://opencode.ai/inference/go/openai/v1"` | API root; Pico posts to `<base_url>/chat/completions`. Must be `http(s)` with a host; trailing slashes are stripped. |
| `api_key_env` | string | `"OPENCODE_API_KEY"` | Name of the environment/.env variable that holds the API key. |
| `api_key` | string \| null | `null` | Optional inline key fallback. Trimmed; blank becomes `null`. Prefer the environment variable. Masked as `"***"` in `Config.public_dict()`. |
| `reasoning_effort` | string \| null | `null` | Omitted by default, so the model uses its own reasoning default. Allowed: `low`, `medium`, `high`, `max`; `none`/`off`/`false`/empty/`null` omit the field. DeepSeek V4.1 Flash 1214 supports `low`, `high`, `max`. |
| `max_tokens` | integer ≥ 1 | `16384` | Output token ceiling per response. On reasoning models this includes reasoning tokens, so keep it generous enough for thinking + answer. |
| `temperature` | number 0–2 \| null | `null` | Optional sampling temperature; omitted unless set. Reasoning models usually work best without it. |
| `max_steps` | integer ≥ 1 | `30` | Maximum model requests per user turn. When reached, Pico stops and asks the user to continue. |
| `max_retries` | integer ≥ 0 | `4` | Retry count for retryable failures (429/5xx/408/409/425/network/malformed stream before output). Total attempts = `max_retries + 1`. |
| `retry_base_delay` | number ≥ 0 | `1.0` | Base seconds for exponential backoff (`base * 2^(attempt-1)`, capped at 30 s). `Retry-After` overrides the delay, also capped at 30 s. |
| `timeout` | number > 0 | `300.0` | HTTP timeout in seconds for model requests (read/connect/write/pool; connect is capped at `min(15, timeout)`). Reasoning models can take a while before the first token. |
| `shell_timeout` | number > 0 | `120.0` | Default timeout in seconds for `run_shell`. The effective maximum is 600 s even if a larger default is configured. |
| `approval` | string | `"ask"` | `ask` prompts before every mutating tool; `auto` approves all mutations automatically. |
| `show_reasoning` | boolean | `true` | Whether the UI streams and displays `reasoning_content`. Hiding it does not stop the model from reasoning; it only changes terminal output. |
| `send_reasoning` | boolean | `true` | Include `reasoning_content` (possibly empty) on prior assistant messages when sending history. DeepSeek-compatible endpoints expect this. Set `false` only for strict backends that reject the field. |
| `max_context_tokens` | integer ≥ 1000 | `128000` | Approximate input token budget used for history compaction. The system prompt is excluded from the history budget but subtracted before trimming. See [compaction.md](compaction.md). |
| `extra_ignore_dirs` | array of strings | `[]` | Extra directory names to skip during discovery/search, in addition to the built-in skip list. In config files this must be a JSON array (non-string entries are errors; blank strings are ignored). |

### Normalization and validation notes

- `provider` and `approval` are stripped and lowercased.
- `model`, `base_url`, `api_key_env` are stripped; `model`/`base_url`/`api_key_env` must not be empty after trimming.
- `base_url` must parse as `http` or `https` with a non-empty netloc; trailing slashes are removed.
- `reasoning_effort` is lowercased; `"none"`, `"off"`, `"false"`, and `""` become `None` (field omitted).
- `temperature` accepts ints or floats (not booleans) from 0 to 2 and is converted to `float`.
- Booleans must be real JSON booleans; strings like `"yes"` in config files are rejected (environment variables are parsed separately).
- Integer/number fields reject booleans.
- `extra_ignore_dirs` accepts a list or tuple internally; config files must use an array. Names are matched against directory names at any depth.
- `validate_config()` mutates and returns the same `Config` instance.

---

## Environment variables

Environment overrides are read after config files and before CLI flags. A variable set to the empty string is ignored. Invalid values produce a `ConfigError` naming the variable.

| Variable | Field | Parsing |
| --- | --- | --- |
| `PICO_PROVIDER` | `provider` | Non-empty text. |
| `PICO_MODEL` | `model` | Non-empty text. |
| `PICO_BASE_URL` | `base_url` | Non-empty text, validated as URL. |
| `PICO_API_KEY_ENV` | `api_key_env` | Non-empty text. |
| `PICO_REASONING_EFFORT` | `reasoning_effort` | Text; `none`/`off`/`false`/empty → omitted. |
| `PICO_MAX_TOKENS` | `max_tokens` | Integer. |
| `PICO_TEMPERATURE` | `temperature` | Float, or `none`/`null`/`off`/empty → omitted. |
| `PICO_MAX_STEPS` | `max_steps` | Integer. |
| `PICO_MAX_RETRIES` | `max_retries` | Integer. |
| `PICO_RETRY_BASE_DELAY` | `retry_base_delay` | Float. |
| `PICO_TIMEOUT` | `timeout` | Float. |
| `PICO_SHELL_TIMEOUT` | `shell_timeout` | Float. |
| `PICO_APPROVAL` | `approval` | Text (`ask`/`auto`). |
| `PICO_SHOW_REASONING` | `show_reasoning` | `1/true/yes/on` or `0/false/no/off` (case-insensitive). |
| `PICO_SEND_REASONING` | `send_reasoning` | Boolean as above. |
| `PICO_MAX_CONTEXT_TOKENS` | `max_context_tokens` | Integer. |
| `PICO_EXTRA_IGNORE_DIRS` | `extra_ignore_dirs` | Comma-separated names; whitespace trimmed; empty items dropped. |

### API key resolution

The model API key is resolved once during config loading, in this order (first non-empty value wins):

1. `config.api_key` (from a config file or override; no CLI flag exists);
2. the real process environment variable named by `config.api_key_env` (default `OPENCODE_API_KEY`);
3. `<workspace>/.env`, variable `config.api_key_env`;
4. `~/.config/pico/.env`, variable `config.api_key_env`.

The resolved value is kept in memory on `config.api_key`. Restart Pico after editing a `.env` file since lookup happens at startup. At startup, if no source yields a key, Pico prints the "OpenCode API key required" panel with setup commands and exits `2`. The key is never written back to config files or shown in the UI; `Config.public_dict()` masks it as `"***"`.

### `.env` files

`.env` is intended for local secrets, especially `OPENCODE_API_KEY` (copy `.env.example` to `.env`):

```dotenv
# <workspace>/.env or ~/.config/pico/.env
OPENCODE_API_KEY=oc_sk_...
```

- Parsing is intentionally small: `KEY=VALUE` lines, blank lines and `#` comments, optional `export `, single/double-quoted values (double quotes support `\n`, `\r`, `\t`, `\"`, `\\`), and inline `#` comments after unquoted or quoted values. Malformed lines are ignored. Values may contain `=` (for example `abc==`).
- Empty values are treated as unset, so a blank `OPENCODE_API_KEY=` in a workspace `.env` falls through to `~/.config/pico/.env`.
- Workspace `.env` takes precedence over `~/.config/pico/.env`; a real environment variable takes precedence over both; config `api_key` takes precedence over everything.
- **Only the API key variable named by `api_key_env` is read from `.env`.** Other values are not applied and `.env` is never merged into `os.environ`. In particular, `PICO_*` settings in `.env` are ignored, so a repository's `.env` cannot silently change the base URL, model, or approval policy. Use config files, real environment variables, or CLI flags for those settings.
- `.env` is gitignored (`.env.*` too, except `.env.example`). Commit `.env.example`, never `.env`.
- Because `.env` is not injected into the process environment, approved `run_shell` commands do not inherit values from it; they only see the inherited environment minus the API key variable names.

The environment variables `PICO_DEBUG` and `PICO_HISTORY` are runtime controls, not `Config` fields:

| Variable | Effect |
| --- | --- |
| `PICO_DEBUG` | Any non-empty value makes the CLI/REPL print a Python traceback for unexpected exceptions (normally only a friendly error panel is shown). |
| `PICO_HISTORY` | Overrides the REPL history file path (default `~/.config/pico/history`). |

`run_shell` removes the configured `api_key_env`, `OPENCODE_API_KEY`, and `PICO_API_KEY` from child environments so approved commands do not inherit the model credential.

---

## CLI flags

```text
pico [prompt ...] [-h] [-C DIR] [--config FILE] [-m MODEL] [--provider PROVIDER]
     [--base-url URL] [--approval {ask,auto}] [--plan] [--no-reasoning]
     [--check] [--version]
```

| Flag | Effect |
| --- | --- |
| `prompt ...` (positional) | Words are joined with spaces into one prompt and run once; Pico exits afterwards. Omit for interactive chat. |
| `-C DIR`, `--cwd DIR` | Workspace directory (default: current directory). Must exist. |
| `--config FILE` | Extra JSON config layered over user/project config. Must exist. |
| `-m MODEL`, `--model MODEL` | Override the model ID. |
| `--provider PROVIDER` | Override the provider (`opencode-go` or `openai-compatible`). |
| `--base-url URL` | Override the API base URL. |
| `--approval {ask,auto}` | Override the approval policy. |
| `--plan` | Start in read-only Plan mode (interactive or one-shot). |
| `--no-reasoning` | Set `show_reasoning=false`: hide the reasoning stream. |
| `--check` | Validate config, key presence, and workspace; print the resolved setup; exit `0`. Makes no network request. |
| `--version` | Print `pico 0.1.0` and exit. |
| `-h`, `--help` | Print help and exit. |

`pico --check` reports `model`, `base_url`, `api_key` (whether the env var is set), `workspace`, `mode`, `approvals`, discovered `files`, and whether `PICO.md` was found.

Flags that are not provided are not passed as overrides; CLI flags take precedence over environment variables and all config files. There is no CLI flag to force a missing key or to set `api_key` directly; use the environment variable.

---

## Provider and endpoint presets

### OpenCode Go (default)

```json
{
  "provider": "opencode-go",
  "model": "deepseek-v4.1-flash",
  "base_url": "https://opencode.ai/inference/go/openai/v1",
  "api_key_env": "OPENCODE_API_KEY",
  "reasoning_effort": null
}
```

Use an API key from a workspace with an active OpenCode Go subscription. Requests include `User-Agent: pico/<version>` and a stable `x-opencode-session` header as required by Go.

### OpenCode pay-as-you-go

DeepSeek V4.1 Flash 1214 is also available through Console at the pay-as-you-go endpoint. Change only the base URL (and use a key from a workspace with credit):

```json
{
  "provider": "opencode-go",
  "model": "deepseek-v4.1-flash",
  "base_url": "https://opencode.ai/inference/openai/v1"
}
```

Or pass `--base-url https://opencode.ai/inference/openai/v1` once. (`provider` is mostly a label here; both values use the same OpenAI-compatible implementation.)

### Custom OpenAI-compatible endpoint

Point Pico at any server that implements OpenAI Chat Completions streaming with tool calls:

```json
{
  "provider": "openai-compatible",
  "model": "my-local-model",
  "base_url": "http://127.0.0.1:1234/v1",
  "api_key": "local",
  "api_key_env": "LOCAL_LLM_API_KEY",
  "reasoning_effort": null,
  "send_reasoning": false,
  "max_tokens": 4096,
  "max_context_tokens": 32000
}
```

Notes:

- Pico still sends `Authorization: Bearer <key>`; if the local server ignores auth, any non-empty placeholder in `api_key` or the env var works. Pico requires a non-empty key at startup.
- `reasoning_effort` is omitted by default; set it only if the server accepts the field.
- Set `send_reasoning` to `false` if the server rejects `reasoning_content` on prior assistant messages.
- Adjust `max_context_tokens` and `max_tokens` to fit the local model's real context window.
- Pico always sends `stream: true` and `stream_options.include_usage`; servers that reject `stream_options` are not supported out of the box (use a gateway that tolerates/ignores it).
- The model must support tool/function calling for the agent loop to be useful.

### Faster / cheaper session

```powershell
pico -m deepseek-v4.1-flash-fast "run the tests and fix the first failure"
```

`/model deepseek-v4.1-flash-fast` switches the model inside interactive mode for the rest of the session. `/clear` starts a fresh provider session ID without changing configuration.

### Conservative context budget

```json
{
  "max_context_tokens": 60000,
  "max_tokens": 8192
}
```

See [compaction.md](compaction.md) for how the budget is applied.

---

## Approval policy details

| Policy | Set with | Behaviour |
| --- | --- | --- |
| `ask` (default) | config `"approval": "ask"`, `PICO_APPROVAL=ask`, `--approval ask`, `/approval ask` | Each `write_file`, `edit_file`, and `run_shell` asks for `y` (allow once), `n`/Enter (deny), or `a` (allow this tool for the rest of the session). Non-interactive stdin denies. |
| `auto` | config `"approval": "auto"`, `--approval auto`, `PICO_APPROVAL=auto`, `/approval auto` | Mutating tools run without prompting. Use with care, especially in one-shot/CI contexts. |

Switching policy at runtime with `/approval` clears session grants when the policy actually changes. `/clear` also clears session grants.

Plan mode is separate from approvals: Plan mode removes mutating tools entirely (schemas and execution), so approvals are not involved.

---

## Config file examples

### User config (`~/.config/pico/config.json`)

```json
{
  "model": "deepseek-v4.1-flash",
  "reasoning_effort": null,
  "max_steps": 30,
  "show_reasoning": true
}
```

### Project config (`<project>/.pico/config.json`)

```json
{
  "model": "deepseek-v4.1-flash",
  "approval": "ask",
  "extra_ignore_dirs": ["generated", "vendor"],
  "max_context_tokens": 96000
}
```

Project config is useful for project-specific ignore directories or a preferred model. It is layered over the user config, so fields not listed here (for example `api_key_env`) still come from the user config or defaults.

`.pico/` is in the repository's `.gitignore`; if you commit a project config intentionally, remove that rule. Do not put API keys in project configs.

### One-off override file

```powershell
pico --config .\pico.ci.json --approval auto "apply the formatter and run tests"
```

`pico.ci.json` must be strict JSON (no comments):

```json
{
  "model": "deepseek-v4.1-flash",
  "max_steps": 12,
  "max_tokens": 8192,
  "show_reasoning": false,
  "extra_ignore_dirs": ["generated"]
}
```

---

## PICO.md

`PICO.md` (or `pico.md`) at the workspace root is not a configuration file. It is Pico's equivalent of `CLAUDE.md` / `AGENTS.md` — instructions written for the coding agent that controls part of the system prompt:

- loaded once at startup, up to 24,000 characters; longer files are truncated with a notice;
- embedded under `## Project instructions (PICO.md)` with a reminder that it is subordinate to safety, permissions, and the current request;
- not hot-reloaded — restart Pico to pick up edits;
- passed through the system prompt, so it survives context compaction.

Use it for project conventions, test commands, architecture notes, and boundaries for the agent. The repository's own [PICO.md](../PICO.md) is a full example. Pico does not load `CLAUDE.md` or `AGENTS.md` automatically.

---

## Validation errors

Examples of startup errors (exit code `2`):

```text
Configuration error
Unknown config key(s) in C:\work\app\.pico\config.json: modle
```

```text
Configuration error
PICO_MAX_STEPS must be an integer, got 'many'.
```

```text
Configuration error
base_url must be an http(s) URL, got 'localhost:8080'.
```

```text
OpenCode API key required
No OpenCode API key found for deepseek-v4.1-flash.
...
```

Run `pico --check` after changing configuration to see the resolved effective settings.
