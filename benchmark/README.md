# Pico Terminal-Bench 2.0 benchmark

Reproducible Harbor/Docker benchmark harness for Pico, an OpenCode-v2 baseline,
and a model-free Oracle reference on a deterministic 10-task subset of
Terminal-Bench 2.0 (`terminal-bench/terminal-bench-2@latest`, version `1.0.0`,
dataset digest `sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b`).

## Rules enforced by this harness

- **Model lock:** model-backed runs must use `opencode-go/deepseek-v4.1-flash`
  (DeepSeek V4.1 Flash 1214) through `https://opencode.ai/inference/go/openai/v1`
  with `OPENAI_CHAT_COMPLETIONS`. `run_experiment.py` refuses other models and
  `benchmark/agents/pico_agent.py` rejects any other model slug. Oracle is
  model-free.
- **Fair comparison:** every experiment uses the same 10 local tasks from the
  pinned dataset, one attempt (`n_samples: 1`), `timeout_multiplier: 1.0`,
  task-default timeouts/resources, and the same verifier. Only the agent
  changes.
- **No task or verifier edits:** `benchmark/datasets/terminal-bench-2/` is the
  exported upstream dataset. Do not edit instructions, tests, or verifier
  scripts to improve scores.
- **Preserve experiments:** each run uses a new job name/directory under
  `benchmark/jobs/`. The runner refuses to overwrite an existing job.
- **No credentials in files/logs:** read `OPENCODE_API_KEY` from the gitignored
  `.env` or the process environment. Scripts redact the key from captured logs;
  never commit `.env`, logs, or raw job outputs.

## Layout

| Path | Purpose |
| --- | --- |
| `configs/pilot-oracle.json` | Harbor JobConfig for the model-free Oracle |
| `configs/pilot-opencode.json` | Harbor JobConfig for OpenCode-v2 `2.4.2` + DeepSeek V4.1 Flash |
| `configs/pilot-pico.json` | Harbor JobConfig for the custom Pico adapter (`max_steps: 30`) |
| `configs/other-agent-template.json` | Copy this to benchmark another agent on the same tasks |
| `agents/pico_agent.py` | Harbor `BaseInstalledAgent` adapter for Pico |
| `agents/pico_runner.py` | Headless runner executed inside the task container |
| `scripts/run_experiment.py` | Build wheel (Pico), run Harbor, log output, write metadata |
| `scripts/collect_results.py` | Normalize trials into JSON summary + CSV |
| `scripts/compare_experiments.py` | Fairness checks + Markdown/JSON comparison report |
| `scripts/inspect_job.py` | Print per-trial outcomes and point at logs |
| `scripts/write_experiment_metadata.py` | Standalone experiment metadata writer |
| `pilot_tasks.txt` | The deterministic 10-task selection |
| `datasets/terminal-bench-2/` | Exported 89-task Terminal-Bench 2.0 dataset (gitignored) |
| `experiments/` | Per-job metadata JSON (agent, model, dataset hash, settings, env) |
| `results/` | Collected summaries, trial CSVs, comparison reports (baselines) |
| `jobs/` | Raw Harbor job/trial outputs (gitignored) |
| `logs/` | Runner logs and scratch configs (gitignored) |
| `dist/` | Built `pico_agent-*.whl` wheel (gitignored) |
| `ITERATION.md` | Iterative-improvement workflow and log template |

## 1. Dependency installation

Verified environment: Windows 11 + PowerShell, Python 3.13, `uv 0.13.10`,
Docker 29.9.3 (Docker Desktop/WSL2 Linux containers), Harbor 0.31.0.

```powershell
# From the Pico repository root: C:\Users\admin\Desktop\work\dev\pico
cd C:\Users\admin\Desktop\work\dev\pico

# Python deps and Pico dev environment
uv sync

# Harbor CLI (installed at C:\Users\admin\AppData\Roaming\uv\tools\harbor,
# executable at C:\Users\admin\.local\bin\harbor.exe)
uv tool install harbor
harbor --version

# Docker must be running; verify Linux containers work
docker version
docker run --rm hello-world
```

If `harbor` or `uv` is not on `PATH`, add `%USERPROFILE%\.local\bin` or call
the executable by full path (`scripts/run_experiment.py` also checks that
location). On Windows set `$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'`
if a console shows encoding errors; the scripts set these for child processes.

The Docker host for this pilot had 4 CPUs and about 6.2 GB RAM. Pilot runs use
`n_concurrent_trials: 2` to avoid over-subscribing memory; one of the selected
tasks requests 4 GB RAM.

## 2. Authentication configuration

Create the gitignored `.env` from `.env.example` and set only the OpenCode key:

```dotenv
OPENCODE_API_KEY=oc_sk_...
```

Or export it in the current shell (do not paste it into shared logs):

```powershell
$env:OPENCODE_API_KEY = "oc_sk_..."
```

Harbor does not read Pico's workspace `.env` on its own. `run_experiment.py`
passes `--env-file .env` to Harbor when the file exists, or `--no-env-file`
to use an exported environment variable. Harbor's auth resolver maps the
selected key to the agent process environment; the key value is never stored
in experiment metadata, and runner logs redact it.

Verify the routing without printing the key (the key itself appears only
masked in Harbor's dry-run table):

```powershell
$env:PYTHONPATH = "$PWD\benchmark\agents"
harbor agent auth pico_agent:PicoAgent --json
harbor run -c benchmark\configs\pilot-pico.json --dry-run --env-file .env
harbor run -c benchmark\configs\pilot-opencode.json --dry-run --env-file .env
```

Expected dry-run resolution: model `opencode-go/deepseek-v4.1-flash`, endpoint
`https://opencode.ai/inference/go/openai/v1`, format
`openai_chat_completions`, API key selected from `--api-key-name
OPENCODE_API_KEY`. Harbor prints a harmless LiteLLM warning that
`opencode-go/deepseek-v4.1-flash` is not in its built-in registry; the explicit
endpoint/format/key overrides make the route unambiguous.

## 3. Dataset and pilot selection

The dataset is exported locally so repeated jobs and metadata hashing are
offline-reproducible:

```powershell
harbor download terminal-bench/terminal-bench-2@latest --export -o benchmark\datasets
```

`pilot_tasks.txt` selects 10 tasks deterministically from the 89-task dataset:
CPU-only tasks with agent timeout <= 1200 s and memory <= 4096 MB, sorted by
name, then 10 evenly spaced indices `round(i*(n-1)/9)` for `i=0..9` (57 eligible
tasks). This is a feasibility sample, not a cherry-picked set; it includes
medium/hard tasks across scientific computing, games, security, software
engineering, file operations, debugging, and system administration.

Selected tasks:

```text
adaptive-rejection-sampler
chess-best-move
crack-7z-hash
git-leak-recovery
large-scale-text-editing
modernize-scientific-stack
polyglot-c-py
qemu-startup
sqlite-db-truncate
write-compressor
```

| Task | Category | Difficulty | Agent timeout | Verifier timeout | CPUs | RAM |
| --- | --- | --- | --- | --- | --- | --- |
| `adaptive-rejection-sampler` | scientific-computing | medium | 900 s | 900 s | 1 | 2048 MB |
| `chess-best-move` | games | medium | 900 s | 900 s | 1 | 2048 MB |
| `crack-7z-hash` | security | medium | 900 s | 900 s | 1 | 2048 MB |
| `git-leak-recovery` | software-engineering | medium | 900 s | 900 s | 1 | 2048 MB |
| `large-scale-text-editing` | file-operations | medium | 1200 s | 1200 s | 1 | 2048 MB |
| `modernize-scientific-stack` | scientific-computing | medium | 600 s | 600 s | 1 | 2048 MB |
| `polyglot-c-py` | software-engineering | medium | 900 s | 900 s | 1 | 2048 MB |
| `qemu-startup` | system-administration | medium | 900 s | 900 s | 1 | 4096 MB |
| `sqlite-db-truncate` | debugging | medium | 900 s | 900 s | 1 | 2048 MB |
| `write-compressor` | software-engineering | hard | 900 s | 900 s | 1 | 2048 MB |

Every job runs all 10 tasks once. Per-task agent/verifier timeouts and
resources come from each task's `task.toml`; they are copied verbatim into the
experiment metadata (`settings.agent_timeouts_sec`,
`settings.verifier_timeouts_sec`, `settings.resources`) and checked by
`compare_experiments.py`.

## 4. Running a benchmark (Oracle reference)

The runner creates a fresh job name by default (`<config job_name>-<UTC
timestamp>`), runs Harbor with the config, captures a redacted log under
`benchmark/logs/`, and writes `benchmark/experiments/<job-name>.json`.

```powershell
# Dry run first (no containers)
uv run python benchmark\scripts\run_experiment.py `
  --config benchmark\configs\pilot-oracle.json --dry-run

# Real run; pass an explicit job name to choose a stable directory
uv run python benchmark\scripts\run_experiment.py `
  --config benchmark\configs\pilot-oracle.json `
  --job-name pilot-oracle-tb2-20261222 `
  --concurrency 2
```

Equivalent manual Harbor command from the repository root:

```powershell
$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'
harbor run -c benchmark\configs\pilot-oracle.json `
  --job-name pilot-oracle-tb2-20261222 -o benchmark\jobs -n 2 -y
```

Oracle runs each task's bundled solution script without any model and gives
the reference reward baseline. Inspect output with:

```powershell
uv run python benchmark\scripts\inspect_job.py --job-dir benchmark\jobs\pilot-oracle-tb2-20261222
```

## 5. Benchmarking Pico

Pico needs no source change for headless benchmarking: the existing
`Agent`, `ContextManager`, tool registry, and `create_provider` are used
directly by `benchmark/agents/pico_runner.py`. The adapter:

1. uploads a freshly built `pico_agent-*.whl` into the task container;
2. ensures Python/pip/venv packages, creates `/tmp/pico-venv`, and installs the
   wheel inside the container (the task image is not mutated);
3. runs `pico_runner.py` with the task instruction from a file, `--approval
   auto` semantics (`PermissionManager("auto", AutoApprover())`), model lock
   `deepseek-v4.1-flash`, and Pico's default `max_steps: 30` (overridable in
   the config for later iterations);
4. writes `agent/pico_trace.jsonl` (stream/tool/step/model events; the
   instruction is recorded only as a character count, and no API key is
   written) and `agent/pico_summary.json` (tokens, steps, tool counts,
   response models, stop reason), which Harbor copies into `agent_result`
   metadata.

Run it:

```powershell
uv run python benchmark\scripts\run_experiment.py `
  --config benchmark\configs\pilot-pico.json `
  --job-name pilot-pico-tb2-20261222 `
  --concurrency 2
```

`run_experiment.py` builds the wheel with `uv build --wheel -o benchmark/dist`,
sets `PYTHONPATH=benchmark/agents` so Harbor can import
`pico_agent:PicoAgent`, and passes `--env-file .env`. To do it manually:

```powershell
uv build --wheel -o benchmark\dist
$env:PYTHONPATH = "$PWD\benchmark\agents"
harbor run -c benchmark\configs\pilot-pico.json `
  --job-name pilot-pico-tb2-20261222 -o benchmark\jobs -n 2 -y --env-file .env
```

Pico's token counts come from the provider's reported usage (`prompt_tokens`,
`completion_tokens`). Pico does not receive a priced cost from the endpoint,
so `cost_usd` is `null`/unavailable. Compare Pico's `response_models`
(`deepseek-v4.1-flash`) and `agent_info.version` (`0.1.0`) in trial results to
confirm what actually ran.

## 6. Benchmarking another agent

Copy `configs/other-agent-template.json` to a new config, change `job_name`
and the `agents[]` entry, and keep the same `datasets`/task list, `n_samples`,
concurrency, timeouts, and verifier:

```json
{
  "import_path": "my_module:MyAgent",
  "model_name": "opencode-go/deepseek-v4.1-flash",
  "base_url": "https://opencode.ai/inference/go/openai/v1",
  "model_api_key_name": "OPENCODE_API_KEY",
  "model_api_format": "openai_chat_completions",
  "kwargs": {}
}
```

- For a Harbor built-in agent, replace `import_path` with `"name": "<agent>"`.
- For a custom agent, implement `harbor.agents.installed.base.BaseInstalledAgent`
  (or `BaseAgent` if the loop runs outside the container), declare
  `MODEL_CONNECTION` like `benchmark/agents/pico_agent.py`, and put its module
  on `PYTHONPATH` (or adjust `run_experiment.py`) before invoking Harbor.
- The runner refuses any model slug other than
  `opencode-go/deepseek-v4.1-flash`, and the metadata writer rejects other
  endpoints, so another paid provider or model cannot be mixed into this
  benchmark by accident.
- Do not change task files or verifier scripts. Use a new job name for every
  run, then collect and compare exactly as below.

## 7. Collecting and comparing experiments

```powershell
uv run python benchmark\scripts\collect_results.py `
  --job-dir benchmark\jobs\pilot-oracle-tb2-20261222 `
  --output benchmark\results\pilot-oracle-tb2-20261222.json

uv run python benchmark\scripts\collect_results.py `
  --job-dir benchmark\jobs\pilot-opencode-tb2-20261222 `
  --output benchmark\results\pilot-opencode-tb2-20261222.json

uv run python benchmark\scripts\collect_results.py `
  --job-dir benchmark\jobs\pilot-pico-tb2-20261222 `
  --output benchmark\results\pilot-pico-tb2-20261222.json

uv run python benchmark\scripts\compare_experiments.py `
  benchmark\results\pilot-oracle-tb2-20261222.json `
  benchmark\results\pilot-opencode-tb2-20261222.json `
  benchmark\results\pilot-pico-tb2-20261222.json `
  --output benchmark\results\pilot-comparison.md `
  --json-output benchmark\results\pilot-comparison.json
```

Each collected result JSON contains overall metrics (`summary`) and per-trial
rows. `compare_experiments.py` runs fairness checks (same tasks/digest/content
hash/attempts/timeouts/model/endpoint, observed response model), renders
overall and per-task tables, lists failed trials, and computes head-to-head
pass sets. Metrics definitions:

- **Pass:** verifier reward >= 1.0. Pass rate denominator is all trials,
  including errors/timeouts/no-reward.
- **Durations:** total (trial start to finish), agent execution, verifier,
  and setup, in seconds.
- **Tokens:** input/output/cache/total from provider usage or ATIF
  `final_metrics`; coverage is reported per trial count. Cost is summed only
  when the agent reports it.
- **Tool calls & steps:** Pico uses `pico_summary.json`; other agents use
  `trajectory.json` steps when present. Tool-call instruments can differ
  between agents; use as descriptive evidence, not a strict identity.

## 8. Inspecting failed tasks

Failed trials never stop the job; Harbor records each trial in its own
directory under `benchmark/jobs/<job-name>/<task>__<id>/`.

```powershell
# Quick status table (+ paths to logs) for all trials or only failures
uv run python benchmark\scripts\inspect_job.py `
  --job-dir benchmark\jobs\pilot-pico-tb2-20261222 --failed-only

# Machine-readable per-trial details
uv run python benchmark\scripts\inspect_job.py `
  --job-dir benchmark\jobs\pilot-pico-tb2-20261222 --failed-only --json

# Failed-trial summary from the collected report
uv run python benchmark\scripts\collect_results.py `
  --job-dir benchmark\jobs\pilot-pico-tb2-20261222 --quiet
@'
import json
d=json.load(open(r"benchmark/results/pilot-pico-tb2-20261222.json", encoding="utf-8"))
for item in d["summary"]["failed_trials"]:
    print(item)
'@ | uv run python -
```

Key files inside a trial directory:

| File | What to check |
| --- | --- |
| `result.json` | `verifier_result.rewards.reward`, `exception_info.exception_type/message`, `agent_result` tokens/metadata, timing phases |
| `trial.log` | trial lifecycle messages and failures |
| `agent/pico_summary.json` | Pico stop reason, steps, tool counts, response model, error/hint |
| `agent/pico_trace.jsonl` | per-step model/tool trace: tool args summaries, errors, retries |
| `agent/pico-runner.out` / `.err` | runner final text, traceback, startup errors |
| `agent/` (OpenCode) | `opencode-v2.txt`, `trajectory.json`, trial agent logs |
| `verifier/test-stdout.txt`, `verifier/ctrf.json`, `verifier/reward.txt` | verifier failure output and reward |
| `artifacts/manifest.json` | collected artifact list (if configured) |
| `benchmark/logs/<job-name>.log` | full Harbor console output for the job |

Common failure classes to look for in `exception_info` or `failed_trials`:
`AgentTimeoutError`/timeout (agent hit task timeout), `NonZeroAgentExitCodeError`
(install/runner/API error), verifier failures with reward 0 (agent finished but
tests failed), and Pico `stop_reason: "max_steps"` (agent exhausted the 30-step
budget). A failed Oracle trial should be treated as an infrastructure/task
issue before blaming an agent.

## Baseline results (pilot)

Run date: 2026-12-22 (local host time). Jobs:

| Experiment | Job name | Agent / version | Model | Result |
| --- | --- | --- | --- | --- |
| Oracle | `pilot-oracle-tb2-20261222` | `oracle` 1.0.0 (model-free) | n/a | 9/10 passed (90.0%) |
| OpenCode-v2 baseline | `pilot-opencode-tb2-20261222` | `opencode-v2` 2.4.2 | `opencode-go/deepseek-v4.1-flash` | 7/10 passed (70.0%) |
| Pico baseline | `pilot-pico-tb2-20261222` | `pico` 0.1.0 (`max_steps: 30`) | `opencode-go/deepseek-v4.1-flash` | 7/10 passed (70.0%) |

| Metric | Oracle | OpenCode-v2 | Pico |
| --- | --- | --- | --- |
| Trials / passed / failed / errors / timeouts | 10 / 9 / 1 / 0 / 0 | 10 / 7 / 2 / 1 / 0 | 10 / 7 / 2 / 1 / 0 |
| Pass rate (all 10 trials) | 90.0% | 70.0% | 70.0% |
| Pass rate on Oracle-verified tasks (9 tasks) | 9/9 (100.0%) | 7/9 (77.8%) | 7/9 (77.8%) |
| Mean total trial duration | 131.1 s | 314.4 s | 183.7 s |
| Mean agent duration | 75.8 s | 169.2 s | 142.9 s |
| Total tokens (input + output) | n/a | 3,612,097 (input 3,577,129 / output 34,968) | 2,332,978 (input 2,197,266 / output 135,712) |
| Cache tokens reported | n/a | 3,409,663 | n/a (not reported by Pico) |
| Mean tokens per trial with usage | n/a | 401,344.1 | 259,219.8 |
| Total tool calls (mean/trial with usage) | n/a | 114 (12.7) | 128 (14.2) |
| Cost USD | n/a | unavailable | unavailable |

Per-task rewards (`PASS` = verifier reward 1.0; `FAIL` = reward 0.0):

| Task | Oracle | OpenCode-v2 | Pico |
| --- | --- | --- | --- |
| adaptive-rejection-sampler | PASS | FAIL | FAIL |
| chess-best-move | PASS | PASS | FAIL |
| crack-7z-hash | PASS | PASS | PASS |
| git-leak-recovery | PASS | PASS | PASS |
| large-scale-text-editing | PASS | FAIL | PASS |
| modernize-scientific-stack | PASS | PASS | PASS |
| polyglot-c-py | PASS | PASS | PASS |
| qemu-startup | FAIL | ERROR | ERROR |
| sqlite-db-truncate | PASS | PASS | PASS |
| write-compressor | PASS | PASS | PASS |

Head-to-head: Pico passed `large-scale-text-editing` where OpenCode-v2 failed;
OpenCode-v2 passed `chess-best-move` where Pico failed; both failed
`adaptive-rejection-sampler`; both errored during setup on `qemu-startup`.

Actual failures and errors:

- **Oracle `qemu-startup` (reward 0.0, failed):** the bundled Oracle ran,
  but the task verifier's `apt-get install curl expect` hit HTTP 404s for
  Debian bullseye security packages; `curl`/`uvx` were unavailable and the
  verifier exited without grading the task. This is an infrastructure/verifier
  failure in the current environment, so `qemu-startup` is
  infrastructure-inconclusive and excluded from the Oracle-verified subset.
- **OpenCode-v2 `adaptive-rejection-sampler` (reward 0.0, failed):** verifier
  ran 9 tests; 8 passed, `test_can_generate_standard_distribution_samples`
  failed with R error `'l' must be a single numeric value`.
- **OpenCode-v2 `large-scale-text-editing` (reward 0.0, failed):** verifier
  ran 5 tests; 4 passed, `test_apply_macros_well_formed` failed because the
  macros script was missing `:wq` or `:x`.
- **OpenCode-v2 `qemu-startup` (error, no reward):** setup failed with
  `NonZeroAgentExitCodeError` when `apt-get install curl nodejs npm` hit the
  same Debian bullseye security-repository 404s; the trial never reached the
  agent run.
- **Pico `adaptive-rejection-sampler` (reward 0.0, failed):** Pico stopped
  after 3 steps with `stop_reason: "complete"` and empty final text. The trace
  shows the third model response returned `finish_reason: "length"` with
  16,384 completion tokens and reasoning only (no content, no tool call);
  `/app/ars.R` was never created and 9 verifier tests failed.
- **Pico `chess-best-move` (reward 0.0, failed):** Pico hit `max_steps` at 30
  steps/29 shell calls without producing `/app/move.txt`.
- **Pico `qemu-startup` (error, no reward):** adapter setup failed with
  `NonZeroAgentExitCodeError` because `apt-get install python3-pip
  python3-venv ca-certificates` hit the same Debian bullseye 404s; Pico never
  ran on this task.

Skipped tasks: none within the pilot — all 10 selected tasks were attempted
for all three runners. The 79 non-pilot tasks in the 89-task dataset were not
run because this is a 10-task feasibility pilot, not a full-suite result.

Model verification:

- Pico's provider responses reported `response_model: "deepseek-v4.1-flash"`
  for every completed trial, and experiment metadata records model slug
  `opencode-go/deepseek-v4.1-flash`, endpoint
  `https://opencode.ai/inference/go/openai/v1`, and Pico version `0.1.0`.
- OpenCode-v2 trial logs/argv record `--model=opencode-go/deepseek-v4.1-flash`
  and version `2.4.2`; every completed trial's `agent_result.model_usage` has
  key `opencode-go/deepseek-v4.1-flash` with non-zero usage. Harbor's
  `model_info` shows the same slug and the configured endpoint/API format/key
  mapping.
- All three experiment reports passed all 33 automated fairness checks in
  `results/pilot-comparison.json` (same dataset digest and selected-task
  content hash, same tasks, 1 attempt, same timeouts/settings, same model slug
  and endpoint, non-zero observed model usage).

Limitations:

- 10-task deterministic subset only (57 eligible CPU-only tasks sampled to 10);
  results are directional and not a full Terminal-Bench 2.0 score.
- `qemu-startup` is not a valid agent comparison in this run because current
  Debian bullseye apt mirrors return 404 for packages needed by setup/verifier
  in this environment; raw pass rates include it, and the Oracle-verified
  subset (9 tasks) is shown alongside.
- No priced cost is available from the OpenCode Go endpoint result payloads
  (`cost_usd` is null); token usage is recorded, cost is not estimated.
- Token and tool-call instruments differ: Pico counts its dispatcher calls in
  `pico_summary.json` and does not report cache tokens; OpenCode-v2 counts
  trajectory tool calls and reports cache tokens separately from input/output.
  Compare them as descriptive metrics, not identical units.
- Run order was Oracle, Pico, then OpenCode-v2 on the same 4-CPU / ~6.2 GB host
  with concurrency 2; durations include container setup and image pulls.
- Pico was benchmarked unchanged at its default `max_steps: 30`; no Pico source
  changes or task/verifier modifications were made for these baselines.

Authoritative artifacts:

- `results/pilot-comparison.md`, `results/pilot-comparison.json` — full
  fairness checks, overall/per-task tables, and failure lists
- `results/pilot-oracle-tb2-20261222.json` (+ `.trials.csv`)
- `results/pilot-opencode-tb2-20261222.json` (+ `.trials.csv`)
- `results/pilot-pico-tb2-20261222.json` (+ `.trials.csv`)
- `experiments/pilot-*.json` — agent/model/dataset/settings/runtime/hash
  metadata for each job
- raw Harbor outputs: `jobs/pilot-oracle-tb2-20261222/`,
  `jobs/pilot-opencode-tb2-20261222/`, `jobs/pilot-pico-tb2-20261222/`
  (gitignored, present locally)

## Iterative improvement workflow

See [`ITERATION.md`](ITERATION.md) for the phase plan, failure taxonomy,
iteration checklist, and experiment log. Keep every improvement measurable:
change one behavior at a time, rerun the same pilot with a new job name,
collect, compare against Oracle/OpenCode-v2 and the previous Pico run, and
record actual numbers (never estimate or fabricate scores).
