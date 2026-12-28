# Iterative improvement plan and log

This document records how to run the benchmark and use it to improve Pico
without changing benchmark tasks or verifiers.

## Benchmark protocol

- Dataset: exported 89-task Terminal-Bench 2.0 (`terminal-bench/terminal-bench-2@latest`,
  version `1.0.0`).
- Full-run config: `benchmark/configs/pico-tb2-full-20261228.json` (all 89 tasks,
  concurrency 2).
- Model lock: `opencode-go/deepseek-v4.1-flash` at
  `https://opencode.ai/inference/go/openai/v1`, Chat Completions format.
- Attempts: one per task (`n_samples: 1`), `timeout_multiplier: 1.0`, default
  task timeouts/resources, Pico `max_steps: 30`, approval `auto`.
- Do not edit files under `benchmark/datasets/` or task verifiers.
- Do not put credentials in files, logs, or metadata. `.env` is gitignored.

## Reproduce the full run

```powershell
# 1) Dry run
uv run python benchmark\scripts\run_experiment.py `
  --config benchmark\configs\pico-tb2-full-20261228.json --dry-run

# 2) Real run (use a new job name each time; concurrency stays 2)
uv run python benchmark\scripts\run_experiment.py `
  --config benchmark\configs\pico-tb2-full-20261228.json `
  --job-name <new-pico-full-job> `
  --concurrency 2

# 3) Collect summary JSON + trial CSV
uv run python benchmark\scripts\collect_results.py `
  --job-name <new-pico-full-job> `
  --metadata benchmark\experiments\<new-pico-full-job>.json
```

The 10-task pilot configs remain available for quick smoke checks, but the
authoritative result is the full 89-task run.

## Failure taxonomy

Use trial evidence, not guesses, to classify a failed Pico trial:

| Category | Evidence | Typical lever |
| --- | --- | --- |
| `max_steps` | `pico_summary.stop_reason == "max_steps"`, `steps == max_steps` | Better planning, fewer redundant reads, larger `max_steps` if justified |
| `timeout` | Harbor `exception_info` mentions timeout; check agent vs environment timeout | Reduce wasted waits, long builds, or loops; never change task timeouts for a win |
| `wrong_answer_or_tests_failed` | reward 0, stop `complete`, verifier `test-stdout.txt` shows assertion/compile failure | Improve problem-solving, code quality, verification loop |
| `tool_error` | `pico_summary.failed_tool_calls` > 0; inspect `pico_trace.jsonl` `tool_end` with `ok: false` | Fix argument errors, path assumptions, shell quoting |
| `api_error` | `exception_type`/summary error contains `LLMError`, HTTP 4xx/5xx, retries in trace | Handle rate limits/network/retries; do not switch model |
| `agent_install_error` | `exception_info` in setup, `pico-runner.err` empty/missing | Fix adapter packaging/deps; record as setup failure |
| `environment_error` | Docker start timeout or package mirror failure before Pico runs | Treat as infrastructure failure; report separately from model failures |

## Inspecting one failure

```powershell
uv run python benchmark\scripts\inspect_job.py `
  --job-name <pico-job> --failed-only

# Then open:
#   benchmark\jobs\<pico-job>\<trial>\agent\pico_summary.json
#   benchmark\jobs\<pico-job>\<trial>\agent\pico_trace.jsonl
#   benchmark\jobs\<pico-job>\<trial>\verifier\test-stdout.txt
#   benchmark\jobs\<pico-job>\<trial>\result.json
```

For trace triage, a compact command is:

```powershell
@'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
for line in p.read_text(encoding="utf-8").splitlines():
    e = json.loads(line)
    if e.get("event") in ("tool_end", "run_error", "runner_error", "retry", "run_end"):
        print(e)
'@ | uv run python benchmark\jobs\<pico-job>\<trial>\agent\pico_trace.jsonl
```

## Iteration checklist

1. Pick 1-3 concrete failures; cite the trial directory and evidence.
2. Prefer general fixes (no task names, hard-coded expected outputs, or
   verifier peeking). Do not edit files under `benchmark/datasets/`.
3. Change Pico (or the adapter only if it is a harness bug), rebuild the wheel
   via `run_experiment.py`, and add/keep unit tests.
4. Rerun the full 89-task benchmark under a new `--job-name` with concurrency 2.
   Use the 10-task pilot only for quick iteration before a full rerun.
5. Collect results and update this log with actual metrics. Never report
   estimates as results.
6. Record regressions as well as wins, and keep previous job directories.

## Experiment log

| Experiment | Job name | Change | Passed / Trials | Notes |
| --- | --- | --- | --- | --- |
| Pico full Terminal-Bench 2.0 | `pico-tb2-full-20261228` | Pico `0.1.0`, commit `96c3364`, `max_steps: 30`, concurrency 2 | **55 / 89 (61.8%)** | 55 graded passes, 30 verifier failures, 2 setup errors (`qemu-alpine-ssh`, `qemu-startup` apt 404), 2 environment timeouts (`mteb-leaderboard`, `mteb-retrieve`); graded pass rate 55/85 (64.7%) |

Authoritative artifacts:

- `results/pico-tb2-full-20261228.md` - full per-task report, category and
  difficulty breakdowns, exceptions, and failure list
- `results/pico-tb2-full-20261228.json` (+ `.trials.csv`)
- `experiments/pico-tb2-full-20261228.json`
- `jobs/pico-tb2-full-20261228/` and `logs/pico-tb2-full-20261228.log`
  (gitignored raw outputs)
