# Iterative improvement plan and log

This document records how the benchmark harness was built and how to use it to
improve Pico without changing benchmark tasks or verifiers.

## Phase plan

| Phase | Goal | Verification |
| --- | --- | --- |
| 1. Environment | Install/verify Python, uv, Docker, Harbor; start Docker; confirm `hello-world` | Tool versions + Docker smoke |
| 2. Dataset & configs | Pin Terminal-Bench 2.0 dataset, export all 89 tasks, choose deterministic 10-task pilot, write Oracle/OpenCode/Pico JSON configs | Harbor `--dry-run` reports 10 trials for each config |
| 3. Oracle baseline | Run the 10-task pilot with the model-free Oracle | All 10 oracle trials completed with expected reward; results saved |
| 4. OpenCode-v2 baseline | Run same 10 tasks with OpenCode-v2 `2.4.2` + `deepseek-v4.1-flash` on OpenCode Go; verify actual model/output logs | Real container trial(s) show model served as DeepSeek V4.1 Flash; full pilot saved |
| 5. Pico adapter | Implement `benchmark/agents/pico_agent.py` + headless runner, build wheel, smoke-test one container, run same 10 tasks | Adapter smoke reward/logs + full pilot saved |
| 6. Tooling | Collector, comparison report generator, metadata writer, job inspector | Self-tests and real baseline comparison generated from actual results |
| 7. Iteration | Categorize failures, make one Pico change per iteration, rerun same pilot, compare | New job name + new comparison; previous experiments preserved |

## Baseline invariants

Never change these between experiments being compared:

- Dataset and selected task set (`benchmark/pilot_tasks.txt`), task files,
  instructions, tests, and verifier scripts.
- `n_samples: 1`, `timeout_multiplier: 1.0`, task-default per-phase timeouts.
- Model `opencode-go/deepseek-v4.1-flash` at
  `https://opencode.ai/inference/go/openai/v1`, Chat Completions format.
- Verifier and environment provider (Docker, same host).
- Do not mix in other models or providers. Oracle stays model-free.

If the machine/host or Harbor version changes, record it in metadata and
re-check the Oracle when attributing differences.

## Baseline workflow (reproduce)

```powershell
# 1) Dry runs
uv run python benchmark\scripts\run_experiment.py --config benchmark\configs\pilot-oracle.json --dry-run
uv run python benchmark\scripts\run_experiment.py --config benchmark\configs\pilot-opencode.json --dry-run
uv run python benchmark\scripts\run_experiment.py --config benchmark\configs\pilot-pico.json --dry-run

# 2) Real runs (each uses a new job directory)
uv run python benchmark\scripts\run_experiment.py --config benchmark\configs\pilot-oracle.json --job-name <oracle-job>
uv run python benchmark\scripts\run_experiment.py --config benchmark\configs\pilot-opencode.json --job-name <opencode-job>
uv run python benchmark\scripts\run_experiment.py --config benchmark\configs\pilot-pico.json --job-name <pico-job>

# 3) Collect and compare
uv run python benchmark\scripts\collect_results.py --job-dir benchmark\jobs\<oracle-job> --output benchmark\results\<oracle-job>.json
uv run python benchmark\scripts\collect_results.py --job-dir benchmark\jobs\<opencode-job> --output benchmark\results\<opencode-job>.json
uv run python benchmark\scripts\collect_results.py --job-dir benchmark\jobs\<pico-job> --output benchmark\results\<pico-job>.json
uv run python benchmark\scripts\compare_experiments.py benchmark\results\<oracle-job>.json benchmark\results\<opencode-job>.json benchmark\results\<pico-job>.json --output benchmark\results\<comparison>.md --json-output benchmark\results\<comparison>.json
```

## Failure taxonomy

Use the trial evidence, not guesses, to classify a failed Pico trial:

| Category | Evidence | Typical lever |
| --- | --- | --- |
| `max_steps` | `pico_summary.stop_reason == "max_steps"`, `steps == max_steps` | Better planning, fewer redundant reads, larger `max_steps` if justified |
| `timeout` | Harbor `exception_info` mentions timeout; check agent vs verifier timeout | Reduce wasted shell waits, long builds, or loops; never change task timeouts for a win |
| `wrong_answer_or_tests_failed` | reward 0, stop `complete`, verifier `test-stdout.txt` shows assertion/compile failure | Improve problem-solving, code quality, verification loop |
| `tool_error` | `pico_summary.failed_tool_calls` > 0; inspect `pico_trace.jsonl` `tool_end` with `ok: false` | Fix argument errors, path assumptions, shell quoting |
| `api_error` | `exception_type`/summary error contains `LLMError`, HTTP 4xx/5xx, retries in trace | Handle rate limits/network/retries; do not switch model |
| `agent_install_error` | `exception_info` in setup, `pico-runner.err` empty/missing | Fix adapter packaging/deps; not an agent behavior result |
| `verifier/verifier_environment` | Oracle also fails, or verifier log shows harness error | Investigate infrastructure; exclude from model comparison only with evidence |

## Inspecting one failure

```powershell
uv run python benchmark\scripts\inspect_job.py --job-dir benchmark\jobs\<pico-job> --failed-only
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

1. Pick 1–3 concrete failures; cite the trial directory and evidence.
2. Prefer general fixes (no task names, hard-coded expected outputs, or
   verifier peeking). Do not edit files under `benchmark/datasets/`.
3. Change Pico (or the adapter only if it is a harness bug), rebuild the wheel
   via `run_experiment.py`, and add/keep unit tests.
4. Rerun the exact 10-task pilot under a new `--job-name`. If the adapter or
   harness changes, consider rerunning the OpenCode baseline only if its
   instrument changed; otherwise compare against the saved baseline.
5. Run `collect_results.py` and `compare_experiments.py`; update the log below
   with actual metrics. Do not report estimates as results.
6. Record regressions as well as wins, and keep previous job directories.

## Experiment log

| Experiment | Job name | Change | Passed / Trials | Notes |
| --- | --- | --- | --- | --- |
| Oracle pilot | `pilot-oracle-tb2-20261222` | Model-free reference | 9 / 10 | `qemu-startup` verifier apt-404 infrastructure failure |
| OpenCode-v2 baseline | `pilot-opencode-tb2-20261222` | Unmodified `opencode-v2` 2.4.2 + DeepSeek V4.1 Flash | 7 / 10 | passed `chess-best-move`; failed `adaptive-rejection-sampler`, `large-scale-text-editing`; `qemu-startup` setup apt-404 |
| Pico baseline | `pilot-pico-tb2-20261222` | Pico `0.1.0`, `max_steps: 30`, approval auto | 7 / 10 | passed `large-scale-text-editing`; failed `adaptive-rejection-sampler`, `chess-best-move`; `qemu-startup` setup apt-404 |

Oracle-verified subset (9 tasks excluding `qemu-startup`): OpenCode-v2 7/9
(77.8%), Pico 7/9 (77.8%). Pico used 2,332,978 total tokens vs OpenCode-v2
3,612,097; mean agent duration 142.9 s vs 169.2 s. All fairness checks passed
in `results/pilot-comparison.json`.

(Authoritative outputs are under `benchmark/results/` and
`benchmark/experiments/`; raw job directories are under `benchmark/jobs/`.)

## Baseline observations (actual, from collected results)

These are observed failures to prioritize; they are documented rather than
fixed so the initial Pico baseline stays reproducible.

### `adaptive-rejection-sampler` — reward 0.0 (`complete`, 3 steps)

`pico_trace.jsonl` shows the third model response returned
`finish_reason: "length"`, `completion_tokens: 16384/16384`,
`content_chars: 0`, `tool_calls: 0`, and ~60k characters of reasoning only.
Pico's loop treats a response with no tool calls as completion (`stop_reason:
"complete"`, empty `final_text`), so it stopped without creating `/app/ars.R`.
The verifier then failed with `FileNotFoundError`/missing `ars.R`. A general
improvement would be to treat reasoning-only length-truncated responses as
incomplete (continue/retry with a bounded continuation) instead of completion;
no benchmark-specific logic is needed.

### `chess-best-move` — reward 0.0 (`max_steps`, 30 steps)

Pico spent all 30 model calls and 29 shell calls (819,076 input / 36,323 output
tokens; 3 failed shell calls) without producing `/app/move.txt`. This is a
real capability/efficiency gap: planning and verification around a chess
analysis toolchain, with high context growth per shell call.

### `qemu-startup` — setup error (`NonZeroAgentExitCodeError`)

Pico's adapter setup ran `apt-get install python3-pip python3-venv
ca-certificates` in the task's `debian:bullseye-slim` environment; Debian
bullseye security pool packages returned HTTP 404, so setup exited 100 before
Pico ran. The same apt 404 broke the Oracle's verifier (`curl`/`uvx` missing),
so this task is infrastructure-inconclusive in the current environment, not
evidence about model behavior. Do not edit the task or verifier to mask this;
report it separately and use the Oracle-verified subset for agent comparison.

### Everything else

The other 7 pilot tasks passed for Pico with verifier reward 1.0. The
authoritative per-task steps, tokens, tools, and durations are in
`benchmark/results/pilot-pico-tb2-20261222.json` and the comparison report.

### Head-to-head context from the OpenCode-v2 baseline

- `chess-best-move`: OpenCode-v2 passed in 8 tool calls / 105,818 tokens; Pico
  hit `max_steps` at 30 with 855,399 tokens and no `/app/move.txt`. This is the
  clearest Pico gap: bounded exploration, smaller context growth, and writing
  the required answer file early.
- `large-scale-text-editing`: Pico passed; OpenCode-v2 failed because its Vim
  macros script lacked `:wq`/`:x`. Pico's existing verification behavior was
  better on this task.
- `adaptive-rejection-sampler`: both failed, for different reasons.
  OpenCode-v2 created an implementation and passed 8/9 verifier tests but hit
  an R argument error in one sampling test; Pico never created `ars.R` because
  of the reasoning-only length stop described above.
- Raw pilot totals were 7/10 passed for both agents; on the 9 Oracle-verified
  tasks both were 7/9 (77.8%). Pico used fewer total tokens (2,332,978 vs
  3,612,097) and less mean agent time (142.9 s vs 169.2 s), so the next
  iteration should target the two real failures without regressing the 7
  passes.
