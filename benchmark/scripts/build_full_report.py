#!/usr/bin/env python3
"""Assemble the full Terminal-Bench 2.0 Pico experiment directory and report.

Reads the raw Harbor job, collected trial data and experiment metadata, then
writes the artifacts required for a full-suite benchmark run:

    benchmark/results/<job-name>/
        metadata.json
        config.yaml
        summary.json
        task_results.json
        task_results.csv
        failure_analysis.md
        logs/
        trajectories/
    benchmark/reports/pico-terminal-bench-2.0-full.md

Use after Harbor's job has finished. Raw Harbor outputs under benchmark/jobs
are never modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_common as common
from collect_results import collect_trial, summarize
from write_experiment_metadata import build_metadata


def _yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    raise TypeError(f"Unsupported YAML scalar: {type(value).__name__}")


def _yaml_lines(value: Any, level: int = 0) -> list[str]:
    prefix = "  " * level
    if isinstance(value, dict):
        if not value:
            return [prefix + "{}"]
        lines: list[str] = []
        for key, item in value.items():
            if isinstance(item, (dict, list)) and item:
                lines.append(f"{prefix}{key}:")
                lines.extend(_yaml_lines(item, level + 1))
            else:
                lines.append(f"{prefix}{key}: {_yaml_scalar(item) if not isinstance(item, (dict, list)) else ('{}' if isinstance(item, dict) else '[]')}")
        return lines
    if isinstance(value, list):
        if not value:
            return [prefix + "[]"]
        lines = []
        for item in value:
            if isinstance(item, dict) and item:
                item_lines = _yaml_lines(item, level + 1)
                lines.append(f"{prefix}- {item_lines[0].strip()}")
                lines.extend(item_lines[1:])
            elif isinstance(item, list) and item:
                item_lines = _yaml_lines(item, level + 1)
                lines.append(f"{prefix}- {item_lines[0].strip()}")
                lines.extend(item_lines[1:])
            else:
                scalar = _yaml_scalar(item) if not isinstance(item, (dict, list)) else ("{}" if isinstance(item, dict) else "[]")
                lines.append(f"{prefix}- {scalar}")
        return lines
    return [prefix + _yaml_scalar(value)]


def dump_yaml(value: Any) -> str:
    return "\n".join(_yaml_lines(value)) + "\n"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(common.REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _clip(text: Any, limit: int = 1200) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _fmt_number(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return str(value)


def _stats(values: list[float]) -> dict[str, Any]:
    import statistics

    if not values:
        return {"n": 0, "sum": None, "mean": None, "median": None, "min": None, "max": None}
    return {
        "n": len(values),
        "sum": round(sum(values), 4),
        "mean": round(sum(values) / len(values), 4),
        "median": round(statistics.median(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }


def _verifier_error_snippet(trial_dir: Path, limit: int = 800) -> str:
    log = trial_dir / "verifier" / "test-stdout.txt"
    if not log.is_file():
        return ""
    text = log.read_text(encoding="utf-8", errors="replace")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    markers = (
        "FAILED",
        "AssertionError",
        "Error:",
        "ERROR:",
        "E   ",
        "fatal:",
        "not found",
        "No such file",
        "Traceback",
    )
    lines = [line for line in lines if any(m in line for m in markers)]
    if not lines:
        lines = [line.strip() for line in text.splitlines() if line.strip()][-8:]
    return _clip(" | ".join(lines[-8:]), limit)


def _trace_context(trace_path: Path) -> dict[str, Any]:
    result = {"exists": trace_path.is_file(), "peak_prompt_tokens": None, "requests": 0, "finish_reasons": []}
    if not trace_path.is_file():
        return result
    peak = None
    requests = 0
    reasons: list[str] = []
    try:
        for line in trace_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("event") == "model_response":
                requests += 1
                prompt = event.get("prompt_tokens")
                if isinstance(prompt, int) and not isinstance(prompt, bool):
                    peak = prompt if peak is None else max(peak, prompt)
                reason = event.get("finish_reason")
                if isinstance(reason, str) and reason:
                    reasons.append(reason)
    except OSError:
        pass
    result.update({"peak_prompt_tokens": peak, "requests": requests, "finish_reasons": sorted(set(reasons))})
    return result


def _raw_trial_map(job_dir: Path) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for path in sorted(job_dir.glob("*/result.json")):
        raw = _read_json(path)
        short = str(raw.get("task_name") or "").split("/")[-1]
        mapping[short] = raw
    return mapping


def _default_classification(trial: dict[str, Any], raw: dict[str, Any], trial_dir: Path) -> dict[str, str]:
    outcome = trial.get("outcome")
    exc_type = str(trial.get("exception_type") or "")
    exc_msg = str(trial.get("exception_message") or "")
    pico = trial.get("pico") or {}
    lower = f"{exc_type} {exc_msg}".lower()
    if outcome == "timeout":
        return {
            "category": "timeout",
            "origin": "execution_or_verifier_timeout",
            "explanation": "Harbor reported a timeout during the trial.",
        }
    if outcome == "error":
        if any(word in lower for word in ("apt-get", "apt install", "could not resolve", "404  not found", "unable to fetch", "no such file or directory", "docker", "image")):
            return {
                "category": "environment_setup_error",
                "origin": "environment",
                "explanation": "Environment or setup command failed before a valid agent/verifier evaluation.",
            }
        if exc_type == "NonZeroAgentExitCodeError":
            return {
                "category": "agent_setup_or_command_error",
                "origin": "environment_or_agent_setup",
                "explanation": "A nonzero command exit aborted the trial; inspect exception.txt/trial.log.",
            }
        return {
            "category": exc_type or "error",
            "origin": "unknown",
            "explanation": "Trial ended with an exception; see exception message and logs.",
        }
    if outcome == "no_reward":
        return {
            "category": "missing_reward",
            "origin": "verifier_or_environment",
            "explanation": "Trial completed without a verifier reward.",
        }
    if outcome == "failed":
        if pico.get("stop_reason") == "max_steps":
            return {
                "category": "max_steps",
                "origin": "agent",
                "explanation": "Pico reached its 30-step limit without completing the task requirements.",
            }
        if pico.get("error_type") or pico.get("error"):
            return {
                "category": str(pico.get("error_type") or "agent_error"),
                "origin": "model_or_agent",
                "explanation": _clip(pico.get("error") or "", 500),
            }
        return {
            "category": "verifier_failed",
            "origin": "agent_or_model",
            "explanation": "Pico completed but the task verifier reported reward 0.",
        }
    return {"category": "past", "origin": "n/a", "explanation": "Passed."}


def _enrich_task(
    trial: dict[str, Any],
    raw: dict[str, Any],
    *,
    metadata: dict[str, Any],
    job_dir: Path,
    overrides: dict[str, dict[str, str]],
) -> dict[str, Any]:
    short = str(trial.get("task_short_name"))
    trial_dir = Path(trial["trial_dir"])
    if not trial_dir.is_absolute():
        trial_dir = common.REPO_ROOT / trial_dir
    task_meta = ((metadata.get("settings") or {}).get("task_metadata") or {}).get(short, {})
    settings = metadata.get("settings") or {}
    trace = _trace_context(trial_dir / "agent" / "pico_trace.jsonl")
    pico = trial.get("pico") or {}
    verifier_snippet = _verifier_error_snippet(trial_dir)
    error_message = trial.get("exception_message") or ""
    relevant_error = error_message or (verifier_snippet if trial.get("outcome") == "failed" else "")
    if not relevant_error and pico.get("error"):
        relevant_error = str(pico.get("error"))
    if not relevant_error and pico.get("stop_reason"):
        relevant_error = f"stop_reason={pico.get('stop_reason')} steps={pico.get('steps')} failed_tool_calls={pico.get('failed_tool_calls')}"
    classification = _default_classification(trial, raw, trial_dir)
    override = overrides.get(short)
    if override:
        classification.update({k: v for k, v in override.items() if k in {"category", "origin", "explanation"}})
    raw_status = trial.get("outcome")
    if trial.get("passed"):
        display_status = "passed"
    elif raw_status == "timeout" or classification["category"] == "timeout":
        display_status = "timeout"
    elif classification["category"] in {"environment_setup_error", "infrastructure_error"}:
        display_status = "infrastructure_error"
    elif raw_status == "failed":
        display_status = "failed"
    else:
        display_status = "error"
    task = {
        "task": short,
        "task_name": trial.get("task_name"),
        "trial_name": trial.get("trial_name"),
        "category": task_meta.get("category"),
        "difficulty": task_meta.get("difficulty"),
        "reward": trial.get("reward"),
        "status": display_status,
        "raw_status": raw_status,
        "passed": bool(trial.get("passed")),
        "agent_time_seconds": trial.get("agent_duration_seconds"),
        "total_time_seconds": trial.get("duration_seconds"),
        "verifier_time_seconds": trial.get("verifier_duration_seconds"),
        "setup_time_seconds": trial.get("setup_duration_seconds"),
        "input_tokens": trial.get("n_input_tokens"),
        "output_tokens": trial.get("n_output_tokens"),
        "cache_tokens": trial.get("n_cache_tokens"),
        "total_tokens": trial.get("total_tokens"),
        "cost_usd": trial.get("cost_usd"),
        "tool_calls": trial.get("tool_calls_total"),
        "failed_tool_calls": trial.get("failed_tool_calls"),
        "steps": trial.get("steps"),
        "stop_reason": trial.get("stop_reason"),
        "context_peak_prompt_tokens": trace.get("peak_prompt_tokens"),
        "model_requests": trace.get("requests"),
        "finish_reasons": trace.get("finish_reasons"),
        "response_models": trial.get("response_models") or [],
        "exception_type": trial.get("exception_type"),
        "failure_category": classification["category"] if not trial.get("passed") else "n/a",
        "failure_origin": classification["origin"] if not trial.get("passed") else "n/a",
        "failure_explanation": classification["explanation"] if not trial.get("passed") else "Passed.",
        "relevant_error": _clip(relevant_error, 1200) if relevant_error else "",
        "verifier_error_excerpt": verifier_snippet,
        "pico_status": pico.get("status"),
        "pico_error": pico.get("error"),
        "pico_hint": pico.get("hint"),
        "agent_timeout_seconds": (settings.get("agent_timeouts_sec") or {}).get(short),
        "verifier_timeout_seconds": (settings.get("verifier_timeouts_sec") or {}).get(short),
        "trial_dir": trial.get("trial_dir"),
        "trace_path": _rel(trial_dir / "agent" / "pico_trace.jsonl") if (trial_dir / "agent" / "pico_trace.jsonl").is_file() else None,
        "verifier_log": _rel(trial_dir / "verifier" / "test-stdout.txt") if (trial_dir / "verifier" / "test-stdout.txt").is_file() else None,
    }
    return task


def _copy_logs_and_trajectories(
    job_dir: Path,
    out_dir: Path,
    job_name: str,
    tasks: list[dict[str, Any]],
) -> dict[str, int]:
    logs_dir = out_dir / "logs"
    traj_dir = out_dir / "trajectories"
    if logs_dir.exists():
        shutil.rmtree(logs_dir)
    if traj_dir.exists():
        shutil.rmtree(traj_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)
    copied_logs = 0
    copied_trajectories = 0

    for src_name, dst_name in (
        (common.LOGS_DIR / f"{job_name}.log", "console.log"),
        (job_dir / "job.log", "job.log"),
        (job_dir / "result.json", "job_result.json"),
    ):
        if src_name.is_file():
            shutil.copy2(src_name, logs_dir / dst_name)
            copied_logs += 1

    for task in tasks:
        trial_dir = Path(task["trial_dir"])
        if not trial_dir.is_absolute():
            trial_dir = common.REPO_ROOT / trial_dir
        task_logs = logs_dir / "tasks" / task["task"]
        task_logs.mkdir(parents=True, exist_ok=True)
        candidates = (
            (trial_dir / "trial.log", task_logs / "trial.log"),
            (trial_dir / "agent" / "pico-runner.out", task_logs / "pico-runner.out"),
            (trial_dir / "agent" / "pico-runner.err", task_logs / "pico-runner.err"),
            (trial_dir / "agent" / "pico_summary.json", task_logs / "pico_summary.json"),
            (trial_dir / "agent" / "pico-runner.exit", task_logs / "pico-runner.exit"),
            (trial_dir / "verifier" / "test-stdout.txt", task_logs / "verifier-test-stdout.txt"),
            (trial_dir / "verifier" / "reward.txt", task_logs / "verifier-reward.txt"),
            (trial_dir / "result.json", task_logs / "result.json"),
        )
        for candidate in (trial_dir / "exception.txt",):
            candidates = (*candidates, (candidate, task_logs / "exception.txt"))
        for src, dst in candidates:
            if src.is_file():
                shutil.copy2(src, dst)
                copied_logs += 1
        trace = trial_dir / "agent" / "pico_trace.jsonl"
        if trace.is_file():
            shutil.copy2(trace, traj_dir / f"{task['task']}.jsonl")
            copied_trajectories += 1
    return {"log_files": copied_logs, "trajectory_files": copied_trajectories}


def _markdown_task_table(tasks: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Task | Category | Difficulty | Reward | Status | Agent time | Total tokens | Tool calls |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for t in tasks:
        reward = "n/a" if t["reward"] is None else f"{float(t['reward']):.1f}"
        agent_time = "n/a" if t["agent_time_seconds"] is None else f"{float(t['agent_time_seconds']):.1f}s"
        lines.append(
            "| `{task}` | {cat} | {diff} | {reward} | {status} | {agent} | {tokens} | {tools} |".format(
                task=t["task"],
                cat=t["category"] or "n/a",
                diff=t["difficulty"] or "n/a",
                reward=reward,
                status=t["status"],
                agent=agent_time,
                tokens=_fmt_number(t["total_tokens"]),
                tools=_fmt_number(t["tool_calls"]),
            )
        )
    return lines


def _render_failure_analysis(failures: list[dict[str, Any]]) -> str:
    lines = [
        "# Failure analysis — full Terminal-Bench 2.0 Pico run",
        "",
        f"Non-passing tasks: {len(failures)} of {len(failures)} listed below.",
        "",
        "A failure is classified as an infrastructure error when the environment,",
        "setup, verifier, or network prevented a valid evaluation of Pico's",
        "solution. Agent/model failures are tasks where Pico had a valid run but",
        "did not satisfy the verifier. Timeouts are reported separately.",
        "",
    ]
    if not failures:
        lines.append("No failed or errored tasks.")
        return "\n".join(lines) + "\n"
    lines.extend(
        [
            "## Summary by category / origin",
            "",
            "| Category | Origin | Count | Tasks |",
            "| --- | --- | --- | --- |",
        ]
    )
    grouped: dict[tuple[str, str], list[str]] = {}
    for f in failures:
        grouped.setdefault((f["failure_category"], f["failure_origin"]), []).append(f["task"])
    for (category, origin), names in sorted(grouped.items()):
        lines.append(f"| {category} | {origin} | {len(names)} | " + ", ".join(f"`{n}`" for n in names) + " |")
    lines.extend(["", "## Per-task details", ""])
    for f in failures:
        lines.extend(
            [
                f"### `{f['task']}` — {f['status']} (reward {_fmt_number(f['reward'])})",
                "",
                f"- **Failure category:** {f['failure_category']}",
                f"- **Origin:** {f['failure_origin']}",
                f"- **Pico stop reason / steps:** {f.get('stop_reason') or 'n/a'} / {f.get('steps') if f.get('steps') is not None else 'n/a'}",
                f"- **Agent time / total tokens / tool calls:** {_fmt_number(f.get('agent_time_seconds'))}s / {_fmt_number(f.get('total_tokens'))} / {_fmt_number(f.get('tool_calls'))}",
                f"- **Exception type:** {f.get('exception_type') or 'none'}",
                f"- **Relevant error:** {_clip(f.get('relevant_error') or f.get('verifier_error_excerpt') or 'none', 800)}",
                f"- **Short explanation:** {f.get('failure_explanation')}",
                f"- **Trial directory:** `{f.get('trial_dir')}`",
                f"- **Trace:** `{f.get('trace_path') or 'not available'}`",
                f"- **Verifier log:** `{f.get('verifier_log') or 'not available'}`",
                "",
            ]
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-name", default="pico-tb2-full-20261223")
    parser.add_argument("--job-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=common.REPO_ROOT / "benchmark/reports/pico-terminal-bench-2.0-full.md")
    parser.add_argument("--overrides", type=Path, default=None, help="JSON mapping task -> failure classification overrides")
    parser.add_argument("--require-finished", action="store_true", default=True)
    args = parser.parse_args(argv)

    job_dir = (args.job_dir or (common.JOBS_DIR / args.job_name)).resolve()
    config_path = (args.config or (common.CONFIGS_DIR / f"{args.job_name}.json")).resolve()
    out_dir = (args.out_dir or (common.RESULTS_DIR / args.job_name)).resolve()
    if not job_dir.is_dir():
        raise SystemExit(f"Job directory not found: {job_dir}")
    config = common.load_json(config_path)
    expected_tasks = common.tasks_from_config(config)
    if len(expected_tasks) != 89:
        raise SystemExit(f"Expected 89 tasks in config, found {len(expected_tasks)}")
    raw_job = _read_json(job_dir / "result.json")
    if args.require_finished and not raw_job.get("finished_at"):
        raise SystemExit(f"Harbor job is not finished yet: {raw_job.get('finished_at')!r}")
    expected_set = set(expected_tasks)
    trial_files = sorted(job_dir.glob("*/result.json"))
    if len(trial_files) != 89:
        raise SystemExit(f"Expected 89 trial result files, found {len(trial_files)}")
    raw_map = _raw_trial_map(job_dir)
    if set(raw_map) != expected_set:
        raise SystemExit(
            f"Trial task set differs from config: missing={sorted(expected_set - set(raw_map))} extra={sorted(set(raw_map) - expected_set)}"
        )

    overrides: dict[str, dict[str, str]] = {}
    if args.overrides and args.overrides.is_file():
        overrides = common.load_json(args.overrides)

    log_path = common.LOGS_DIR / f"{args.job_name}.log"
    metadata = build_metadata(config_path, args.job_name, job_dir, log_path=log_path if log_path.is_file() else None)
    existing_meta_path = common.EXPERIMENTS_DIR / f"{args.job_name}.json"
    if existing_meta_path.is_file():
        existing = common.load_json(existing_meta_path)
        if existing.get("results", {}).get("harbor_exit_code") is not None:
            metadata["results"]["harbor_exit_code"] = existing["results"]["harbor_exit_code"]
    metadata["results"].update(
        {
            "job_id": raw_job.get("id"),
            "job_started_at": raw_job.get("started_at"),
            "job_finished_at": raw_job.get("finished_at"),
            "n_total_trials": raw_job.get("n_total_trials"),
            "job_dir": _rel(job_dir),
        }
    )
    metadata["results"]["status_counts"] = raw_job.get("stats", {})
    metadata["benchmark_notes"] = [
        "Complete official Terminal-Bench 2.0 dataset (Harbor registry terminal-bench/terminal-bench-2, 89 tasks).",
        "Pico source working tree includes the user-requested Anthropic provider/model removal on top of commit 94ba97d54bba3307d1d2209bb84e11ec5fa4cee6; recorded git dirty=true.",
    ]
    metadata["runtime"]["host_resources"] = _host_resources()
    git_diff_info = _git_diff_info()
    metadata["runtime"]["repo"].update(git_diff_info)

    trials = [collect_trial(path, job_dir) for path in trial_files]
    trials.sort(key=lambda t: t["task_short_name"])
    if [t["task_short_name"] for t in trials] != sorted(expected_tasks):
        raise SystemExit("Collected trials do not match the configured 89 task names")

    tasks = [
        _enrich_task(
            trial,
            raw_map[trial["task_short_name"]],
            metadata=metadata,
            job_dir=job_dir,
            overrides=overrides,
        )
        for trial in trials
    ]
    tasks.sort(key=lambda t: t["task"])

    counts = Counter(t["status"] for t in tasks)
    infra_statuses = {"infra_error", "infrastructure_error"}
    passed = sum(1 for t in tasks if t["passed"])
    failed = sum(1 for t in tasks if not t["passed"] and t["failure_category"] not in {
        "environment_setup_error",
        "infrastructure_error",
        "timeout",
    })
    infrastructure_errors = sum(1 for t in tasks if not t["passed"] and t["failure_category"] in {
        "environment_setup_error",
        "infrastructure_error",
    })
    timeouts = sum(1 for t in tasks if t["status"] == "timeout" or t["failure_category"] == "timeout")
    other_errors = len(tasks) - passed - failed - infrastructure_errors - timeouts
    # Avoid double counting a timeout that was put in failed; compute explicitly.
    # Recompute exhaustively from per-task status + classification for clarity.
    passed = sum(1 for t in tasks if t["passed"])
    timeouts = sum(1 for t in tasks if t["status"] == "timeout" or t["failure_category"] == "timeout")
    infra_tasks = [
        t for t in tasks
        if not t["passed"] and t["failure_category"] in {"environment_setup_error", "infrastructure_error"}
        and not (t["status"] == "timeout" or t["failure_category"] == "timeout")
    ]
    infrastructure_errors = len(infra_tasks)
    failed_tasks = [
        t for t in tasks
        if not t["passed"]
        and t["status"] != "timeout"
        and t["failure_category"] != "timeout"
        and t not in infra_tasks
    ]
    failed = len(failed_tasks)
    other_errors = 0
    if passed + failed + infrastructure_errors + timeouts != len(tasks):
        raise SystemExit("Primary metric categories do not sum to total tasks")
    rewards = [float(t["reward"]) if isinstance(t["reward"], (int, float)) else 0.0 for t in tasks]
    mean_reward = round(sum(rewards) / len(rewards), 4)

    agent_times = [float(t["agent_time_seconds"]) for t in tasks if t["agent_time_seconds"] is not None]
    total_times = [float(t["total_time_seconds"]) for t in tasks if t["total_time_seconds"] is not None]
    started = common.parse_ts(raw_job.get("started_at"))
    finished = common.parse_ts(raw_job.get("finished_at"))
    wall = round((finished - started).total_seconds(), 3) if started and finished else None

    usage_tasks = [t for t in tasks if t["total_tokens"] is not None]
    input_total = sum(t["input_tokens"] or 0 for t in tasks if t["total_tokens"] is not None)
    output_total = sum(t["output_tokens"] or 0 for t in tasks if t["total_tokens"] is not None)
    cache_total = sum(t["cache_tokens"] or 0 for t in tasks if t["cache_tokens"] is not None)
    tokens_total = input_total + output_total
    passed_task_tokens = [float(t["total_tokens"]) for t in tasks if t["passed"] and t["total_tokens"] is not None]
    token_mean_per_task = round(tokens_total / len(tasks), 2)
    token_mean_per_usage_task = round(tokens_total / len(usage_tasks), 2) if usage_tasks else None
    token_mean_per_passed = round(sum(passed_task_tokens) / len(passed_task_tokens), 2) if passed_task_tokens else None

    tool_tasks = [t for t in tasks if t["tool_calls"] is not None]
    tool_total = sum(int(t["tool_calls"]) for t in tool_tasks)
    failed_tool_total = sum(int(t["failed_tool_calls"]) for t in tasks if t["failed_tool_calls"] is not None)
    steps_tasks = [t for t in tasks if t["steps"] is not None]
    steps_total = sum(int(t["steps"]) for t in steps_tasks)
    context_peaks = [t["context_peak_prompt_tokens"] for t in tasks if t["context_peak_prompt_tokens"] is not None]

    summary = {
        "schema_version": 1,
        "experiment_id": args.job_name,
        "generated_at": common.utc_now(),
        "dataset": metadata["dataset"],
        "agent": metadata["agent"],
        "primary": {
            "total_tasks": len(tasks),
            "passed_tasks": passed,
            "failed_tasks": failed,
            "infrastructure_errors": infrastructure_errors,
            "timeouts": timeouts,
            "other_errors": other_errors,
            "overall_pass_rate": round(passed / len(tasks), 4),
            "mean_reward": mean_reward,
            "status_counts": dict(sorted(counts.items())),
        },
        "performance": {
            "agent_execution_seconds": _stats(agent_times),
            "total_task_execution_seconds": _stats(total_times),
            "total_wall_clock_seconds": wall,
            "job_started_at": raw_job.get("started_at"),
            "job_finished_at": raw_job.get("finished_at"),
        },
        "model_usage": {
            "trials_with_token_usage": len(usage_tasks),
            "total_input_tokens": input_total,
            "total_output_tokens": output_total,
            "total_tokens": tokens_total,
            "total_cache_tokens": cache_total if cache_total else None,
            "mean_tokens_per_task": token_mean_per_task,
            "mean_tokens_per_task_with_usage": token_mean_per_usage_task,
            "mean_tokens_per_successful_task": token_mean_per_passed,
            "api_cost_usd": "n/a",
            "observed_response_models": metadata.get("model_verification", {}).get("observed_response_models"),
        },
        "agent_efficiency": {
            "total_tool_calls": tool_total,
            "trials_with_tool_usage": len(tool_tasks),
            "mean_tool_calls_per_task": round(tool_total / len(tasks), 2),
            "mean_tool_calls_per_observed_task": round(tool_total / len(tool_tasks), 2) if tool_tasks else None,
            "failed_tool_calls": failed_tool_total,
            "total_steps": steps_total,
            "trials_with_step_usage": len(steps_tasks),
            "average_steps_per_task": round(steps_total / len(tasks), 2),
            "average_steps_per_observed_task": round(steps_total / len(steps_tasks), 2) if steps_tasks else None,
            "context_usage": {
                "metric": "peak prompt_tokens per task from pico_trace.jsonl model_response events",
                "trials_with_context_data": len(context_peaks),
                "mean_peak_prompt_tokens": round(sum(context_peaks) / len(context_peaks), 2) if context_peaks else None,
                "max_peak_prompt_tokens": max(context_peaks) if context_peaks else None,
            },
            "failed_tool_calls_by_tool": {},
        },
    }
    # Failed tool calls by tool from Pico summaries.
    failed_by_tool: Counter[str] = Counter()
    for trial in trials:
        pico = trial.get("pico") or {}
        by_name = pico.get("failed_tool_calls_by_name") if isinstance(pico, dict) else None
        if isinstance(by_name, dict):
            for name, count in by_name.items():
                if isinstance(count, int):
                    failed_by_tool[str(name)] += count
    summary["agent_efficiency"]["failed_tool_calls_by_tool"] = dict(sorted(failed_by_tool.items()))

    failures = [t for t in tasks if not t["passed"]]
    validation = {
        "dataset_source": metadata["dataset"]["source"],
        "dataset_digest": metadata["dataset"]["digest"],
        "configured_tasks": len(expected_tasks),
        "job_trial_results": len(trials),
        "unique_task_results": len({t["task"] for t in tasks}),
        "tasks_match_config": sorted(t["task"] for t in tasks) == sorted(expected_tasks),
        "all_trials_belong_to_job": all(Path(t["trial_dir"]).as_posix().startswith(_rel(job_dir)) for t in tasks),
        "recalculated_pass_rate": round(passed / len(tasks), 4),
        "recalculated_mean_reward": mean_reward,
        "pass_rate_matches_summary": round(passed / len(tasks), 4) == summary["primary"]["overall_pass_rate"],
        "tokens_equal_per_task_sum": tokens_total == sum(int(t["total_tokens"] or 0) for t in tasks),
        "tool_calls_equal_per_task_sum": tool_total == sum(int(t["tool_calls"] or 0) for t in tool_tasks),
        "status_categories_sum_to_total": passed + failed + infrastructure_errors + timeouts == len(tasks),
        "pilot_preserved": all(
            (common.RESULTS_DIR / name).is_file()
            for name in (
                "pilot-pico-tb2-20261222.json",
                "pilot-opencode-tb2-20261222.json",
                "pilot-oracle-tb2-20261222.json",
            )
        ),
    }
    summary["validation"] = validation
    if not all(
        v is True for k, v in validation.items() if isinstance(v, bool)
    ):
        raise SystemExit(f"Validation failed: {validation}")

    out_dir.mkdir(parents=True, exist_ok=True)
    common.write_json(out_dir / "metadata.json", metadata)
    (out_dir / "config.yaml").write_text(dump_yaml(config), encoding="utf-8", newline="\n")
    common.write_json(out_dir / "summary.json", summary)
    task_results_payload = {
        "schema_version": 1,
        "experiment_id": args.job_name,
        "generated_at": common.utc_now(),
        "task_count": len(tasks),
        "tasks": tasks,
    }
    common.write_json(out_dir / "task_results.json", task_results_payload)
    csv_fields = [
        "task",
        "task_name",
        "category",
        "difficulty",
        "reward",
        "status",
        "passed",
        "agent_time_seconds",
        "total_time_seconds",
        "verifier_time_seconds",
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "tool_calls",
        "failed_tool_calls",
        "steps",
        "stop_reason",
        "context_peak_prompt_tokens",
        "failure_category",
        "failure_origin",
        "failure_explanation",
        "exception_type",
        "trial_name",
        "trial_dir",
    ]
    with (out_dir / "task_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(tasks)

    copy_counts = _copy_logs_and_trajectories(job_dir, out_dir, args.job_name, tasks)
    summary["artifacts"] = {
        "out_dir": _rel(out_dir),
        "report": _rel(args.report),
        "log_files": copy_counts["log_files"],
        "trajectory_files": copy_counts["trajectory_files"],
        "raw_job_dir": _rel(job_dir),
    }
    common.write_json(out_dir / "summary.json", summary)
    (out_dir / "failure_analysis.md").write_text(_render_failure_analysis(failures), encoding="utf-8", newline="\n")

    report_lines: list[str] = []
    report_lines.extend(
        [
            "# Pico — Terminal-Bench 2.0 Full Benchmark Report",
            "",
            f"- **Experiment:** `{args.job_name}`",
            f"- **Generated:** {summary['generated_at']}",
            f"- **Dataset:** `{metadata['dataset']['source']}` (version `{metadata['dataset']['version']}`, digest `{metadata['dataset']['digest']}`, {metadata['dataset']['total_tasks']} tasks)",
            f"- **Pico:** version `{metadata['runtime']['repo'].get('pico_package_version')}`, commit `{metadata['runtime']['repo'].get('commit')}` (dirty={metadata['runtime']['repo'].get('dirty')})",
            f"- **Model / endpoint:** `{metadata['agent']['model_name']}` at `{metadata['agent']['base_url']}` ({metadata['agent']['model_api_format']})",
            f"- **Observed response model(s):** {', '.join(metadata['model_verification'].get('observed_response_models') or []) or 'n/a'}",
            f"- **Harbor / Docker:** Harbor `{metadata['runtime']['environment'].get('harbor')}`, Docker `{metadata['runtime']['environment'].get('docker')}`",
            f"- **Host resources:** {metadata['runtime'].get('host_resources', {}).get('cpus', 'n/a')} CPUs, {_fmt_number(metadata['runtime'].get('host_resources', {}).get('memory_mb'))} MB RAM",
            f"- **Raw Harbor job:** `{_rel(job_dir)}`",
            f"- **Artifact directory:** `{_rel(out_dir)}`",
            "",
            "## Configuration",
            "",
            "| Setting | Value |",
            "| --- | --- |",
            f"| Dataset | `terminal-bench/terminal-bench-2` (official Terminal-Bench 2.0, version 1.0.0) |",
            f"| Dataset digest | `{metadata['dataset']['digest']}` |",
            f"| Tasks | {metadata['dataset']['n_selected_tasks']} / {metadata['dataset']['total_tasks']} |",
            f"| Agent | `{metadata['agent'].get('import_path')}` (`{metadata['agent'].get('label')}` {metadata['agent'].get('observed_version')}) |",
            f"| Model | `{metadata['agent']['model_name']}` |",
            f"| Endpoint | `{metadata['agent']['base_url']}` |",
            f"| API format | `{metadata['agent']['model_api_format']}` |",
            f"| Samples / attempts per task | {metadata['settings'].get('n_samples')} / {metadata['settings'].get('attempts_per_task')} |",
            f"| Concurrent trials | {metadata['settings'].get('n_concurrent_trials')} |",
            f"| Timeout multiplier | {metadata['settings'].get('timeout_multiplier')} (task defaults, single attempt) |",
            f"| Pico harness kwargs | `{json.dumps(metadata['agent'].get('kwargs'), ensure_ascii=False)}` |",
            f"| Git commit | `{metadata['runtime']['repo'].get('commit')}` (working tree dirty before/during run: {metadata['runtime']['repo'].get('dirty')}) |",
            f"| Working-tree diff note | {metadata['runtime']['repo'].get('dirty_summary', 'n/a')} |",
            f"| Start / finish (UTC) | {raw_job.get('started_at')} → {raw_job.get('finished_at')} |",
            f"| Total wall-clock | {_fmt_seconds(wall)} |",
            "",
            "## Overall results",
            "",
            "| Primary metric | Value |",
            "| --- | --- |",
            f"| Total tasks | {len(tasks)} |",
            f"| Passed tasks | {passed} |",
            f"| Failed tasks (agent/verifier reward 0) | {failed} |",
            f"| Infrastructure errors | {infrastructure_errors} |",
            f"| Timeouts | {timeouts} |",
            f"| Other errors | {other_errors} |",
            f"| Overall pass rate | {summary['primary']['overall_pass_rate'] * 100:.2f}% ({passed}/{len(tasks)}) |",
            f"| Mean reward (missing reward treated as 0) | {mean_reward:.4f} |",
            f"| Status counts | {json.dumps(summary['primary']['status_counts'], sort_keys=True)} |",
            "",
            "## Performance metrics",
            "",
            "| Metric | Agent execution time (s) | Total task execution time (s) |",
            "| --- | --- | --- |",
            f"| Observations | {summary['performance']['agent_execution_seconds']['n']} | {summary['performance']['total_task_execution_seconds']['n']} |",
            f"| Mean | {_fmt_number(summary['performance']['agent_execution_seconds']['mean'])} | {_fmt_number(summary['performance']['total_task_execution_seconds']['mean'])} |",
            f"| Median | {_fmt_number(summary['performance']['agent_execution_seconds']['median'])} | {_fmt_number(summary['performance']['total_task_execution_seconds']['median'])} |",
            f"| Min | {_fmt_number(summary['performance']['agent_execution_seconds']['min'])} | {_fmt_number(summary['performance']['total_task_execution_seconds']['min'])} |",
            f"| Max | {_fmt_number(summary['performance']['agent_execution_seconds']['max'])} | {_fmt_number(summary['performance']['total_task_execution_seconds']['max'])} |",
            "",
            f"- **Total benchmark wall-clock time:** {_fmt_seconds(wall)}.",
            "- Missing agent/total times correspond to setup/infrastructure errors that never reached that phase.",
            "",
            "## Model usage",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Total input tokens | {_fmt_number(input_total)} |",
            f"| Total output tokens | {_fmt_number(output_total)} |",
            f"| Total tokens (input + output) | {_fmt_number(tokens_total)} |",
            f"| Trials with token usage | {len(usage_tasks)} / {len(tasks)} |",
            f"| Mean tokens per task (all tasks) | {_fmt_number(token_mean_per_task)} |",
            f"| Mean tokens per task with usage | {_fmt_number(token_mean_per_usage_task)} |",
            f"| Mean tokens per successful task | {_fmt_number(token_mean_per_passed)} |",
            f"| Cache tokens | {_fmt_number(summary['model_usage'].get('total_cache_tokens'))} |",
            f"| API cost | {summary['model_usage']['api_cost_usd']} (no priced cost returned) |",
            "",
            "## Agent efficiency",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Total tool calls | {_fmt_number(tool_total)} |",
            f"| Mean tool calls per task | {summary['agent_efficiency']['mean_tool_calls_per_task']:.2f} (all 89 tasks) |",
            f"| Mean tool calls per observed task | {_fmt_number(summary['agent_efficiency']['mean_tool_calls_per_observed_task'])} |",
            f"| Failed tool calls | {_fmt_number(failed_tool_total)} |",
            f"| Average steps per task | {summary['agent_efficiency']['average_steps_per_task']:.2f} (all 89 tasks) |",
            f"| Average steps per observed task | {_fmt_number(summary['agent_efficiency']['average_steps_per_observed_task'])} |",
            f"| Context usage (mean peak prompt tokens) | {_fmt_number(summary['agent_efficiency']['context_usage']['mean_peak_prompt_tokens'])} |",
            f"| Context usage (max peak prompt tokens) | {_fmt_number(summary['agent_efficiency']['context_usage']['max_peak_prompt_tokens'])} |",
            "",
            "Context usage is the high-water prompt token count from `pico_trace.jsonl`",
            "`model_response` events, not an estimated total context-window percentage.",
            "",
            "## Full task-level results",
            "",
        ]
    )
    report_lines.extend(_markdown_task_table(tasks))
    report_lines.extend(
        [
            "",
            "## Failure analysis",
            "",
            f"Detailed per-task evidence is in [`{_rel(out_dir / 'failure_analysis.md')}`](../{_rel(out_dir / 'failure_analysis.md')}) and the raw trial directories.",
            "",
        ]
    )
    if failures:
        report_lines.extend(
            [
                "| Task | Status | Category | Origin | Relevant error / explanation |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for f in failures:
            msg = _clip(f.get("relevant_error") or f.get("verifier_error_excerpt") or f.get("failure_explanation") or "", 260).replace("|", "\\|").replace("\n", " ")
            report_lines.append(
                f"| `{f['task']}` | {f['status']} | {f['failure_category']} | {f['failure_origin']} | {msg} |"
            )
    else:
        report_lines.append("No failed or errored tasks.")
    report_lines.extend(
        [
            "",
            "## Infrastructure limitations",
            "",
            "- Hosted on a Docker Desktop Linux-container host with 4 CPUs and ~6.2 GB RAM; tasks requesting 8 GB (`mcmc-sampling-stan`, `rstan-to-pystan`) exceed physical host RAM and may fail for environment reasons if they allocate above host capacity.",
            "- Some official task images are based on Debian bullseye; archive/security apt repositories currently return HTTP 404 for packages needed by task setup or verifiers. Such failures are environment/infrastructure failures, not Pico capability failures, and are listed separately in the failure analysis.",
            "- No API price is returned by the provider, so `api_cost_usd` is `n/a`; token counts come from actual provider usage metadata.",
            "- The benchmark ran on commit `94ba97d54bba3307d1d2209bb84e11ec5fa4cee6` with the user-requested uncommitted Anthropic provider/model removal in the working tree; the diff summary is recorded in `metadata.json`.",
            "- Raw Harbor trial directories, verifier logs, agent logs, and Pico traces are preserved unchanged under the raw job directory.",
            "",
            "## Reproduction",
            "",
            "```powershell",
            "# From the Pico repository root; activate Docker Desktop and provide OPENCODE_API_KEY in .env",
            "uv run python benchmark\\scripts\\run_experiment.py `",
            f"  --config benchmark\\configs\\{args.job_name}.json `",
            f"  --job-name {args.job_name} --concurrency 2",
            "",
            "uv run python benchmark\\scripts\\build_full_report.py `",
            f"  --job-name {args.job_name}",
            "```",
            "",
            "Artifacts: `benchmark/results/{0}/` and `benchmark/reports/pico-terminal-bench-2.0-full.md`.".format(args.job_name),
            "",
            "## Validation",
            "",
        ]
    )
    for key, value in validation.items():
        report_lines.append(f"- `{key}`: `{value}`")
    report_lines.append("")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(report_lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote artifact directory: {out_dir}")
    print(f"Wrote report: {args.report}")
    print(f"Primary: {passed}/{len(tasks)} passed, failed={failed}, infra={infrastructure_errors}, timeouts={timeouts}")
    return 0


def _fmt_seconds(seconds: float | None) -> str:
    if seconds is None:
        return "n/a"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{seconds:.1f}s ({hours}h {minutes}m {secs}s)"
    return f"{seconds:.1f}s ({minutes}m {secs}s)"


def _host_resources() -> dict[str, Any]:
    out = common.command_output(["docker", "info", "--format", "{{.NCPU}}|{{.MemTotal}}"])
    if not out or "|" not in out:
        return {}
    cpus, mem = out.split("|", 1)
    try:
        return {"cpus": int(cpus), "memory_bytes": int(mem), "memory_mb": round(int(mem) / (1024 * 1024))}
    except ValueError:
        return {}


def _git_diff_info() -> dict[str, Any]:
    names = common.command_output(["git", "diff", "--name-only"], cwd=common.REPO_ROOT)
    diff = common.command_output(["git", "diff"], cwd=common.REPO_ROOT)
    dirty_files = [line for line in (names or "").splitlines() if line.strip()]
    return {
        "dirty_files": dirty_files,
        "dirty_summary": "Anthropic provider/model removal before full benchmark; modified: " + ", ".join(dirty_files) if dirty_files else "clean",
        "tracked_diff_sha256": common.sha256_text(diff) if diff else None,
    }


if __name__ == "__main__":
    raise SystemExit(main())
