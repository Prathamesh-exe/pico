#!/usr/bin/env python3
"""Collect Harbor trial results into a normalized JSON summary and trial CSV.

Example:
    uv run python benchmark/scripts/collect_results.py \
        --job-dir benchmark/jobs/pilot-oracle-tb2-20261222 \
        --output benchmark/results/pilot-oracle-tb2-20261222.json
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_common as common


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _as_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _clip(text: Any, limit: int = 2000) -> str | None:
    if text is None:
        return None
    text = str(text)
    return text if len(text) <= limit else text[:limit] + f"... [{len(text) - limit} chars omitted]"


def _reward_from_result(data: dict[str, Any]) -> float | None:
    verifier = data.get("verifier_result")
    if not isinstance(verifier, dict):
        return None
    rewards = verifier.get("rewards")
    if not isinstance(rewards, dict) or not rewards:
        return None
    primary = rewards.get("reward")
    value = _as_float(primary)
    if value is not None:
        return value
    for candidate in rewards.values():
        value = _as_float(candidate)
        if value is not None:
            return value
    return None


def _agent_version(data: dict[str, Any]) -> str | None:
    info = data.get("agent_info") or {}
    version = info.get("version")
    if version is None or str(version) == "unknown":
        return None
    return str(version)


def _parse_trajectory(trial_dir: Path) -> dict[str, Any]:
    """Read an optional ATIF trajectory for tool-call/model details."""
    result: dict[str, Any] = {
        "path": None,
        "model_name": None,
        "tool_calls_total": None,
        "tool_calls_by_name": {},
        "final_metrics": None,
    }
    candidates = [
        trial_dir / "agent" / "trajectory.json",
        trial_dir / "agent" / "opencode-v2" / "trajectory.json",
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        return result
    try:
        data = common.load_json(path)
    except (OSError, ValueError):
        return result
    if not isinstance(data, dict):
        return result
    result["path"] = path
    agent = data.get("agent")
    if isinstance(agent, dict):
        for key in ("model_name", "model"):
            if isinstance(agent.get(key), str) and agent[key]:
                result["model_name"] = agent[key]
                break
    steps = data.get("steps")
    if isinstance(steps, list):
        total = 0
        counts: Counter[str] = Counter()
        for step in steps:
            if not isinstance(step, dict):
                continue
            tool_calls = step.get("tool_calls")
            if not isinstance(tool_calls, list):
                continue
            for call in tool_calls:
                if not isinstance(call, dict):
                    continue
                name = (
                    call.get("function_name")
                    or call.get("tool_name")
                    or call.get("name")
                    or "unknown"
                )
                counts[str(name)] += 1
                total += 1
        result["tool_calls_total"] = total
        result["tool_calls_by_name"] = dict(sorted(counts.items()))
    metrics = data.get("final_metrics")
    if isinstance(metrics, dict):
        result["final_metrics"] = metrics
    return result


def collect_trial(trial_file: Path, job_dir: Path) -> dict[str, Any]:
    data = common.load_json(trial_file)
    trial_dir = trial_file.parent
    config = data.get("config") or {}
    agent_config = config.get("agent") or {}
    info = data.get("agent_info") or {}
    agent_result = data.get("agent_result") or {}
    metadata = agent_result.get("metadata") if isinstance(agent_result, dict) else None
    pico_meta = metadata.get("pico") if isinstance(metadata, dict) else None
    if not isinstance(pico_meta, dict):
        pico_meta = None

    reward = _reward_from_result(data)
    exception_info = data.get("exception_info")
    exception_type = None
    exception_message = None
    if isinstance(exception_info, dict):
        exception_type = exception_info.get("exception_type") or "Exception"
        exception_message = _clip(
            exception_info.get("exception_message") or exception_info.get("message") or ""
        )

    if exception_info:
        combined = f"{exception_type or ''} {exception_message or ''}".lower()
        outcome = "timeout" if "timeout" in combined or "timed out" in combined else "error"
    elif reward is None:
        outcome = "no_reward"
    elif reward >= 1.0:
        outcome = "passed"
    else:
        outcome = "failed"
    passed = outcome == "passed"

    total_duration = (
        round(
            (
                (common.parse_ts(data.get("finished_at")) or common.parse_ts(""))
                - (common.parse_ts(data.get("started_at")) or common.parse_ts(""))
            ).total_seconds(),
            3,
        )
        if common.parse_ts(data.get("finished_at")) and common.parse_ts(data.get("started_at"))
        else None
    )
    agent_duration = common.duration_seconds(data.get("agent_execution"))
    verifier_duration = common.duration_seconds(data.get("verifier"))
    environment_setup_duration = common.duration_seconds(data.get("environment_setup"))
    agent_setup_duration = common.duration_seconds(data.get("agent_setup"))
    setup_parts = [d for d in (environment_setup_duration, agent_setup_duration) if d is not None]
    setup_duration = round(sum(setup_parts), 3) if setup_parts else None

    trajectory = _parse_trajectory(trial_dir)
    final_metrics = trajectory["final_metrics"] or {}

    n_input = _as_int(agent_result.get("n_input_tokens"))
    if n_input is None:
        n_input = _as_int(final_metrics.get("total_prompt_tokens"))
    n_output = _as_int(agent_result.get("n_output_tokens"))
    if n_output is None:
        n_output = _as_int(final_metrics.get("total_completion_tokens"))
    n_cache = _as_int(agent_result.get("n_cache_tokens"))
    if n_cache is None:
        n_cache = _as_int(final_metrics.get("total_cached_tokens"))
    cost_usd = _as_float(agent_result.get("cost_usd"))
    if cost_usd is None:
        cost_usd = _as_float(final_metrics.get("total_cost_usd"))
    total_tokens = None
    if n_input is not None or n_output is not None:
        total_tokens = (n_input or 0) + (n_output or 0)

    tool_calls_total = None
    tool_calls_by_name: dict[str, int] = {}
    failed_tool_calls = None
    failed_tool_calls_by_name: dict[str, int] = {}
    steps = None
    stop_reason = None
    response_models: list[str] = []
    tool_usage_source = None
    if pico_meta is not None:
        tool_calls_total = _as_int(pico_meta.get("tool_calls"))
        raw_by_name = pico_meta.get("tool_calls_by_name")
        if isinstance(raw_by_name, dict):
            tool_calls_by_name = {str(k): int(v) for k, v in raw_by_name.items() if _as_int(v) is not None}
        failed_tool_calls = _as_int(pico_meta.get("failed_tool_calls"))
        raw_failed = pico_meta.get("failed_tool_calls_by_name")
        if isinstance(raw_failed, dict):
            failed_tool_calls_by_name = {
                str(k): int(v) for k, v in raw_failed.items() if _as_int(v) is not None
            }
        steps = _as_int(pico_meta.get("steps"))
        stop_reason = pico_meta.get("stop_reason") or pico_meta.get("status")
        raw_models = pico_meta.get("response_models")
        if isinstance(raw_models, list):
            response_models = [str(m) for m in raw_models if isinstance(m, str) and m]
        tool_usage_source = "pico_summary"
    elif trajectory["tool_calls_total"] is not None:
        tool_calls_total = trajectory["tool_calls_total"]
        tool_calls_by_name = trajectory["tool_calls_by_name"]
        tool_usage_source = "trajectory"

    model_info = info.get("model_info")
    response_model = trajectory["model_name"]
    if response_model and response_model not in response_models:
        response_models.append(response_model)

    try:
        trial_dir_rel = trial_dir.resolve().relative_to(common.REPO_ROOT.resolve()).as_posix()
    except ValueError:
        trial_dir_rel = str(trial_dir)

    return {
        "task_name": data.get("task_name"),
        "task_short_name": str(data.get("task_name") or "").split("/")[-1],
        "trial_name": data.get("trial_name") or trial_dir.name,
        "trial_dir": trial_dir_rel,
        "outcome": outcome,
        "passed": passed,
        "reward": reward,
        "reward_valid": data.get("reward_valid"),
        "exception_type": exception_type,
        "exception_message": exception_message,
        "started_at": data.get("started_at"),
        "finished_at": data.get("finished_at"),
        "duration_seconds": total_duration,
        "agent_duration_seconds": agent_duration,
        "verifier_duration_seconds": verifier_duration,
        "environment_setup_seconds": environment_setup_duration,
        "agent_setup_seconds": agent_setup_duration,
        "setup_duration_seconds": setup_duration,
        "n_input_tokens": n_input,
        "n_output_tokens": n_output,
        "n_cache_tokens": n_cache,
        "total_tokens": total_tokens,
        "cost_usd": cost_usd,
        "steps": steps,
        "stop_reason": stop_reason,
        "tool_calls_total": tool_calls_total,
        "tool_calls_by_name": tool_calls_by_name,
        "failed_tool_calls": failed_tool_calls,
        "failed_tool_calls_by_name": failed_tool_calls_by_name,
        "tool_usage_source": tool_usage_source,
        "model_info": model_info,
        "agent_name": info.get("name") or agent_config.get("name"),
        "agent_version": _agent_version(data),
        "agent_config": {
            key: agent_config.get(key)
            for key in (
                "name",
                "import_path",
                "model_name",
                "base_url",
                "model_api_format",
                "kwargs",
            )
        },
        "response_models": sorted(set(response_models)),
        "pico": {
            key: pico_meta.get(key)
            for key in (
                "status",
                "stop_reason",
                "steps",
                "elapsed_seconds",
                "max_steps",
                "workspace",
                "error_type",
                "error",
                "hint",
            )
        }
        if pico_meta is not None
        else None,
    }


def _numbers(values: list[float | None]) -> list[float]:
    return [float(v) for v in values if v is not None]


def _stats(values: list[float | None]) -> dict[str, Any]:
    clean = _numbers(values)
    if not clean:
        return {"sum": None, "mean": None, "median": None, "min": None, "max": None, "n": 0}
    return {
        "sum": round(sum(clean), 4),
        "mean": round(sum(clean) / len(clean), 4),
        "median": round(statistics.median(clean), 4),
        "min": round(min(clean), 4),
        "max": round(max(clean), 4),
        "n": len(clean),
    }


def summarize(trials: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(trials)
    outcomes = Counter(t["outcome"] for t in trials)
    passed = outcomes["passed"]

    tool_counts = [t["tool_calls_total"] for t in trials if t["tool_calls_total"] is not None]
    by_name: Counter[str] = Counter()
    failed_by_name: Counter[str] = Counter()
    for trial in trials:
        for name, count in (trial.get("tool_calls_by_name") or {}).items():
            by_name[name] += int(count)
        for name, count in (trial.get("failed_tool_calls_by_name") or {}).items():
            failed_by_name[name] += int(count)

    def rate(count: int) -> float | None:
        return round(count / n, 4) if n else None

    total_tokens_values = [t["total_tokens"] for t in trials if t["total_tokens"] is not None]
    input_values = [t["n_input_tokens"] for t in trials if t["n_input_tokens"] is not None]
    output_values = [t["n_output_tokens"] for t in trials if t["n_output_tokens"] is not None]
    cache_values = [t["n_cache_tokens"] for t in trials if t["n_cache_tokens"] is not None]
    costs = [t["cost_usd"] for t in trials if t["cost_usd"] is not None]
    token_trials = len(total_tokens_values)
    tool_trials = len(tool_counts)
    total_tool_calls = sum(tool_counts) if tool_trials else None

    failed_tasks = [
        {
            "task_short_name": t["task_short_name"],
            "trial_name": t["trial_name"],
            "outcome": t["outcome"],
            "reward": t["reward"],
            "exception_type": t["exception_type"],
            "exception_message": _clip(t["exception_message"], 600),
            "stop_reason": t["stop_reason"],
        }
        for t in trials
        if not t["passed"]
    ]

    return {
        "n_trials": n,
        "n_passed": passed,
        "n_failed": outcomes["failed"],
        "n_errors": outcomes["error"],
        "n_timeouts": outcomes["timeout"],
        "n_no_reward": outcomes["no_reward"],
        "pass_rate": rate(passed),
        "fail_rate": rate(outcomes["failed"]),
        "error_rate": rate(outcomes["error"]),
        "timeout_rate": rate(outcomes["timeout"]),
        "duration_seconds": _stats([t["duration_seconds"] for t in trials]),
        "agent_duration_seconds": _stats([t["agent_duration_seconds"] for t in trials]),
        "verifier_duration_seconds": _stats([t["verifier_duration_seconds"] for t in trials]),
        "setup_duration_seconds": _stats([t["setup_duration_seconds"] for t in trials]),
        "tokens": {
            "trials_with_usage": token_trials,
            "input_total": sum(input_values) if input_values else None,
            "output_total": sum(output_values) if output_values else None,
            "cache_total": sum(cache_values) if cache_values else None,
            "total": sum(total_tokens_values) if total_tokens_values else None,
            "total_mean_per_trial_with_usage": round(sum(total_tokens_values) / token_trials, 2)
            if token_trials
            else None,
            "input_mean_per_trial_with_usage": round(sum(input_values) / len(input_values), 2)
            if input_values
            else None,
            "output_mean_per_trial_with_usage": round(sum(output_values) / len(output_values), 2)
            if output_values
            else None,
        },
        "cost_usd": {
            "trials_with_cost": len(costs),
            "total": round(sum(costs), 6) if costs else None,
            "mean_per_trial_with_cost": round(sum(costs) / len(costs), 6) if costs else None,
        },
        "tool_calls": {
            "trials_with_usage": tool_trials,
            "total": total_tool_calls,
            "mean_per_trial_with_usage": round(total_tool_calls / tool_trials, 2)
            if tool_trials and total_tool_calls is not None
            else None,
            "calls_per_passed_task": round(total_tool_calls / passed, 2)
            if passed and total_tool_calls is not None
            else None,
            "by_name": dict(sorted(by_name.items())),
            "failed_by_name": dict(sorted(failed_by_name.items())),
        },
        "tokens_per_passed_task": round(sum(total_tokens_values) / passed, 2)
        if passed and total_tokens_values
        else None,
        "steps": _stats([t["steps"] for t in trials]),
        "outcomes": dict(outcomes),
        "failed_trials": failed_tasks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, default=None, help="Harbor job directory")
    parser.add_argument("--job-name", default=None, help="Job under benchmark/jobs (alternative to --job-dir)")
    parser.add_argument("--output", type=Path, default=None, help="Summary JSON output path")
    parser.add_argument("--csv", type=Path, default=None, help="Per-trial CSV output path")
    parser.add_argument("--metadata", type=Path, default=None, help="Experiment metadata JSON")
    parser.add_argument("--no-csv", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.job_dir is None and args.job_name is None:
        parser.error("Provide --job-dir or --job-name")
    job_dir = args.job_dir or (common.JOBS_DIR / args.job_name)
    if not job_dir.is_absolute():
        job_dir = common.REPO_ROOT / job_dir
    if not job_dir.is_dir():
        parser.error(f"Job directory not found: {job_dir}")
    job_name = args.job_name or job_dir.name

    metadata_path = args.metadata
    if metadata_path is None:
        candidate = common.EXPERIMENTS_DIR / f"{job_name}.json"
        if candidate.is_file():
            metadata_path = candidate
    metadata = None
    if metadata_path is not None and metadata_path.is_file():
        metadata = common.load_json(metadata_path)

    trial_files = sorted(job_dir.glob("*/result.json"))
    if not trial_files:
        parser.error(f"No trial result.json files found under {job_dir}")
    trials = [collect_trial(path, job_dir) for path in trial_files]
    trials.sort(key=lambda t: (t["task_short_name"] or "", t["trial_name"] or ""))
    summary = summarize(trials)

    job_result = None
    job_result_path = job_dir / "result.json"
    if job_result_path.is_file():
        try:
            raw_job = common.load_json(job_result_path)
            job_result = {
                key: raw_job.get(key)
                for key in (
                    "id",
                    "started_at",
                    "finished_at",
                    "n_total_trials",
                    "stats",
                )
            }
        except (OSError, ValueError):
            job_result = None

    output_path = args.output or (common.RESULTS_DIR / f"{job_name}.json")
    if not output_path.is_absolute():
        output_path = common.REPO_ROOT / output_path
    csv_path = args.csv or output_path.with_suffix("").with_suffix(".trials.csv")
    if not csv_path.is_absolute():
        csv_path = common.REPO_ROOT / csv_path

    agent_cfg = None
    for trial in trials:
        if trial.get("agent_config"):
            agent_cfg = trial["agent_config"]
            break
    if agent_cfg is None and metadata:
        agent_cfg = metadata.get("agent")

    report = {
        "schema_version": 1,
        "collected_at": common.utc_now(),
        "job_name": job_name,
        "job_dir": str(job_dir),
        "job_result": job_result,
        "experiment_metadata_path": str(metadata_path) if metadata_path else None,
        "experiment_metadata": metadata,
        "agent": agent_cfg,
        "summary": summary,
        "trials": trials,
    }
    common.write_json(output_path, report)
    if not args.no_csv:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "task_short_name",
            "task_name",
            "trial_name",
            "outcome",
            "passed",
            "reward",
            "exception_type",
            "duration_seconds",
            "agent_duration_seconds",
            "verifier_duration_seconds",
            "n_input_tokens",
            "n_output_tokens",
            "n_cache_tokens",
            "total_tokens",
            "cost_usd",
            "steps",
            "tool_calls_total",
            "failed_tool_calls",
            "stop_reason",
            "agent_name",
            "agent_version",
            "response_models",
            "trial_dir",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for trial in trials:
                row = dict(trial)
                row["response_models"] = ";".join(trial.get("response_models") or [])
                writer.writerow(row)

    if not args.quiet:
        print(f"Job: {job_name} ({summary['n_trials']} trials)")
        print(
            f"Passed: {summary['n_passed']}/{summary['n_trials']} "
            f"({(summary['pass_rate'] or 0) * 100:.1f}%) | "
            f"failed={summary['n_failed']} errors={summary['n_errors']} timeouts={summary['n_timeouts']} "
            f"no_reward={summary['n_no_reward']}"
        )
        for key, label in (
            ("duration_seconds", "total"),
            ("agent_duration_seconds", "agent"),
            ("verifier_duration_seconds", "verifier"),
        ):
            stat = summary[key]
            if stat["mean"] is not None:
                print(f"{label.capitalize()} duration: mean={stat['mean']}s median={stat['median']}s")
        tokens = summary["tokens"]
        if tokens["trials_with_usage"]:
            print(
                f"Tokens: input={tokens['input_total']} output={tokens['output_total']} "
                f"cache={tokens['cache_total']} total={tokens['total']} "
                f"(trials with usage: {tokens['trials_with_usage']}/{summary['n_trials']})"
            )
        else:
            print("Tokens: unavailable in trial results")
        cost = summary["cost_usd"]
        if cost["trials_with_cost"]:
            print(f"Cost: total=${cost['total']} mean=${cost['mean_per_trial_with_cost']}")
        else:
            print("Cost: unavailable in trial results")
        tools = summary["tool_calls"]
        if tools["trials_with_usage"]:
            print(
                f"Tool calls: total={tools['total']} mean={tools['mean_per_trial_with_usage']} "
                f"(trials with usage: {tools['trials_with_usage']}/{summary['n_trials']})"
            )
            if tools["by_name"]:
                print("  by name:", ", ".join(f"{k}={v}" for k, v in tools["by_name"].items()))
        else:
            print("Tool calls: unavailable in trial results")
        print(f"Wrote: {output_path}")
        if not args.no_csv:
            print(f"Wrote: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
