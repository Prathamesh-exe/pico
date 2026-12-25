#!/usr/bin/env python3
"""Print a compact per-trial status table for a Harbor job and point at logs.

Examples:
    uv run python benchmark/scripts/inspect_job.py --job-dir benchmark/jobs/pilot-pico-tb2-20261222
    uv run python benchmark/scripts/inspect_job.py --job-dir benchmark/jobs/pilot-pico-tb2-20261222 --failed-only
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_common as common
from collect_results import collect_trial


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, default=None)
    parser.add_argument("--job-name", default=None, help="Job under benchmark/jobs")
    parser.add_argument("--failed-only", action="store_true")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = parser.parse_args(argv)

    if args.job_dir is None and args.job_name is None:
        parser.error("Provide --job-dir or --job-name")
    job_dir = args.job_dir or (common.JOBS_DIR / args.job_name)
    if not job_dir.is_absolute():
        job_dir = common.REPO_ROOT / job_dir
    if not job_dir.is_dir():
        parser.error(f"Job directory not found: {job_dir}")

    trials = [collect_trial(path, job_dir) for path in sorted(job_dir.glob("*/result.json"))]
    trials.sort(key=lambda t: (t.get("task_short_name") or "", t.get("trial_name") or ""))
    if args.failed_only:
        trials = [t for t in trials if not t.get("passed")]

    if args.json:
        print(json.dumps(trials, indent=2, ensure_ascii=False))
        return 0

    if not trials:
        print("No matching trial results found.")
        return 0

    for trial in trials:
        trial_dir = Path(trial["trial_dir"])
        if not trial_dir.is_absolute():
            trial_dir = common.REPO_ROOT / trial_dir
        reward = "n/a" if trial.get("reward") is None else f"{trial['reward']:.2f}"
        dur = "n/a" if trial.get("duration_seconds") is None else f"{trial['duration_seconds']:.1f}s"
        print(
            f"[{trial['outcome']:8}] {trial.get('task_short_name')} "
            f"reward={reward} duration={dur} trial={trial.get('trial_name')}"
        )
        if trial.get("exception_type") or trial.get("exception_message"):
            print(f"    exception: {trial.get('exception_type')}: {trial.get('exception_message')}")
        if trial.get("stop_reason") and trial.get("stop_reason") != "complete":
            print(f"    stop_reason: {trial.get('stop_reason')}")
        print(f"    trial dir: {trial_dir}")
        print(f"    trial log: {trial_dir / 'trial.log'}")
        if trial.get("pico"):
            print(f"    pico summary: {trial_dir / 'agent' / 'pico_summary.json'}")
            print(f"    pico trace:   {trial_dir / 'agent' / 'pico_trace.jsonl'}")
        print(f"    verifier log: {trial_dir / 'verifier' / 'test-stdout.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
