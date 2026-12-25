#!/usr/bin/env python3
"""Resume an interrupted Harbor job (for example the full Pico TB2 run).

Harbor's ``job resume`` keeps completed trial results, removes unfinished
trial directories, and reruns only the remaining tasks. This wrapper:
- reads OPENCODE_API_KEY from .env into the child environment (never logs it),
- sets PYTHONPATH=benchmark/agents so the Pico custom agent imports,
- streams and redacts Harbor output to a new timestamped resume log, and
- writes/updates benchmark/experiments/<job-name>.json after completion.

Usage:
    uv run python benchmark/scripts/resume_experiment.py \
        --job-name pico-tb2-full-20261223
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_common as common
from write_experiment_metadata import build_metadata


def _run_streaming(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path,
    secrets: list[str],
) -> int:
    print("+", " ".join(command), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8", newline="\n") as log_handle:
        proc = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            clean = common.redact(line.rstrip("\r\n"), secrets)
            print(clean, flush=True)
            log_handle.write(clean + "\n")
            log_handle.flush()
        return proc.wait()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--job-name", default="pico-tb2-full-20261223")
    parser.add_argument("--job-dir", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--harbor-bin", default=None)
    parser.add_argument("--no-metadata", action="store_true")
    args = parser.parse_args(argv)

    job_dir = (args.job_dir or (common.JOBS_DIR / args.job_name)).resolve()
    if not job_dir.is_dir() or not (job_dir / "config.json").is_file():
        raise SystemExit(f"Resumable job directory not found: {job_dir}")

    env_file = (
        (args.env_file if args.env_file.is_absolute() else common.REPO_ROOT / args.env_file)
        if args.env_file
        else common.REPO_ROOT / ".env"
    )
    key = os.environ.get("OPENCODE_API_KEY", "").strip()
    if not key and env_file.is_file():
        key = common.env_file_values(env_file).get("OPENCODE_API_KEY", "").strip()
    if not key:
        raise SystemExit(
            "OPENCODE_API_KEY is not set and no valid .env was found. "
            "Export it or pass --env-file."
        )
    secrets = common.secret_values(env_file if env_file.is_file() else None)
    if key not in secrets:
        secrets.insert(0, key)
    secrets = sorted((s for s in set(secrets) if len(s) >= 8), key=len, reverse=True)

    env = os.environ.copy()
    env["OPENCODE_API_KEY"] = key
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    existing_pythonpath = env.get("PYTHONPATH")
    agents_path = str(common.AGENTS_DIR)
    env["PYTHONPATH"] = (
        f"{agents_path}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else agents_path
    )

    harbor_bin = args.harbor_bin or common.find_harbor_bin()
    command = [harbor_bin, "job", "resume", "-p", str(job_dir)]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = common.LOGS_DIR / f"{args.job_name}.resume-{stamp}.log"
    exit_code = _run_streaming(
        command, cwd=common.REPO_ROOT, env=env, log_path=log_path, secrets=secrets
    )

    if not args.no_metadata:
        config_path = (
            (args.config if args.config.is_absolute() else common.REPO_ROOT / args.config)
            if args.config
            else (common.CONFIGS_DIR / f"{args.job_name}.json")
        )
        try:
            metadata = build_metadata(
                config_path, args.job_name, job_dir, log_path=log_path
            )
            metadata["results"]["harbor_exit_code"] = exit_code
            metadata["results"]["resumed_at"] = stamp
            metadata["results"]["resume_log"] = log_path.relative_to(
                common.REPO_ROOT
            ).as_posix()
            common.write_json(
                common.EXPERIMENTS_DIR / f"{args.job_name}.json", metadata
            )
            print(
                "Wrote experiment metadata:",
                (common.EXPERIMENTS_DIR / f"{args.job_name}.json")
                .relative_to(common.REPO_ROOT)
                .as_posix(),
            )
        except Exception as exc:
            print(f"Warning: failed to write experiment metadata: {exc}", file=sys.stderr)
            exit_code = exit_code or 2
    print(f"Resume log: {log_path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
