#!/usr/bin/env python3
"""Build Pico (when needed), run a Harbor experiment, and record metadata.

Examples:
    uv run python benchmark/scripts/run_experiment.py \
        --config benchmark/configs/pilot-oracle.json --job-name pilot-oracle-tb2-20261222

    uv run python benchmark/scripts/run_experiment.py \
        --config benchmark/configs/pilot-opencode.json --job-name pilot-opencode-tb2-20261222

    uv run python benchmark/scripts/run_experiment.py \
        --config benchmark/configs/pilot-pico.json --job-name pilot-pico-tb2-20261222
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_common as common
from write_experiment_metadata import build_metadata

PICO_WHEEL_GLOB = "pico_agent-*.whl"


def _is_pico_config(config: dict[str, Any]) -> bool:
    for agent in config.get("agents") or []:
        import_path = str(agent.get("import_path") or "")
        if "PicoAgent" in import_path or "pico_agent" in import_path:
            return True
    return False


def _resolve_from_repo(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (common.REPO_ROOT / path)


def _run_streaming(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_path: Path | None,
    secrets: list[str],
    echo: bool = True,
) -> int:
    if echo:
        print("+", " ".join(command), flush=True)
    log_handle = None
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_handle = log_path.open("w", encoding="utf-8", newline="\n")
    try:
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
            if echo:
                print(clean, flush=True)
            if log_handle is not None:
                log_handle.write(clean + "\n")
                log_handle.flush()
        return proc.wait()
    finally:
        if log_handle is not None:
            log_handle.close()


def build_pico_wheel(*, echo: bool = True) -> Path:
    uv_bin = common.find_uv_bin()
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    common.DIST_DIR.mkdir(parents=True, exist_ok=True)
    command = [uv_bin, "build", "--wheel", "-o", str(common.DIST_DIR)]
    output_lines: list[str] = []
    if echo:
        print("+", " ".join(command), flush=True)
    proc = subprocess.run(
        command,
        cwd=str(common.REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    output_lines.extend((proc.stdout or "").splitlines())
    output_lines.extend((proc.stderr or "").splitlines())
    if echo:
        for line in output_lines[-8:]:
            print(line)
    if proc.returncode != 0:
        raise RuntimeError("uv build --wheel failed:\n" + "\n".join(output_lines[-30:]))
    wheels = sorted(common.DIST_DIR.glob(PICO_WHEEL_GLOB), key=lambda p: p.stat().st_mtime)
    if not wheels:
        raise RuntimeError(f"No wheel produced in {common.DIST_DIR}")
    return wheels[-1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="Harbor JobConfig JSON file")
    parser.add_argument("--job-name", default=None, help="Defaults to <config job_name>-<UTC timestamp>")
    parser.add_argument("--jobs-dir", default=None, help="Defaults to config jobs_dir (benchmark/jobs)")
    parser.add_argument("--concurrency", "-n", type=int, default=None, help="Overrides n_concurrent_trials")
    parser.add_argument("--env-file", type=Path, default=None, help="Defaults to repo .env when present")
    parser.add_argument("--no-env-file", action="store_true", help="Do not pass --env-file to Harbor")
    parser.add_argument("--skip-build", action="store_true", help="Reuse the existing Pico wheel")
    parser.add_argument("--dry-run", action="store_true", help="Pass --dry-run to Harbor; no container runs")
    parser.add_argument("--harbor-bin", default=None)
    parser.add_argument("--no-metadata", action="store_true")
    args = parser.parse_args(argv)

    config_path = _resolve_from_repo(args.config).resolve()
    config = common.load_json(config_path)
    if not config:
        raise SystemExit(f"Config is empty: {config_path}")
    is_pico = _is_pico_config(config)
    agents = config.get("agents") or []
    model_free = len(agents) == 1 and (agents[0].get("name") == "oracle")
    if not model_free:
        for agent in agents:
            if agent.get("model_name") != common.ALLOWED_MODEL_SLUG:
                raise SystemExit(
                    f"Refusing to run model {agent.get('model_name')!r}; only "
                    f"{common.ALLOWED_MODEL_SLUG} is allowed."
                )

    job_name = args.job_name
    if not job_name:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        base = str(config.get("job_name") or "job")
        job_name = f"{base}-{stamp}"

    jobs_dir = _resolve_from_repo(args.jobs_dir or config.get("jobs_dir") or "benchmark/jobs").resolve()
    job_dir = jobs_dir / job_name
    if job_dir.exists() and not args.dry_run:
        raise SystemExit(
            f"Job directory already exists: {job_dir}\n"
            "Choose a new --job-name to preserve previous experiments."
        )

    env_file: Path | None = None
    if not args.no_env_file:
        candidate = _resolve_from_repo(args.env_file) if args.env_file else common.REPO_ROOT / ".env"
        if candidate.is_file():
            env_file = candidate.resolve()
        elif args.env_file:
            raise SystemExit(f"Env file not found: {candidate}")
    if not model_free and env_file is None and not os.environ.get("OPENCODE_API_KEY"):
        raise SystemExit(
            "OPENCODE_API_KEY is not set and no .env file was found. "
            "Create .env (gitignored) or pass --env-file, or export OPENCODE_API_KEY."
        )

    secrets = common.secret_values(env_file)

    if is_pico and not args.skip_build:
        wheel = build_pico_wheel()
        print(f"Built Pico wheel: {wheel} ({common.sha256_file(wheel)[:12]}...)", flush=True)

    harbor_bin = args.harbor_bin or common.find_harbor_bin()
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    existing_pythonpath = env.get("PYTHONPATH")
    agents_path = str(common.AGENTS_DIR)
    env["PYTHONPATH"] = f"{agents_path}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else agents_path

    command = [
        harbor_bin,
        "run",
        "-c",
        str(config_path),
        "--job-name",
        job_name,
        "-o",
        str(jobs_dir),
        "-y",
    ]
    concurrency = args.concurrency if args.concurrency is not None else config.get("n_concurrent_trials")
    if concurrency:
        command.extend(["-n", str(int(concurrency))])
    if env_file is not None:
        command.extend(["--env-file", str(env_file)])
    if args.dry_run:
        command.append("--dry-run")

    log_path = common.LOGS_DIR / f"{job_name}.log"
    if args.dry_run:
        print("Dry run only; no experiment metadata will be written.")
        return _run_streaming(
            command, cwd=common.REPO_ROOT, env=env, log_path=None, secrets=secrets
        )

    exit_code = _run_streaming(
        command, cwd=common.REPO_ROOT, env=env, log_path=log_path, secrets=secrets
    )
    if not args.no_metadata:
        try:
            metadata = build_metadata(
                config_path,
                job_name,
                job_dir if job_dir.is_dir() else None,
                log_path=log_path,
            )
            metadata["results"]["harbor_exit_code"] = exit_code
            if concurrency is not None:
                metadata["settings"]["n_concurrent_trials"] = int(concurrency)
                metadata["settings"]["n_concurrent_trials_cli_override"] = True
            out_path = common.EXPERIMENTS_DIR / f"{job_name}.json"
            common.write_json(out_path, metadata)
            print(f"Wrote experiment metadata: {out_path.relative_to(common.REPO_ROOT).as_posix()}")
        except Exception as exc:  # metadata failure must not hide the benchmark exit code
            print(f"Warning: failed to write experiment metadata: {exc}", file=sys.stderr)
            exit_code = exit_code or 2
    if job_dir.is_dir():
        print(f"Job directory: {job_dir}")
        print(f"Job log: {log_path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
