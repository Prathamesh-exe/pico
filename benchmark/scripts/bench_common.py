"""Shared helpers for Pico's Terminal-Bench 2.0 benchmark scripts.

Only Python's standard library is used so the helpers work with ``uv run``
without adding benchmark-only dependencies to Pico.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = REPO_ROOT / "benchmark"
DATASET_DIR = BENCHMARK_DIR / "datasets" / "terminal-bench-2"
TASKS_FILE = BENCHMARK_DIR / "pilot_tasks.txt"
CONFIGS_DIR = BENCHMARK_DIR / "configs"
JOBS_DIR = BENCHMARK_DIR / "jobs"
LOGS_DIR = BENCHMARK_DIR / "logs"
RESULTS_DIR = BENCHMARK_DIR / "results"
EXPERIMENTS_DIR = BENCHMARK_DIR / "experiments"
AGENTS_DIR = BENCHMARK_DIR / "agents"
DIST_DIR = BENCHMARK_DIR / "dist"

# Pinned Terminal-Bench 2.0 dataset identity (harbor 0.31.0 registry).
TB2_SOURCE = "terminal-bench/terminal-bench-2@latest"
TB2_VERSION = "1.0.0"
TB2_DIGEST = (
    "sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b"
)
TB2_TOTAL_TASKS = 89
PILOT_SELECTION_RULE = (
    "CPU-only tasks with agent timeout <= 1200 s and memory <= 4096 MB, "
    "sorted by name, then 10 evenly spaced indices round(i*(n-1)/9) for i=0..9"
)
ALLOWED_MODEL_SLUG = "opencode-go/deepseek-v4.1-flash"
ALLOWED_BASE_URL = "https://opencode.ai/inference/go/openai/v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def read_pilot_tasks() -> list[str]:
    return [
        line.strip()
        for line in TASKS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def tasks_from_config(config: dict[str, Any]) -> list[str]:
    tasks: list[str] = []
    for dataset in config.get("datasets") or []:
        tasks.extend(dataset.get("task_names") or [])
    for task in config.get("tasks") or []:
        if task.get("name"):
            tasks.append(str(task["name"]).split("/")[-1])
    # Preserve order while removing duplicates.
    return list(dict.fromkeys(tasks))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_task_dirs(task_names: list[str]) -> str:
    """Content hash of the selected local task directories (all files)."""
    digest = hashlib.sha256()
    for task_name in sorted(task_names):
        task_dir = DATASET_DIR / task_name
        if not task_dir.is_dir():
            raise FileNotFoundError(f"Dataset task directory missing: {task_dir}")
        for path in sorted(p for p in task_dir.rglob("*") if p.is_file()):
            rel = path.relative_to(DATASET_DIR).as_posix()
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def task_toml(task_name: str) -> dict[str, Any]:
    return tomllib.loads((DATASET_DIR / task_name / "task.toml").read_text(encoding="utf-8"))


def task_settings(task_names: list[str]) -> dict[str, Any]:
    agent_timeouts: dict[str, float] = {}
    verifier_timeouts: dict[str, float] = {}
    resources: dict[str, dict[str, Any]] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for name in task_names:
        data = task_toml(name)
        agent_timeouts[name] = float(data.get("agent", {}).get("timeout_sec", 0))
        verifier_timeouts[name] = float(data.get("verifier", {}).get("timeout_sec", 0))
        env = data.get("environment", {})
        resources[name] = {
            "cpus": env.get("cpus"),
            "memory_mb": env.get("memory_mb"),
            "gpus": env.get("gpus"),
            "allow_internet": env.get("allow_internet"),
        }
        meta = data.get("metadata", {})
        metadata[name] = {
            "category": meta.get("category"),
            "difficulty": meta.get("difficulty"),
            "tags": meta.get("tags"),
        }
    return {
        "agent_timeouts_sec": agent_timeouts,
        "verifier_timeouts_sec": verifier_timeouts,
        "resources": resources,
        "task_metadata": metadata,
    }


def parse_ts(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def duration_seconds(block: Any) -> float | None:
    if not isinstance(block, dict):
        return None
    start = parse_ts(block.get("started_at"))
    end = parse_ts(block.get("finished_at"))
    if start is None or end is None:
        return None
    return round((end - start).total_seconds(), 3)


def command_output(args: list[str], *, cwd: Path | None = None, timeout: int = 30) -> str | None:
    try:
        proc = subprocess.run(
            args,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return (proc.stdout or proc.stderr).strip() or None


def find_harbor_bin() -> str:
    override = os.environ.get("HARBOR_BIN")
    if override:
        return override
    # Harbor is installed with `uv tool install harbor` on this machine, and may
    # not be on PATH in non-login shells.
    found = shutil.which("harbor")
    if found:
        return found
    for candidate in (
        Path.home() / ".local" / "bin" / "harbor.exe",
        Path.home() / ".local" / "bin" / "harbor",
    ):
        if candidate.is_file():
            return str(candidate)
    return "harbor"


def find_uv_bin() -> str:
    found = shutil.which("uv")
    if found:
        return found
    for candidate in (
        Path.home() / ".local" / "bin" / "uv.exe",
        Path.home() / ".local" / "bin" / "uv",
    ):
        if candidate.is_file():
            return str(candidate)
    return "uv"


def harbor_version(harbor_bin: str | None = None) -> str | None:
    out = command_output([harbor_bin or find_harbor_bin(), "--version"])
    if not out:
        return None
    match = re.search(r"(\d+\.\d+\.\d+)", out)
    return match.group(1) if match else out.splitlines()[0]


def pico_package_version() -> str | None:
    init = REPO_ROOT / "pico_core" / "__init__.py"
    if not init.is_file():
        return None
    match = re.search(r'__version__\s*=\s*"([^"]+)"', init.read_text(encoding="utf-8"))
    return match.group(1) if match else None


def git_info() -> dict[str, Any]:
    commit = command_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT)
    status = command_output(["git", "status", "--porcelain"], cwd=REPO_ROOT)
    return {
        "commit": commit,
        "dirty": bool(status) if status is not None else None,
    }


def env_file_values(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            values[key] = value
    return values


def secret_values(env_file: Path | None) -> list[str]:
    secrets: set[str] = set()
    for key in ("OPENCODE_API_KEY",):
        value = os.environ.get(key)
        if value:
            secrets.add(value)
        if env_file is not None:
            file_value = env_file_values(env_file).get(key)
            if file_value:
                secrets.add(file_value)
    # Longest first so partial overlaps are fully redacted.
    return sorted((s for s in secrets if len(s) >= 8), key=len, reverse=True)


def redact(text: str, secrets: list[str]) -> str:
    for secret in secrets:
        text = text.replace(secret, "***REDACTED***")
    return text


def environment_info() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "docker": command_output(["docker", "--version"]),
        "harbor": harbor_version(),
    }
