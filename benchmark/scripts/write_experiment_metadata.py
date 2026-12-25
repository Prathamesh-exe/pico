#!/usr/bin/env python3
"""Write reproducible experiment metadata for one Harbor job.

Reads the Harbor job config and (when present) the job/trial results, then
records the dataset identity, task selection, timeouts, agent/model routing,
software versions, and observed model/agent versions.

Usage:
    uv run python benchmark/scripts/write_experiment_metadata.py \
        --config benchmark/configs/pilot-oracle.json \
        --job-name pilot-oracle-tb2-20261222 \
        --job-dir benchmark/jobs/pilot-oracle-tb2-20261222
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_common as common


def _safe_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(common.REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _agent_descriptor(config: dict[str, Any]) -> dict[str, Any]:
    agents = config.get("agents") or []
    if len(agents) != 1:
        raise ValueError(f"Expected exactly one agent in config, found {len(agents)}")
    agent = dict(agents[0])
    name = agent.get("name")
    import_path = agent.get("import_path")
    slug = agent.get("model_name")
    provider = None
    model_id = None
    if isinstance(slug, str) and "/" in slug:
        provider, model_id = slug.split("/", 1)
    label = name or (import_path or "custom").split(":")[0].split(".")[-1]
    if import_path and "PicoAgent" in import_path:
        label = "pico"
    model_free = label == "oracle" or name == "oracle"
    return {
        "label": label,
        "name": name,
        "import_path": import_path,
        "model_name": slug,
        "provider": provider,
        "model_id": model_id,
        "base_url": agent.get("base_url"),
        "model_api_key_name": agent.get("model_api_key_name"),
        "model_api_format": agent.get("model_api_format"),
        "kwargs": agent.get("kwargs") or {},
        "model_free": model_free,
    }


def _observed_from_trials(job_dir: Path | None) -> dict[str, Any]:
    observed: dict[str, Any] = {
        "n_trial_results": 0,
        "agent_versions": {},
        "model_info": [],
        "response_models": [],
        "model_usage_keys": [],
        "model_usage_present": 0,
        "cost_usd_present": 0,
        "token_usage_present": 0,
        "trial_agent_configs": [],
    }
    if job_dir is None or not job_dir.is_dir():
        return observed

    versions: Counter[str] = Counter()
    model_info: list[Any] = []
    response_models: set[str] = set()
    model_usage_keys: set[str] = set()
    agent_configs: list[dict[str, Any]] = []
    for trial_file in sorted(job_dir.glob("*/result.json")):
        try:
            data = common.load_json(trial_file)
        except (OSError, ValueError):
            continue
        observed["n_trial_results"] += 1
        info = data.get("agent_info") or {}
        version = info.get("version")
        if version and version != "unknown":
            versions[str(version)] += 1
        if info.get("model_info") not in (None, {}) and info.get("model_info") not in model_info:
            model_info.append(info.get("model_info"))
        result = data.get("agent_result") or {}
        if result.get("model_usage"):
            observed["model_usage_present"] += 1
            if isinstance(result.get("model_usage"), dict):
                for key in result["model_usage"]:
                    if isinstance(key, str) and key:
                        model_usage_keys.add(key)
        if result.get("cost_usd") is not None:
            observed["cost_usd_present"] += 1
        if result.get("n_input_tokens") is not None or result.get("n_output_tokens") is not None:
            observed["token_usage_present"] += 1
        metadata = result.get("metadata")
        if isinstance(metadata, dict):
            pico = metadata.get("pico")
            if isinstance(pico, dict):
                for model in pico.get("response_models") or []:
                    if isinstance(model, str) and model:
                        response_models.add(model)
                for key in ("model",):
                    if isinstance(pico.get(key), str) and pico[key]:
                        response_models.add(pico[key])
        agent_cfg = ((data.get("config") or {}).get("agent")) or {}
        safe_cfg = {
            key: agent_cfg.get(key)
            for key in (
                "name",
                "import_path",
                "model_name",
                "base_url",
                "model_api_format",
                "kwargs",
            )
        }
        if safe_cfg not in agent_configs:
            agent_configs.append(safe_cfg)

        # OpenCode writes an ATIF trajectory under the trial's agent logs.
        for trajectory_path in (
            trial_file.parent / "agent" / "trajectory.json",
            trial_file.parent / "agent" / "opencode-v2" / "trajectory.json",
        ):
            if not trajectory_path.is_file():
                continue
            try:
                trajectory = common.load_json(trajectory_path)
            except (OSError, ValueError):
                continue
            if isinstance(trajectory, dict):
                agent_block = trajectory.get("agent")
                if isinstance(agent_block, dict):
                    model_name = agent_block.get("model_name") or agent_block.get("model")
                    if isinstance(model_name, str) and model_name:
                        response_models.add(model_name)

    observed["agent_versions"] = dict(sorted(versions.items()))
    observed["model_info"] = model_info
    observed["response_models"] = sorted(response_models)
    observed["model_usage_keys"] = sorted(model_usage_keys)
    observed["trial_agent_configs"] = agent_configs
    return observed


def _job_summary(job_dir: Path | None) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "job_dir": _safe_rel(job_dir) if job_dir else None,
        "job_result_json": None,
        "n_trials": 0,
        "n_passed": 0,
        "n_failed": 0,
        "n_errored": 0,
        "n_timeout": 0,
        "finished_at": None,
    }
    if job_dir is None or not job_dir.is_dir():
        return summary
    job_result = job_dir / "result.json"
    if job_result.is_file():
        summary["job_result_json"] = _safe_rel(job_result)
        try:
            job = common.load_json(job_result)
            summary["finished_at"] = job.get("finished_at")
            summary["job_started_at"] = job.get("started_at")
        except (OSError, ValueError):
            pass
    for trial_file in sorted(job_dir.glob("*/result.json")):
        try:
            trial = common.load_json(trial_file)
        except (OSError, ValueError):
            continue
        summary["n_trials"] += 1
        exc = trial.get("exception_info")
        rewards = (trial.get("verifier_result") or {}).get("rewards") or {}
        reward = rewards.get("reward") if isinstance(rewards, dict) else None
        if exc:
            exc_type = str((exc or {}).get("exception_type") or "")
            if "timeout" in exc_type.lower():
                summary["n_timeout"] += 1
            else:
                summary["n_errored"] += 1
        elif isinstance(reward, (int, float)) and reward >= 1.0:
            summary["n_passed"] += 1
        else:
            summary["n_failed"] += 1
    return summary


def build_metadata(
    config_path: Path,
    job_name: str,
    job_dir: Path | None,
    *,
    log_path: Path | None = None,
) -> dict[str, Any]:
    config = common.load_json(config_path)
    task_names = common.tasks_from_config(config)
    if not task_names:
        raise ValueError(f"No tasks selected in config {config_path}")
    for name in task_names:
        if not (common.DATASET_DIR / name).is_dir():
            raise FileNotFoundError(f"Task not found in local dataset: {name}")

    agent = _agent_descriptor(config)
    if agent["model_name"] not in (None, common.ALLOWED_MODEL_SLUG):
        raise ValueError(
            f"Only {common.ALLOWED_MODEL_SLUG} is permitted, got {agent['model_name']!r}"
        )
    if agent["base_url"] not in (None, common.ALLOWED_BASE_URL):
        raise ValueError(
            f"Unexpected base URL {agent['base_url']!r}; expected {common.ALLOWED_BASE_URL}"
        )

    task_dirs = sorted(p.name for p in common.DATASET_DIR.iterdir() if p.is_dir())
    wheel: dict[str, Any] | None = None
    if agent["label"] == "pico":
        wheels = sorted(common.DIST_DIR.glob("pico_agent-*.whl"))
        if wheels:
            wheel_path = wheels[-1]
            wheel = {
                "path": _safe_rel(wheel_path),
                "filename": wheel_path.name,
                "sha256": common.sha256_file(wheel_path),
            }

    observed = _observed_from_trials(job_dir)
    agent_versions = sorted(observed["agent_versions"])

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": job_name,
        "created_at": common.utc_now(),
        "agent": {
            **agent,
            "observed_version": agent_versions[0] if len(agent_versions) == 1 else agent_versions or None,
        },
        "dataset": {
            "source": common.TB2_SOURCE,
            "version": common.TB2_VERSION,
            "digest": common.TB2_DIGEST,
            "local_path": _safe_rel(common.DATASET_DIR),
            "total_tasks": len(task_dirs),
            "selected_tasks": task_names,
            "n_selected_tasks": len(task_names),
            "selection_file": _safe_rel(common.TASKS_FILE),
            "selection_file_sha256": common.sha256_text(
                "\n".join(task_names) + "\n"
            ),
            "selection_rule": common.PILOT_SELECTION_RULE,
            "selected_task_content_sha256": common.hash_task_dirs(task_names),
        },
        "settings": {
            "n_samples": int(config.get("n_samples", 1)),
            "n_concurrent_trials": config.get("n_concurrent_trials"),
            "timeout_multiplier": float(config.get("timeout_multiplier", 1.0)),
            "agent_timeout_multiplier": config.get("agent_timeout_multiplier"),
            "verifier_timeout_multiplier": config.get("verifier_timeout_multiplier"),
            "agent_setup_timeout_multiplier": config.get("agent_setup_timeout_multiplier"),
            "environment_build_timeout_multiplier": config.get(
                "environment_build_timeout_multiplier"
            ),
            "environment": config.get("environment") or {"type": "docker", "delete": True},
            "attempts_per_task": int(config.get("n_samples", 1)),
            **common.task_settings(task_names),
        },
        "config": {
            "path": _safe_rel(config_path),
            "content": config,
        },
        "runtime": {
            "environment": common.environment_info(),
            "repo": {
                **common.git_info(),
                "pico_package_version": common.pico_package_version(),
            },
            "pico_wheel": wheel,
        },
        "model_verification": {
            "allowed_model_slug": common.ALLOWED_MODEL_SLUG,
            "allowed_base_url": common.ALLOWED_BASE_URL,
            "observed_agent_versions": agent_versions,
            "observed_model_info": observed["model_info"],
            "observed_response_models": observed["response_models"],
            "observed_model_usage_keys": observed["model_usage_keys"],
            "observed_trial_agent_configs": observed["trial_agent_configs"],
            "trials_with_token_usage": observed["token_usage_present"],
            "trials_with_cost_usage": observed["cost_usd_present"],
            "trials_with_model_usage": observed["model_usage_present"],
        },
        "results": {
            **_job_summary(job_dir),
            "log": _safe_rel(log_path) if log_path else None,
        },
    }
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--job-dir", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=common.EXPERIMENTS_DIR)
    parser.add_argument("--stdout", action="store_true", help="Print the metadata JSON")
    args = parser.parse_args(argv)

    metadata = build_metadata(
        args.config,
        args.job_name,
        args.job_dir,
        log_path=args.log,
    )
    output = args.output_dir / f"{args.job_name}.json"
    common.write_json(output, metadata)
    print(f"Wrote experiment metadata: {_safe_rel(output)}")
    if args.stdout:
        print(json.dumps(metadata, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
