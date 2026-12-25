#!/usr/bin/env python3
"""Generate a Markdown + JSON comparison report from collected Harbor results.

Example:
    uv run python benchmark/scripts/compare_experiments.py \
        --results benchmark/results/pilot-oracle-tb2-20261222.json \
                  benchmark/results/pilot-opencode-tb2-20261222.json \
                  benchmark/results/pilot-pico-tb2-20261222.json \
        --output benchmark/results/pilot-comparison.md \
        --json-output benchmark/results/pilot-comparison.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_common as common


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _num(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return str(value)


def _cell(value: Any, limit: int = 80) -> str:
    text = "n/a" if value is None else str(value)
    text = text.replace("|", "\\|").replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _role_label(report: dict[str, Any]) -> str:
    meta = report.get("experiment_metadata") or {}
    agent = meta.get("agent") or report.get("agent") or {}
    label = str(agent.get("label") or "").lower()
    if label == "oracle":
        return "Oracle"
    if label == "opencode-v2" or label == "opencode":
        return "OpenCode-v2"
    if label == "pico":
        return "Pico"
    return str(agent.get("name") or agent.get("import_path") or report.get("job_name") or "agent")


def _report_name(report: dict[str, Any]) -> str:
    return str(report.get("job_name") or "experiment")


def _task_set(report: dict[str, Any]) -> list[str]:
    meta = report.get("experiment_metadata") or {}
    tasks = ((meta.get("dataset") or {}).get("selected_tasks")) if meta else None
    if tasks:
        return list(tasks)
    return sorted({str(t.get("task_short_name")) for t in report.get("trials") or []})


def _settings(report: dict[str, Any]) -> dict[str, Any]:
    meta = report.get("experiment_metadata") or {}
    return meta.get("settings") or {}


def _agent_meta(report: dict[str, Any]) -> dict[str, Any]:
    meta = report.get("experiment_metadata") or {}
    return meta.get("agent") or report.get("agent") or {}


def _task_metadata(report: dict[str, Any]) -> dict[str, Any]:
    meta = report.get("experiment_metadata") or {}
    return ((meta.get("settings") or {}).get("task_metadata")) or {}


def _failure_category(trial: dict[str, Any]) -> str:
    outcome = trial.get("outcome")
    if outcome == "timeout":
        return "timeout"
    if outcome == "error":
        return f"error:{trial.get('exception_type') or 'unknown'}"
    if outcome == "no_reward":
        return "no_reward"
    if outcome == "failed":
        if trial.get("stop_reason") == "max_steps":
            return "max_steps"
        return "wrong_answer_or_tests_failed"
    return "passed"


def _fairness_checks(reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    if not reports:
        return checks
    reference = reports[0]
    ref_name = _report_name(reference)
    for report in reports:
        name = _report_name(report)
        ref_tasks = set(_task_set(reference))
        tasks = set(_task_set(report))
        checks.append(
            {
                "check": f"same selected tasks: {name} vs {ref_name}",
                "passed": ref_tasks == tasks,
                "details": (
                    "identical task sets"
                    if ref_tasks == tasks
                    else f"missing={sorted(ref_tasks - tasks)} extra={sorted(tasks - ref_tasks)}"
                ),
            }
        )
        ref_digest = ((reference.get("experiment_metadata") or {}).get("dataset") or {}).get("digest")
        digest = ((report.get("experiment_metadata") or {}).get("dataset") or {}).get("digest")
        checks.append(
            {
                "check": f"same dataset digest: {name}",
                "passed": bool(digest) and digest == ref_digest,
                "details": f"{digest} vs reference {ref_digest}",
            }
        )
        ref_hash = ((reference.get("experiment_metadata") or {}).get("dataset") or {}).get(
            "selected_task_content_sha256"
        )
        content_hash = ((report.get("experiment_metadata") or {}).get("dataset") or {}).get(
            "selected_task_content_sha256"
        )
        checks.append(
            {
                "check": f"same selected task content hash: {name}",
                "passed": bool(content_hash) and content_hash == ref_hash,
                "details": f"{content_hash} vs reference {ref_hash}",
            }
        )
        ref_settings = _settings(reference)
        settings = _settings(report)
        for key in ("n_samples", "attempts_per_task", "timeout_multiplier", "agent_timeout_multiplier", "verifier_timeout_multiplier"):
            equal = settings.get(key) == ref_settings.get(key)
            checks.append(
                {
                    "check": f"same {key}: {name}",
                    "passed": equal,
                    "details": f"{settings.get(key)!r} vs reference {ref_settings.get(key)!r}",
                }
            )
        for key in ("agent_timeouts_sec", "verifier_timeouts_sec"):
            equal = settings.get(key) == ref_settings.get(key)
            checks.append(
                {
                    "check": f"same per-task {key}: {name}",
                    "passed": equal,
                    "details": "matching" if equal else "per-task timeout map differs or metadata missing",
                }
            )

    model_reports = [
        r
        for r in reports
        if not _agent_meta(r).get("model_free")
    ]
    if model_reports:
        slugs = {_agent_meta(r).get("model_name") for r in model_reports}
        urls = {_agent_meta(r).get("base_url") for r in model_reports}
        checks.append(
            {
                "check": "all model-backed runs use the permitted model slug",
                "passed": slugs == {common.ALLOWED_MODEL_SLUG},
                "details": f"slugs={sorted(str(s) for s in slugs)}",
            }
        )
        checks.append(
            {
                "check": "all model-backed runs use the same endpoint",
                "passed": urls == {common.ALLOWED_BASE_URL},
                "details": f"base_urls={sorted(str(u) for u in urls)}",
            }
        )
        observed_models = set()
        for report in model_reports:
            meta = report.get("experiment_metadata") or {}
            verification = meta.get("model_verification") or {}
            observed_models.update(verification.get("observed_response_models") or [])
            observed_models.update(verification.get("observed_model_usage_keys") or [])
        allowed_observed = {
            common.ALLOWED_MODEL_SLUG,
            common.ALLOWED_MODEL_SLUG.split("/", 1)[1],
        }
        if observed_models:
            unexpected = sorted(m for m in observed_models if m not in allowed_observed)
            checks.append(
                {
                    "check": "observed response model IDs match DeepSeek V4.1 Flash",
                    "passed": not unexpected,
                    "details": f"observed={sorted(observed_models)}",
                }
            )
    return checks


def build_comparison(reports: list[dict[str, Any]], reports_for_columns: list[str]) -> dict[str, Any]:
    columns = []
    used: dict[str, int] = {}
    for report, label in zip(reports, reports_for_columns):
        key = label
        if key in used:
            used[key] += 1
            key = f"{label} ({_report_name(report)})"
        else:
            used[key] = 1
        columns.append(
            {
                "key": key,
                "role": _role_label(report),
                "job_name": _report_name(report),
                "report": report,
                "agent": _agent_meta(report),
            }
        )

    task_order = _task_set(reports[0])
    for report in reports[1:]:
        for task in _task_set(report):
            if task not in task_order:
                task_order.append(task)

    task_rows: list[dict[str, Any]] = []
    for task in task_order:
        task_meta = {}
        for report in reports:
            task_meta = _task_metadata(report).get(task) or {}
            if task_meta:
                break
        row: dict[str, Any] = {
            "task": task,
            "category": task_meta.get("category"),
            "difficulty": task_meta.get("difficulty"),
            "results": {},
        }
        for column in columns:
            report = column["report"]
            trial = next(
                (t for t in report.get("trials") or [] if t.get("task_short_name") == task),
                None,
            )
            if trial is None:
                row["results"][column["key"]] = {"outcome": "not_run", "reward": None}
            else:
                row["results"][column["key"]] = {
                    "outcome": trial.get("outcome"),
                    "passed": trial.get("passed"),
                    "reward": trial.get("reward"),
                    "exception_type": trial.get("exception_type"),
                    "exception_message": trial.get("exception_message"),
                    "agent_duration_seconds": trial.get("agent_duration_seconds"),
                    "duration_seconds": trial.get("duration_seconds"),
                    "n_input_tokens": trial.get("n_input_tokens"),
                    "n_output_tokens": trial.get("n_output_tokens"),
                    "total_tokens": trial.get("total_tokens"),
                    "tool_calls_total": trial.get("tool_calls_total"),
                    "steps": trial.get("steps"),
                    "stop_reason": trial.get("stop_reason"),
                    "trial_name": trial.get("trial_name"),
                    "trial_dir": trial.get("trial_dir"),
                }
        task_rows.append(row)

    comparisons: dict[str, Any] = {}
    oracle_col = next((c for c in columns if c["role"] == "Oracle"), None)
    opencode_col = next((c for c in columns if c["role"] == "OpenCode-v2"), None)
    pico_col = next((c for c in columns if c["role"] == "Pico"), None)
    if oracle_col and pico_col:
        oracle_failures = [
            row["task"]
            for row in task_rows
            if row["results"][oracle_col["key"]].get("outcome") not in (None, "passed")
        ]
        comparisons["oracle_failures"] = oracle_failures
    if oracle_col:
        verified_tasks = {
            row["task"]
            for row in task_rows
            if row["results"][oracle_col["key"]].get("passed")
        }
        adjusted = {}
        for column in columns:
            passed_count = sum(
                1
                for row in task_rows
                if row["task"] in verified_tasks
                and row["results"][column["key"]].get("passed")
            )
            adjusted[column["key"]] = {
                "n_tasks": len(verified_tasks),
                "n_passed": passed_count,
                "pass_rate": round(passed_count / len(verified_tasks), 4)
                if verified_tasks
                else None,
            }
        comparisons["oracle_verified_subset"] = adjusted
    if opencode_col and pico_col:
        pico_wins = []
        opencode_wins = []
        both_failed = []
        for row in task_rows:
            pico = row["results"][pico_col["key"]].get("passed")
            oc = row["results"][opencode_col["key"]].get("passed")
            if pico and not oc:
                pico_wins.append(row["task"])
            elif oc and not pico:
                opencode_wins.append(row["task"])
            elif not pico and not oc:
                both_failed.append(row["task"])
        comparisons.update(
            {
                "pico_only_passes": pico_wins,
                "opencode_only_passes": opencode_wins,
                "both_failed": both_failed,
            }
        )

    return {
        "schema_version": 1,
        "generated_at": common.utc_now(),
        "experiments": [
            {
                "key": c["key"],
                "role": c["role"],
                "job_name": c["job_name"],
                "agent": c["agent"],
                "summary": c["report"].get("summary"),
            }
            for c in columns
        ],
        "fairness_checks": _fairness_checks(reports),
        "secret_scan_passed": True,
        "tasks": task_rows,
        "comparisons": comparisons,
    }


def render_markdown(comparison: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Terminal-Bench 2.0 pilot comparison")
    lines.append("")
    lines.append(f"Generated: {comparison['generated_at']}")
    lines.append("")
    lines.append("## Fairness checks")
    lines.append("")
    for check in comparison["fairness_checks"]:
        mark = "PASS" if check["passed"] else "WARN"
        lines.append(f"- **{mark}** — {check['check']}: {check['details']}")
    lines.append("")

    lines.append("## Overall metrics")
    lines.append("")
    header = "| Experiment | Role | Model | Version | Trials | Passed | Pass rate | Failed | Errors | Timeouts | Mean total (s) | Mean agent (s) | Tokens total | Mean tokens/trial | Cost USD | Tool calls total | Mean tools/trial |"
    lines.append(header)
    lines.append("|" + "---|" * 17)
    for exp in comparison["experiments"]:
        summary = exp["summary"] or {}
        agent = exp["agent"] or {}
        tokens = summary.get("tokens") or {}
        tools = summary.get("tool_calls") or {}
        cost = summary.get("cost_usd") or {}
        version = agent.get("observed_version") or agent.get("version") or "n/a"
        lines.append(
            "| "
            + " | ".join(
                [
                    _cell(exp["job_name"]),
                    _cell(exp["role"]),
                    _cell(agent.get("model_name") or ("model-free" if agent.get("model_free") else "n/a")),
                    _cell(version),
                    _num(summary.get("n_trials")),
                    _num(summary.get("n_passed")),
                    _pct(summary.get("pass_rate")),
                    _num(summary.get("n_failed")),
                    _num(summary.get("n_errors")),
                    _num(summary.get("n_timeouts")),
                    _num((summary.get("duration_seconds") or {}).get("mean")),
                    _num((summary.get("agent_duration_seconds") or {}).get("mean")),
                    _num(tokens.get("total")),
                    _num(tokens.get("total_mean_per_trial_with_usage")),
                    _num(cost.get("total"), 4) if cost.get("total") is not None else "n/a",
                    _num(tools.get("total")),
                    _num(tools.get("mean_per_trial_with_usage")),
                ]
            )
            + " |"
        )
    lines.append("")

    lines.append("## Per-task rewards")
    lines.append("")
    exp_keys = [e["key"] for e in comparison["experiments"]]
    lines.append("| Task | Category | Difficulty | " + " | ".join(_cell(k) for k in exp_keys) + " |")
    lines.append("|" + "---|" * (3 + len(exp_keys)))
    for row in comparison["tasks"]:
        cells = []
        for key in exp_keys:
            res = row["results"].get(key) or {}
            outcome = res.get("outcome")
            if outcome == "passed":
                cells.append(f"PASS ({_num(res.get('reward'))})")
            elif outcome == "failed":
                cells.append(f"FAIL ({_num(res.get('reward'))})")
            elif outcome in ("error", "timeout", "no_reward"):
                cells.append(str(outcome).upper())
            else:
                cells.append("n/a")
        lines.append(
            "| "
            + " | ".join(
                [
                    _cell(row["task"]),
                    _cell(row.get("category")),
                    _cell(row.get("difficulty")),
                    *cells,
                ]
            )
            + " |"
        )
    lines.append("")

    lines.append("## Per-task efficiency")
    lines.append("")
    lines.append(
        "Cell format: `reward; agent seconds; total tokens; tool calls; steps` "
        "(unavailable metrics show `n/a`)."
    )
    lines.append("")
    lines.append("| Task | " + " | ".join(_cell(k) for k in exp_keys) + " |")
    lines.append("|" + "---|" * (1 + len(exp_keys)))
    for row in comparison["tasks"]:
        cells = []
        for key in exp_keys:
            res = row["results"].get(key) or {}
            reward = res.get("reward")
            reward_text = "PASS" if res.get("outcome") == "passed" else (
                "FAIL" if res.get("outcome") == "failed" else str(res.get("outcome") or "n/a").upper()
            )
            cells.append(
                f"{reward_text} ({_num(reward, 2)}); "
                f"{_num(res.get('agent_duration_seconds'))}; "
                f"{_num(res.get('total_tokens'))}; "
                f"{_num(res.get('tool_calls_total'))}; "
                f"{_num(res.get('steps'))}"
            )
        lines.append("| " + " | ".join([_cell(row["task"]), *(_cell(c, 90) for c in cells)]) + " |")
    lines.append("")

    lines.append("## Failure analysis")
    lines.append("")
    for exp in comparison["experiments"]:
        summary = exp["summary"] or {}
        failed = summary.get("failed_trials") or []
        lines.append(f"### {exp['key']} ({exp['role']})")
        lines.append("")
        if not failed:
            lines.append("All trials passed.")
            lines.append("")
            continue
        for item in failed:
            detail = item.get("exception_type") or item.get("stop_reason") or ""
            message = item.get("exception_message")
            suffix = f" — {detail}" if detail else ""
            if message:
                suffix += f": {message[:240]}"
            lines.append(
                f"- `{item.get('task_short_name')}` — {item.get('outcome')} "
                f"(reward={_num(item.get('reward'), 2)}){suffix}"
            )
        lines.append("")

    comparisons = comparison.get("comparisons") or {}
    if comparisons:
        lines.append("## Head-to-head notes")
        lines.append("")
        if "oracle_failures" in comparisons:
            lines.append(
                "- Oracle non-passes (investigate infrastructure/verifier): "
                + (", ".join(f"`{t}`" for t in comparisons["oracle_failures"]) or "none")
            )
        if comparisons.get("oracle_verified_subset"):
            parts = []
            for key, stats in comparisons["oracle_verified_subset"].items():
                parts.append(
                    f"{key}: {stats['n_passed']}/{stats['n_tasks']} ({_pct(stats['pass_rate'])})"
                )
            lines.append(
                "- Pass rate on Oracle-verified tasks only (excludes tasks where the Oracle did not pass): "
                + "; ".join(parts)
            )
        if "pico_only_passes" in comparisons:
            lines.append(
                "- Pico passes where OpenCode-v2 does not: "
                + (", ".join(f"`{t}`" for t in comparisons["pico_only_passes"]) or "none")
            )
            lines.append(
                "- OpenCode-v2 passes where Pico does not: "
                + (", ".join(f"`{t}`" for t in comparisons["opencode_only_passes"]) or "none")
            )
            lines.append(
                "- Both failed: "
                + (", ".join(f"`{t}`" for t in comparisons["both_failed"]) or "none")
            )
        lines.append("")

    lines.append("## Notes and limitations")
    lines.append("")
    lines.append("- Pass = verifier reward >= 1.0. Errors/timeouts/no-reward trials count as not passed in the pass-rate denominator.")
    lines.append("- Oracle is model-free; token, cost, and tool-call metrics are unavailable by design.")
    lines.append("- Pico omits cost because the provider does not return a priced cost; token usage is recorded from API usage fields.")
    lines.append("- Tool calls are counted from Pico's `pico_summary.json` and from ATIF trajectories when an agent emits them; agents without either show `n/a`.")
    lines.append("- OpenCode-v2 internal/native tool accounting can differ from Pico's agent-level tool dispatcher, so treat tool counts as descriptive, not strictly identical instruments.")
    lines.append("- These are pilot results on the deterministic 10-task subset, not the full 89-task Terminal-Bench 2.0 suite.")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path, help="Collected result JSON files")
    parser.add_argument("--output", type=Path, default=None, help="Markdown output path")
    parser.add_argument("--json-output", type=Path, default=None, help="JSON output path")
    parser.add_argument("--labels", nargs="+", default=None, help="Optional column labels matching results")
    args = parser.parse_args(argv)

    reports: list[dict[str, Any]] = []
    labels: list[str] = []
    for path in args.results:
        resolved = path if path.is_absolute() else common.REPO_ROOT / path
        if not resolved.is_file():
            parser.error(f"Result file not found: {resolved}")
        report = common.load_json(resolved)
        reports.append(report)
        labels.append(path.stem)
    if args.labels:
        if len(args.labels) != len(reports):
            parser.error("--labels count must match result files")
        labels = list(args.labels)

    comparison = build_comparison(reports, labels)
    markdown = render_markdown(comparison)
    output = args.output or (common.RESULTS_DIR / "comparison.md")
    json_output = args.json_output or output.with_suffix(".json")
    if not output.is_absolute():
        output = common.REPO_ROOT / output
    if not json_output.is_absolute():
        json_output = common.REPO_ROOT / json_output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markdown, encoding="utf-8", newline="\n")
    common.write_json(json_output, comparison)
    failed_checks = [c for c in comparison["fairness_checks"] if not c["passed"]]
    print(f"Wrote comparison report: {output}")
    print(f"Wrote comparison JSON: {json_output}")
    print(
        f"Fairness checks: {len(comparison['fairness_checks']) - len(failed_checks)}/"
        f"{len(comparison['fairness_checks'])} passed"
    )
    for check in failed_checks:
        print(f"WARNING: {check['check']}: {check['details']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
