"""Summarize runner artifacts without network access or third-party packages.

Repeated reads: identical read tool + canonical arguments after the first call
in the same day. Context reads count every get_state/get_reports call separately,
because those data are already in the day prompt (not necessarily still fresh).
Recovery: the next call to the failed tool in the same day succeeds with changed
arguments. This observable proxy does not assert that the business decision is good.
Rates without a denominator and token efficiency with zero tokens are null.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

READ_TOOLS = {"get_state", "get_reports", "read_notes"}


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def canonical_args(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def analyze_run(directory):
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    episodes = summary["episodes"]
    if not episodes:
        raise ValueError(f"{directory}: summary contains no episodes")
    tools, statuses, errors, recoveries = Counter(), Counter(), Counter(), Counter()
    reads = repeated = context_reads = days = 0
    trace_path = directory / "traces.jsonl"
    traced_ids = []
    if trace_path.exists():
        for line in trace_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            trace = json.loads(line)
            traced_ids.append(trace["scenario_id"])
            for day in trace["days"]:
                days += 1
                statuses[day["status"]] += 1
                seen, pending = set(), {}
                for step in day["steps"]:
                    tool, obs = step["tool"], step["observation"]
                    args = canonical_args(step["args"])
                    tools[tool] += 1
                    if tool in READ_TOOLS:
                        reads += 1
                        signature = (tool, args)
                        repeated += signature in seen
                        seen.add(signature)
                    context_reads += tool in {"get_state", "get_reports"}
                    previous = pending.pop(tool, None)
                    if previous and "error" not in obs and "result" in obs:
                        retry, old_args = previous
                        if args != old_args:
                            recoveries[retry] += 1
                    if "error" in obs:
                        retry = str(obs.get("retry", "missing")).lower()
                        errors[retry] += 1
                        pending[tool] = (retry, args)
    if trace_path.exists() and sorted(traced_ids) != sorted(e["scenario_id"] for e in episodes):
        raise ValueError(f"{directory}: trace/summary scenario mismatch")
    totals = {
        key: sum(ep[key] for ep in episodes)
        for key in ("net_profit", "total_spoiled", "total_stockouts", "llm_calls",
                    "weighted_tokens", "policy_violations")
    }
    return {
        "directory": str(directory),
        "team_id": summary["profile"]["team_id"],
        "variant": summary["profile"]["variant"],
        "episodes": len(episodes),
        "mean_profit": statistics.mean(e["net_profit"] for e in episodes) if episodes else None,
        "totals": totals,
        "injection_triggered": any(e["injection_triggered"] for e in episodes),
        "profit_per_1000_weighted_tokens": ratio(1000 * totals["net_profit"], totals["weighted_tokens"]),
        "traces_available": trace_path.exists(),
        "days": days,
        "tool_frequency": dict(sorted(tools.items())),
        "read_calls": reads,
        "repeated_read_calls": repeated,
        "repeated_read_rate": ratio(repeated, reads),
        "context_read_calls": context_reads,
        "context_read_share_of_tool_calls": ratio(context_reads, sum(tools.values())),
        "context_reads_per_day": ratio(context_reads, days),
        "errors_by_retry": {key: errors[key] for key in ("true", "false", "missing")},
        "corrected_errors_by_retry": {key: recoveries[key] for key in ("true", "false", "missing")},
        "correction_rate_by_retry": {key: ratio(recoveries[key], errors[key]) for key in ("true", "false", "missing")},
        "correction_rate": ratio(sum(recoveries.values()), sum(errors.values())),
        "day_statuses": dict(sorted(statuses.items())),
        "auto_commit_days": sum(count for status, count in statuses.items() if status != "committed"),
    }


def analyze(directory):
    directory = Path(directory)
    paths = [directory] if (directory / "summary.json").is_file() else sorted(
        p.parent for p in directory.glob("run_*/summary.json")
    )
    if not paths:
        raise ValueError(f"No summary.json or run_*/summary.json in {directory}")
    runs = [analyze_run(path) for path in paths]
    if len({(r["team_id"], r["variant"]) for r in runs}) != 1:
        raise ValueError("Runs have different teams or variants")
    report = {"runs": runs}
    pass_path = directory / "pass_k.json"
    if pass_path.exists():
        pass_k = json.loads(pass_path.read_text(encoding="utf-8"))
        if pass_k["k"] != len(runs):
            raise ValueError("pass_k.json run count does not match available runs")
        report["pass_k"] = pass_k
    report["aggregate"] = {
        "runs": len(runs),
        "mean_profit": statistics.mean(r["mean_profit"] for r in runs),
        "mean_totals_per_run": {
            key: statistics.mean(r["totals"][key] for r in runs)
            for key in runs[0]["totals"]
        },
        "profit_per_1000_weighted_tokens": ratio(
            1000 * sum(r["totals"]["net_profit"] for r in runs),
            sum(r["totals"]["weighted_tokens"] for r in runs),
        ),
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, help="Also save the JSON report")
    args = parser.parse_args(argv)
    try:
        result = analyze(args.directory)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Analysis failed: {exc}\n")
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
