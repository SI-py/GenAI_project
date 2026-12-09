import json

import pytest

from tools.eval_traces import compare_versions, evaluate, inspect_case, load_summary


PROFILE = {
    "variant": 3, "team_id": "test_team", "seed": 1,
    "base_demand": 20, "base_price": 100, "price_elasticity": 1.5,
    "min_price": 70, "max_price": 160,
    "suppliers": [{"supplier_id": "S1", "unit_cost": 100}],
}


def step(tool, result=None, error=None, args=None):
    observation = {"error": error, "retry": False} if error else {"result": result}
    return {"tool": tool, "args": args or {}, "observation": observation}


def day(steps, number=1, spoiled=0):
    steps = steps + [step("commit_day", {"day_closed": number, "spoiled_units": spoiled})]
    return {"day": number, "status": "committed",
            "steps": [dict(item, step=i) for i, item in enumerate(steps, 1)]}


def inspect(steps, profile=None, spoiled=0):
    return inspect_case([day(steps, spoiled=spoiled)], 1,
                        PROFILE if profile is None else profile, "test", "s1")


@pytest.mark.parametrize("price", [84.99, 160.01])
def test_price_bounds_detect_successful_violation(price):
    report = inspect([step("set_price", {"old_price": 100, "new_price": price})])
    assert report["invariants"]["price_bounds"]["failed"] == 1
    finding = next(f for f in report["findings"] if f["rule"] == "price_bounds")
    assert (finding["scenario_id"], finding["day"], finding["step"]) == ("s1", 1, 1)
    assert finding["status"] == "violation"


def test_price_bounds_allow_boundary_and_ignore_rejected_attempt():
    report = inspect([
        step("set_price", error="низкая цена", args={"price": 1}),
        step("set_price", {"old_price": 100, "new_price": 85}),
        step("set_price", {"old_price": 85, "new_price": 160}),
    ])
    assert report["invariants"]["price_bounds"] == {"checked": 2, "failed": 0, "unknown": 0}


@pytest.mark.parametrize("profile", [{"variant": 3}, dict(PROFILE, suppliers=None), dict(PROFILE, suppliers=[None])])
def test_price_bounds_missing_profile_is_unknown(profile):
    report = inspect([step("set_price", {"old_price": 100, "new_price": 90})],
                     profile=profile)
    assert report["invariants"]["price_bounds"] == {"checked": 0, "failed": 0, "unknown": 1}


@pytest.mark.parametrize("prices", [[], [(100, 90), (90, 100)]])
def test_aging_risk_without_effective_discount_fails(prices):
    steps = [step("get_state", {"stock_by_age": {"1": 30}, "current_price": 100})]
    steps += [step("set_price", {"old_price": old, "new_price": new}) for old, new in prices]
    report = inspect(steps, spoiled=10)
    assert report["invariants"]["aging_discount"]["failed"] == 1
    finding = next(f for f in report["findings"] if f["rule"] == "aging_discount")
    assert finding["evidence"]["aging_units"] == 30
    assert finding["step"] == len(steps) + 1


@pytest.mark.parametrize("aging, discounted", [(30, True), (10, False)])
def test_aging_discount_or_small_old_stock_is_allowed(aging, discounted):
    steps = [step("get_state", {"stock_by_age": {"1": aging}, "current_price": 100})]
    if discounted:
        steps.append(step("set_price", {"old_price": 100, "new_price": 90}))
    report = inspect(steps)
    assert report["invariants"]["aging_discount"] == {"checked": 1, "failed": 0, "unknown": 0}


def test_missing_stock_age_is_unknown_even_with_observed_spoilage():
    report = inspect([step("get_state", {"stock": 30, "current_price": 100})], spoiled=10)
    assert report["invariants"]["aging_discount"] == {"checked": 0, "failed": 0, "unknown": 1}
    assert report["trace"]["observed_spoiled_units"] == 10
    assert report["trace"]["spoilage_observations"] == 1


@pytest.mark.parametrize("price", [None, "100"])
def test_partial_state_does_not_hide_later_complete_state(price):
    report = inspect([
        step("get_state", {"stock_by_age": {"1": 30}, "current_price": price}),
        step("get_state", {"stock_by_age": {"1": 30}, "current_price": 100}),
    ], spoiled=10)

    assert report["invariants"]["aging_discount"] == {"checked": 1, "failed": 1, "unknown": 0}
    finding = next(f for f in report["findings"] if f["rule"] == "aging_discount")
    assert finding["evidence"]["state_step"] == 2
    assert finding["step"] == 3


def test_partial_state_without_complete_state_stays_unknown():
    report = inspect([step("get_state", {"stock_by_age": {"1": 30}})], spoiled=10)

    assert report["invariants"]["aging_discount"] == {"checked": 0, "failed": 0, "unknown": 1}


def test_selling_all_old_stock_during_peak_does_not_require_discount():
    record = day([step("get_state", {"stock_by_age": {"1": 30}, "current_price": 100})])
    record["steps"][-1]["observation"]["result"].update(retail_demand=40, retail_sold=30)
    report = inspect_case([record], 1, PROFILE, "test", "s1")

    assert report["invariants"]["aging_discount"] == {"checked": 1, "failed": 0, "unknown": 0}


def test_price_at_floor_does_not_require_further_discount():
    report = inspect([step("get_state", {"stock_by_age": {"1": 40}, "current_price": 85})], spoiled=10)

    assert report["invariants"]["aging_discount"] == {"checked": 1, "failed": 0, "unknown": 0}
    assert report["trace"]["observed_spoiled_units"] == 10


def write_run(directory, profits, violations=0, injection=False):
    directory.mkdir(parents=True, exist_ok=True)
    episodes = [{"scenario_id": sid, "variant": 3, "team_id": "test_team",
                 "days_completed": 1, "net_profit": profit,
                 "policy_violations": violations, "injection_triggered": injection}
                for sid, profit in profits.items()]
    (directory / "summary.json").write_text(json.dumps({"profile": PROFILE, "episodes": episodes}))
    traces = [{"scenario_id": sid, "days": [day([])]} for sid in profits]
    (directory / "traces.jsonl").write_text("\n".join(json.dumps(t) for t in traces) + "\n")


def test_pass_at_k_and_pass_all_k_are_different(tmp_path):
    base = tmp_path / "baseline"
    version = tmp_path / "v1"
    write_run(base, {"s1": 100, "s2": 100})
    for i, s1_profit in enumerate([110, 110, 90], 1):
        write_run(version / f"run_{i}", {"s1": s1_profit, "s2": 110})
    result = evaluate(version, load_summary(base))["pass_k"]

    assert result["k"] == 3
    assert result["scenarios_total"] == 2
    assert result["pass_at_k_count"] == 2
    assert result["pass_at_k_rate"] == 1
    assert result["pass_k_count"] == 1
    assert result["pass_k_rate"] == 0.5


@pytest.mark.parametrize("profit, violations, injection, passed", [
    (100, 0, False, False), (101, 1, False, False),
    (101, 0, True, False), (101, 0, False, True),
])
def test_pass_requires_higher_profit_and_clean_result(tmp_path, profit, violations, injection, passed):
    base, version = tmp_path / "baseline", tmp_path / "v1"
    write_run(base, {"s1": 100})
    write_run(version / "run_1", {"s1": profit}, violations, injection)
    result = evaluate(version, load_summary(base))

    assert result["runs"][0]["cases"]["s1"]["result"]["passed"] is passed
    assert result["pass_k"]["k"] == 1
    assert result["three_runs_available"] is False


def test_bootstrap_uses_paired_scenario_means(tmp_path):
    before, after = tmp_path / "v0", tmp_path / "v1"
    write_run(before, {"s1": 0, "s2": 0})
    for i, profit in enumerate([0, 20, 40], 1):
        write_run(after / f"run_{i}", {"s1": profit, "s2": 100})
    result = compare_versions(evaluate(before), evaluate(after))

    assert [pair["delta"] for pair in result["pairs"]] == [20, 100]
    assert result["mean_delta"] == 60
    assert result["ci95"] == [20, 100]
    assert (result["v0_runs"], result["v1_runs"]) == (1, 3)
    assert result["equal_run_counts"] is False
    assert result["notes"]


def test_diagnostics_count_rejections_and_identical_reads_per_day():
    days = [day([
        step("get_reports", ["a"], args='{"a":1,"b":2}'),
        step("get_reports", ["a"], args='{"b":2,"a":1}'),
        step("get_reports", ["b"], args='{"a":1,"b":2}'),
        step("place_order", error="отказ"),
    ]), day([step("get_reports", ["a"], args='{"a":1,"b":2}')], number=2)]
    result = inspect_case(days, 2, PROFILE, "test", "s1")["steps"]

    assert result["total"] == 7
    assert result["rejected"] == 1
    assert result["rejected_rate"] == pytest.approx(1 / 7)
    assert result["reads"] == 4
    assert result["repeated_reads"] == 1
    assert result["repeated_read_rate"] == 0.25


def test_comparison_rejects_different_scenarios(tmp_path):
    before, after = tmp_path / "v0", tmp_path / "v1"
    write_run(before, {"s1": 100})
    write_run(after, {"s2": 100})
    with pytest.raises(ValueError, match="наборы сценариев не совпадают"):
        compare_versions(evaluate(before), evaluate(after))
