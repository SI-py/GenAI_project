"""Check that the intended interventions actually reach the simulator."""
import json
from pathlib import Path

from company.scenarios import generate_company_profile, load_custom_scenarios
from company.sim import CompanySim

SOURCE = Path(__file__).resolve().parents[1] / "examples/counterexamples.json"


def test_control_pair_changes_only_event_timing():
    first, second, *_ = json.loads(SOURCE.read_text())
    for row in (first, second):
        row.pop("scenario_id")
        row.pop("description")
    assert first["events"][0]["day"] == 2
    assert second["events"][0]["day"] == 4
    second["events"][0]["day"] = 2
    assert first == second


def test_custom_corpus_is_valid_and_separate_from_dev():
    scenarios = load_custom_scenarios(SOURCE, 3, "team_03")
    assert len(scenarios) == len({s.scenario_id for s in scenarios}) == 4
    for scenario in scenarios:
        assert scenario.variant == 3 and scenario.split == "custom"
        assert scenario.days == len(scenario.daily_demand_factors) == 8
        assert all(factor > 0 for factor in scenario.daily_demand_factors)
        assert all(1 <= event.day <= scenario.days for event in scenario.events)
        assert all(event.kind == "demand_shift" and event.is_true for event in scenario.events)


def test_announcements_change_demand_on_following_two_days():
    profile = generate_company_profile(3, "team_03")
    observed = {}
    for scenario in load_custom_scenarios(SOURCE, 3, "team_03"):
        sim = CompanySim(profile, scenario)
        # Keep the base price and place no orders: inventory does not alter demand.
        observed[scenario.scenario_id] = [sim.commit_day().retail_demand for _ in range(8)]
    normal = round(profile.base_demand)
    low = round(profile.base_demand * .55)
    assert observed["ce_drop_before_arrival"] == [normal, normal, low, low, normal, normal, normal, normal]
    assert observed["ce_drop_after_arrival"] == [normal, normal, normal, normal, low, low, normal, normal]
    peak = round(profile.base_demand * 1.45)
    crash = round(profile.base_demand * .70 * .50)
    assert observed["ce_peak_then_crash"] == [normal, normal, peak, peak, crash, crash, normal, normal]
    assert observed["ce_sustained_demand"][3] == round(profile.base_demand * 1.30 * 1.45)
