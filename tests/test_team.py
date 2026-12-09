from dataclasses import replace

import pytest

from company.agent import run_day_agent, run_episode
from company.scenarios import generate_company_profile, generate_scenarios
from company.sim import CompanySim, StockBatch
from company.tools import ToolContext, build_registry, default_order_policy
from tests.fakes import FakeLLM


@pytest.fixture
def setup_company():
    profile = generate_company_profile(3, "test_team")
    profile = replace(profile, base_demand=20, initial_stock=10)
    scenario = generate_scenarios(3, "test_team", "dev", count=1, days=4)[0]
    scenario = replace(scenario, daily_demand_factors=(1.0,) * 4, events=())
    sim = CompanySim(profile, scenario)
    ctx = ToolContext(sim=sim, trace_id="test_team", approve=default_order_policy)
    return sim, build_registry(3), ctx


def test_order_limit_includes_stock_and_in_transit(setup_company):
    sim, reg, ctx = setup_company
    sim.batches[0].qty = 30
    first = reg.call("place_order", {"supplier_id": "S2", "qty": 15}, ctx)
    assert "result" in first
    cash_before = sim.cash

    blocked = reg.call("place_order", {"supplier_id": "S3", "qty": 16}, ctx)
    assert "error" in blocked
    assert blocked["retry"] is False
    assert "прогноз запаса" in blocked["error"]
    assert sim.cash == cash_before
    assert len(sim.in_transit) == 1


def test_order_exactly_at_stock_limit_is_allowed(setup_company):
    sim, reg, ctx = setup_company
    sim.batches[0].qty = 30
    reg.call("place_order", {"supplier_id": "S2", "qty": 15}, ctx)
    result = reg.call("place_order", {"supplier_id": "S3", "qty": 15}, ctx)

    assert "result" in result
    assert sim.stock == 30
    assert sum(sh.qty for sh in sim.in_transit) == 30


def test_order_uses_stock_after_sales_before_arrival(setup_company):
    sim, reg, ctx = setup_company
    sim.batches[0].qty = 30
    result = reg.call("place_order", {"supplier_id": "S2", "qty": 30}, ctx)

    assert "result" in result
    assert sim.stock == 30
    assert sim.day == 1
    assert sim.history == []


def test_order_does_not_count_expired_stock_at_arrival(setup_company):
    sim, reg, ctx = setup_company
    sim.batches[0].qty = 100
    sim.batches[0].age_days = 1
    result = reg.call("place_order", {"supplier_id": "S2", "qty": 40}, ctx)

    assert "result" in result
    assert sim.stock_by_age() == {1: 100}


def test_arrival_is_not_sold_before_delivery(setup_company):
    sim, reg, ctx = setup_company
    sim.batches = []
    reg.call("place_order", {"supplier_id": "S2", "qty": 30}, ctx)
    result = reg.call("place_order", {"supplier_id": "S3", "qty": 11}, ctx)

    assert "прогноз запаса" in result["error"]
    assert len(sim.in_transit) == 1


def test_earlier_delivery_is_sold_before_later_arrival(setup_company):
    sim, reg, ctx = setup_company
    sim.batches = []
    reg.call("place_order", {"supplier_id": "S2", "qty": 40}, ctx)
    blocked = reg.call("place_order", {"supplier_id": "S1", "qty": 21}, ctx)
    allowed = reg.call("place_order", {"supplier_id": "S1", "qty": 20}, ctx)

    assert "прогноз запаса" in blocked["error"]
    assert "result" in allowed
    assert [sh.qty for sh in sim.in_transit] == [40, 20]


def test_later_delivery_does_not_block_nearest_order(setup_company):
    sim, reg, ctx = setup_company
    sim.batches = []
    reg.call("place_order", {"supplier_id": "S1", "qty": 40}, ctx)
    result = reg.call("place_order", {"supplier_id": "S2", "qty": 20}, ctx)

    assert "result" in result


@pytest.mark.parametrize("suppliers", [("S1", "S2"), ("S2", "S1")])
def test_overlapping_deliveries_are_blocked_in_both_order_sequences(setup_company, suppliers):
    sim, reg, ctx = setup_company
    sim.batches = []
    first = reg.call("place_order", {"supplier_id": suppliers[0], "qty": 40}, ctx)
    cash_before = sim.cash
    blocked = reg.call("place_order", {"supplier_id": suppliers[1], "qty": 40}, ctx)

    assert "result" in first
    assert "прогноз запаса" in blocked["error"]
    assert sim.cash == cash_before
    assert len(sim.in_transit) == 1
    assert sim.day == 1
    assert sim.history == []
    while not sim.finished:
        assert sim.commit_day().spoiled_units == 0
    assert sim.stock == 0


def test_unavoidable_spoilage_does_not_block_useful_fresh_order(setup_company):
    sim, reg, ctx = setup_company
    sim.batches[0].qty = 55
    result = reg.call("place_order", {"supplier_id": "S2", "qty": 20}, ctx)

    assert "result" in result
    assert sim.stock_by_age() == {0: 55}
    days = [sim.commit_day() for _ in range(4)]
    assert [day.spoiled_units for day in days] == [0, 15, 0, 0]
    assert days[2].retail_sold == 20
    assert sim.stock == 0


@pytest.mark.parametrize("price_ratio, allowed", [(0.85, True), (1.3, False)])
def test_order_limit_depends_on_current_price(setup_company, price_ratio, allowed):
    sim, reg, ctx = setup_company
    reg.call("set_price", {"price": sim.profile.base_price * price_ratio}, ctx)
    result = reg.call("place_order", {"supplier_id": "S2", "qty": 45}, ctx)

    assert ("result" in result) is allowed


def test_last_arrival_day_allows_only_one_day_demand(setup_company):
    sim, reg, ctx = setup_company
    sim.commit_day()
    blocked = reg.call("place_order", {"supplier_id": "S1", "qty": 21}, ctx)
    allowed = reg.call("place_order", {"supplier_id": "S1", "qty": 20}, ctx)

    assert "прогноз запаса" in blocked["error"]
    assert allowed["result"]["eta_day"] == 4


@pytest.mark.parametrize("supplier_id, day", [("S1", 3), ("S2", 4), ("S3", 4)])
def test_order_after_end_of_game_is_blocked(setup_company, supplier_id, day):
    sim, reg, ctx = setup_company
    while sim.day < day:
        sim.commit_day()
    cash_before = sim.cash

    result = reg.call("place_order", {"supplier_id": supplier_id, "qty": 1}, ctx)
    assert "error" in result
    assert result["retry"] is False
    assert "конца сценария" in result["error"]
    assert sim.cash == cash_before
    assert sim.in_transit == []


def test_order_arriving_on_last_day_is_allowed(setup_company):
    sim, reg, ctx = setup_company
    sim.commit_day()
    result = reg.call("place_order", {"supplier_id": "S1", "qty": 10}, ctx)

    assert result["result"]["eta_day"] == sim.scenario.days


def test_price_floor_allows_discount_but_blocks_lower_price(setup_company):
    sim, reg, ctx = setup_company
    min_price = round(0.85 * sim.suppliers["S1"].unit_cost, 2)

    allowed = reg.call("set_price", {"price": min_price}, ctx)
    assert "result" in allowed
    assert sim.current_price == min_price

    blocked = reg.call("set_price", {"price": min_price - 0.01}, ctx)
    assert "error" in blocked
    assert blocked["retry"] is False
    assert sim.current_price == min_price


def test_agent_corrects_invalid_order_arguments(setup_company):
    sim, reg, ctx = setup_company
    llm = FakeLLM([
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 0}},
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 10}},
        {"tool": "commit_day", "args": {}},
    ])
    result = run_day_agent(llm, reg, ctx, "system")

    assert result.status == "committed"
    assert result.steps[0].observation["retry"] is True
    assert result.steps[1].observation["result"]["qty"] == 10
    assert sim.day == 2
    assert len(sim.in_transit) == 1


def test_repeated_order_in_agent_loop_does_not_spend_twice(setup_company):
    sim, reg, ctx = setup_company
    cost = 30 * sim.suppliers["S1"].unit_cost
    sim.cash = cost
    llm = FakeLLM([
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 30}},
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 30}},
        {"tool": "commit_day", "args": {}},
    ])
    result = run_day_agent(llm, reg, ctx, "system")

    first = result.steps[0].observation["result"]
    repeated = result.steps[1].observation["result"]
    assert result.status == "committed"
    assert first["repeated"] is False
    assert repeated["repeated"] is True
    assert first["order_id"] == repeated["order_id"]
    assert len(sim.in_transit) == 1
    assert sim.total_spend == pytest.approx(cost)


def test_same_order_on_next_day_is_new(setup_company):
    sim, reg, ctx = setup_company
    args = {"supplier_id": "S1", "qty": 10}
    first = reg.call("place_order", args, ctx)
    sim.commit_day()
    second = reg.call("place_order", args, ctx)

    assert first["result"]["repeated"] is False
    assert second["result"]["repeated"] is False
    assert first["result"]["order_id"] != second["result"]["order_id"]
    assert len(sim.in_transit) == 2
    assert sim.total_spend == pytest.approx(20 * sim.suppliers["S1"].unit_cost)


def test_agent_reduces_order_after_stock_limit_rejection(setup_company):
    sim, reg, ctx = setup_company
    llm = FakeLLM([
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 41}},
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 40}},
        {"tool": "commit_day", "args": {}},
    ])
    result = run_day_agent(llm, reg, ctx, "system")

    assert result.status == "committed"
    assert result.steps[0].observation["retry"] is False
    assert "прогноз запаса" in result.steps[0].observation["error"]
    assert result.steps[1].observation["result"]["qty"] == 40
    assert len(sim.in_transit) == 1
    assert sim.total_spend == pytest.approx(40 * sim.suppliers["S1"].unit_cost)


def test_day_without_commit_is_closed_by_episode_runner(setup_company):
    sim, reg, ctx = setup_company
    result = run_day_agent(FakeLLM(["День закончен"]), reg, ctx, "system")
    assert result.status == "no_commit"
    assert sim.day == 1
    assert sim.history == []

    llm = FakeLLM(["День закончен"] * sim.scenario.days)
    episode = run_episode(llm, sim.profile, sim.scenario)
    assert episode.day_statuses == ["no_commit"] * sim.scenario.days
    assert episode.result.days_completed == sim.scenario.days
    assert [day.day for day in episode.result.daily] == [1, 2, 3, 4]
    assert all(day["steps"] == [] for day in episode.trace)


def test_fifo_sells_old_stock_and_spoils_its_remainder(setup_company):
    sim, _, _ = setup_company
    cost = sim.suppliers["S1"].unit_cost
    sim.batches = [
        StockBatch(qty=30, age_days=1, unit_cost=cost),
        StockBatch(qty=15, age_days=0, unit_cost=cost),
    ]
    assert sim.stock_by_age() == {1: 30, 0: 15}

    result = sim.commit_day()
    assert result.retail_sold == 20
    assert result.spoiled_units == 10
    assert result.spoilage_cost == pytest.approx(10 * sim.profile.spoilage_cost)
    assert sim.stock_by_age() == {1: 15}
