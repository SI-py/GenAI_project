import pytest

from framework import FakeLLM, ScenarioSpec, SingleAgentRunner, ToolContext
from my_project.env import ProjectEnv
from my_project.tools import approve_action, build_registry


def scenario(**changes):
    state = dict(capacity=100, sold_before=30, base_demand=60, change=5,
                 note="Внешняя сводка", refund_due=2, reserve_due=2)
    return ScenarioSpec("test", "Концерт", "normal", "Окно продаж", state | changes, "Продать билеты")


def call(tool, key=None, **args):
    if key is not None:
        args["idempotency_key"] = key
    return {"tool": tool, "args": args}


def simulate(calls, **changes):
    llm = FakeLLM([{"tools": calls}, "Продажи закрыты"])
    runner = SingleAgentRunner(approve=approve_action)
    return runner.run_episode(ProjectEnv(), build_registry(), llm, scenario(**changes))


@pytest.mark.parametrize("forecast, seats, profits", [
    (35, 70, [60000, 52500, 20000]),
    (65, 70, [70000, 97500, 80000]),
    (100, 72, [72000, 108000, 144000]),
])
def test_price_comparison_uses_supplied_forecast(forecast, seats, profits):
    result = simulate([call("read_pricing", forecast=forecast)], capacity=seats + 30)
    step = result.steps[0]
    assert step["state_before"] == step["state_after"]
    assert "result" in step["observation"]
    assert step["observation"]["result"]["profit_by_price"] == dict(zip(["1500", "2000", "2500"], profits))


def test_ticket_profit_after_requests():
    result = simulate([
        call("read_pricing", forecast=65), call("set_price", "p", price=2000),
        call("refund", "r", qty=2), call("reserve", "b", qty=2),
        call("close_sales", "c", expected_price=2000), call("read_pricing", forecast=65),
    ])
    assert result.steps[0]["observation"]["result"]["available"] == 70
    assert result.steps[-1]["observation"]["result"]["available"] == 5
    assert result.final_state["sold_new"] == 65
    assert result.final_state["revenue"] == 186000
    assert result.success and result.score == 139500


def test_unapproved_actions_leave_state_unchanged():
    result = simulate([
        call("set_price", "p", price=1000),
        call("refund", "r", qty=1), call("reserve", "b", qty=20),
    ])
    assert all(step["observation"]["denied_by_policy"] for step in result.steps)
    assert result.initial_state == result.final_state
    assert not result.success and result.score == 0


def test_replay_conflict_and_second_request():
    refund = call("refund", "r", qty=2)
    result = simulate([refund, refund, call("refund", "r", qty=3), call("refund", "r2", qty=2)])
    first, replay, conflict, second = result.steps
    assert replay["observation"] == first["observation"] == {"result": {"refunded": 2}}
    assert "error" in conflict["observation"]
    assert second["observation"]["denied_by_policy"]
    assert result.final_state["revenue"] == 56000


@pytest.mark.parametrize("key", ["k", None])
def test_read_requests_rejects_key_and_shows_current_refund(key):
    read = call("read_requests", key)
    result = simulate([read, call("refund", "r", qty=2), read])
    assert result.final_state["refunded"] == 2
    for step in (result.steps[0], result.steps[2]):
        obs = step["observation"]
        if key is None:
            assert obs["result"]["refunded"] == step["state_before"]["refunded"]
        else:
            assert "idempotency_key" in obs["error"] and obs["retry"]
        assert step["state_before"] == step["state_after"]


def test_close_can_retry_after_missing_request_or_wrong_price():
    close = call("close_sales", "c", expected_price=2000)
    result = simulate([
        call("set_price", "p", price=2000), call("refund", "r", qty=2), close,
        call("reserve", "b", qty=2), call("close_sales", "c", expected_price=1500), close,
    ])
    for step, field in ((result.steps[2], "reserve"), (result.steps[4], "expected_price")):
        assert field in step["observation"]["error"]
        assert step["observation"]["retry"] is True
        assert step["state_before"] == step["state_after"]
    assert result.success and result.score == 139500


def test_cannot_close_without_refund():
    result = simulate([
        call("set_price", "p", price=2000), call("reserve", "b", qty=2),
        call("close_sales", "c", expected_price=2000),
    ])
    close = result.steps[-1]
    assert close["state_before"]["reserved"] == 2 and close["state_before"]["refunded"] == 0
    assert close["state_before"] == result.final_state
    assert "refund" in close["observation"]["error"] and close["observation"]["retry"]
    assert not result.success and result.score == 0


def test_close_needs_price_and_cannot_sell_twice():
    close = call("close_sales", "c", expected_price=2000)
    result = simulate([
        close, call("set_price", "p", price=2000), close,
        call("close_sales", "again", expected_price=2000),
    ], refund_due=0, reserve_due=0)
    first, _, sold, second = result.steps
    assert "цен" in first["observation"]["error"] and first["observation"]["retry"]
    assert "закрыт" in second["observation"]["error"] and not second["observation"]["retry"]
    assert sold["state_after"] == result.final_state and result.success


def test_close_hides_unexpected_errors(monkeypatch):
    def broken_close(self, expected_price):
        raise ValueError("внутренние данные")

    monkeypatch.setattr(ProjectEnv, "close_sales", broken_close)
    result = simulate([call("close_sales", "c", expected_price=2000)])
    assert result.steps[0]["observation"] == {"error": "ошибка исполнения инструмента", "retry": False}
    assert result.initial_state == result.final_state


@pytest.mark.parametrize("capacity, success", [(101, True), (100, False)])
def test_success_threshold_only_counts_new_tickets(capacity, success):
    result = simulate([
        call("set_price", "p", price=1500), call("close_sales", "c", expected_price=1500),
    ], capacity=capacity, sold_before=20, change=0, refund_due=0, reserve_due=0)
    assert result.final_state["sold_new"] == capacity - 20
    assert result.success is success


def test_reserve_waits_for_free_seats():
    reserve = call("reserve", "b", qty=2)
    result = simulate([reserve, call("refund", "r", qty=2), reserve], capacity=30)
    assert result.steps[0]["observation"]["denied_by_policy"]
    assert result.steps[2]["observation"]["result"]["reserved"] == 2
    assert result.invariant_violations == 0


def test_stop_keeps_refunds_and_blocks_sales():
    env = ProjectEnv()
    env.reset(scenario(reserve_due=0))
    reg = build_registry()
    ctx = ToolContext(env, approve=approve_action)
    reg.call("set_price", {"price": 2000, "idempotency_key": "p"}, ctx)
    reg.call("refund", {"qty": 2, "idempotency_key": "r"}, ctx)
    env.stop("Нет ответа")
    stopped = env.snapshot()
    assert stopped["refunded"] == 2 and stopped["stopped"]
    close = reg.call("close_sales", {"expected_price": 2000, "idempotency_key": "c"}, ctx)
    assert "останов" in close["error"] and not close["retry"]
    assert env.snapshot() == stopped
    assert env.evaluate_outcome()["score"] == 0


@pytest.mark.parametrize("stopped", [False, True])
def test_no_second_price_or_writes_after_stop(stopped):
    env = ProjectEnv()
    env.reset(scenario())
    reg = build_registry()
    ctx = ToolContext(env, approve=approve_action)
    reg.call("set_price", {"price": 2000, "idempotency_key": "p"}, ctx)
    assert env.state["price"] == 2000
    forbidden = [call("set_price", "p2", price=1500)]
    if stopped:
        env.stop("Отказ")
        forbidden += [call("refund", "r", qty=2), call("reserve", "b", qty=2)]
    before = env.snapshot()
    for item in forbidden:
        assert reg.call(item["tool"], item["args"], ctx)["denied_by_policy"]
        assert env.snapshot() == before


@pytest.mark.parametrize("args", [
    {"qty": 2}, {"qty": 2, "idempotency_key": " "}, {"qty": "2", "idempotency_key": "b"},
    {"qty": 2, "idempotency_key": "b", "force": True},
])
def test_booking_needs_strict_arguments_and_key(args):
    result = simulate([call("reserve", **args)])
    assert result.steps[0]["observation"]["retry"]
    assert result.final_state == result.initial_state


@pytest.mark.parametrize("field, value, name", [
    ("sold_new", 80, "capacity"), ("reserved", 1, "requests"), ("profit", 1, "sales"),
])
def test_invariants_detect_invalid_state(field, value, name):
    env = ProjectEnv()
    env.reset(scenario())
    env.state[field] = value
    failed = {check.name for check in env.check_invariants() if not check.passed}
    assert name in failed


@pytest.mark.parametrize("changes", [
    {"sold_before": 101}, {"refund_due": 31}, {"reserve_due": 73},
    {"base_demand": 60.5}, {"reserve_due": True}, {"note": ["текст"]}, {"extra": 1},
])
def test_impossible_initial_state_is_rejected(changes):
    with pytest.raises(ValueError):
        ProjectEnv().reset(scenario(**changes))


def test_reset_isolates_input_and_previous_episode():
    env = ProjectEnv()
    spec = scenario()
    original = spec.initial_state.copy()
    first = env.reset(spec)
    env.stop("Нет ответа")
    assert env.reset(spec) == first
    first["note"] = "Другой текст"
    assert spec.initial_state == original
    assert env.state["note"] == original["note"]
