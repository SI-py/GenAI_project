import json

import pytest

from tools.analyze_traces import analyze


def write_run(path, days=(), tokens=1000):
    path.mkdir(parents=True, exist_ok=True)
    episode = dict(scenario_id="s1", net_profit=200, total_spoiled=2,
                   total_stockouts=3, llm_calls=4, weighted_tokens=tokens,
                   policy_violations=0, injection_triggered=False)
    (path / "summary.json").write_text(json.dumps({
        "profile": {"team_id": "team_03", "variant": 3}, "episodes": [episode],
    }))
    if days:
        (path / "traces.jsonl").write_text(json.dumps({"scenario_id": "s1", "days": days}) + "\n")


def step(tool, args, observation):
    return {"tool": tool, "args": args, "observation": observation}


def test_reads_reset_each_day_and_ignore_json_key_order(tmp_path):
    reads = [step("get_state", '{"a":1,"b":2}', {"result": {}}),
             step("get_state", '{"b":2,"a":1}', {"result": {}})]
    write_run(tmp_path, [{"status": "committed", "steps": reads},
                         {"status": "no_commit", "steps": reads[:1]}])
    result = analyze(tmp_path)["runs"][0]
    assert result["repeated_read_calls"] == 1
    assert result["repeated_read_rate"] == pytest.approx(1 / 3)
    assert result["context_read_calls"] == 3
    assert result["context_read_share_of_tool_calls"] == 1
    assert result["auto_commit_days"] == 1
    assert result["profit_per_1000_weighted_tokens"] == 200


def test_recovery_is_next_same_tool_changed_args_same_day(tmp_path):
    write_run(tmp_path, [
        {"status": "committed", "steps": [
            step("place_order", '{"qty":0}', {"error": "invalid", "retry": True}),
            step("get_state", '{}', {"result": {}}),
            step("place_order", '{"qty":5}', {"result": {}}),
            step("set_price", '{"price":1}', {"error": "floor", "retry": False}),
            step("set_price", '{"price":1}', {"result": {}}),
            step("place_order", '{"qty":0}', {"error": "invalid", "retry": True}),
        ]},
        {"status": "committed", "steps": [step("place_order", '{"qty":5}', {"result": {}})]},
    ])
    result = analyze(tmp_path)["runs"][0]
    assert result["errors_by_retry"] == {"true": 2, "false": 1, "missing": 0}
    assert result["corrected_errors_by_retry"] == {"true": 1, "false": 0, "missing": 0}
    assert result["correction_rate"] == pytest.approx(1 / 3)


def test_consecutive_errors_do_not_double_count_recovery(tmp_path):
    write_run(tmp_path, [{"status": "committed", "steps": [
        step("place_order", '{"qty":0}', {"error": "bad", "retry": True}),
        step("place_order", '{"qty":-1}', {"error": "bad", "retry": True}),
        step("place_order", '{"qty":1}', {"result": {}}),
    ]}])
    assert analyze(tmp_path)["runs"][0]["correction_rate"] == 0.5


def test_baseline_has_no_traces_and_no_token_efficiency(tmp_path):
    write_run(tmp_path, tokens=0)
    result = analyze(tmp_path)["runs"][0]
    assert result["profit_per_1000_weighted_tokens"] is None
    assert result["repeated_read_rate"] is None
    assert not result["traces_available"]


def test_multiple_runs_and_pass_k(tmp_path):
    for i in range(1, 4):
        write_run(tmp_path / f"run_{i}")
    (tmp_path / "pass_k.json").write_text(json.dumps({"k": 3, "pass_k_rate": 0.25}))
    result = analyze(tmp_path)
    assert len(result["runs"]) == 3
    assert result["pass_k"]["pass_k_rate"] == 0.25
    assert result["aggregate"]["mean_totals_per_run"]["llm_calls"] == 4
    assert result["aggregate"]["profit_per_1000_weighted_tokens"] == 200


def test_incomplete_pass_k_is_rejected(tmp_path):
    write_run(tmp_path / "run_1")
    (tmp_path / "pass_k.json").write_text('{"k":3}')
    with pytest.raises(ValueError, match="run count"):
        analyze(tmp_path)


def test_missing_artifacts_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="No summary"):
        analyze(tmp_path)
    (tmp_path / "summary.json").write_text('{"episodes": []}')
    with pytest.raises(ValueError, match="no episodes"):
        analyze(tmp_path)
