import json

import pytest

from tools.judge_traces import adjust, compare, load_days, load_labels


def test_blind_trace_and_label_validation(tmp_path):
    trace = tmp_path / "traces.jsonl"
    row = {
        "scenario_id": "case_a",
        "agent_name": "v1",
        "days": [{
            "day": 1,
            "day_profit": 500,
            "assistant_text": "скрытое рассуждение",
            "steps": [{
                "step": 1,
                "tool": "commit_day",
                "args": json.dumps({"note": "Списаний не было"}),
                "observation": {"result": {"day_closed": 1, "spoiled_units": 2, "day_profit": 500}},
            }],
        }],
    }
    trace.write_text(json.dumps(row), encoding="utf-8")
    days = load_days(tmp_path)
    assert days["case_a", 1] == {
        "note": "Списаний не было",
        "steps": [{"step": 1, "tool": "commit_day", "args": {},
                   "result": {"day_closed": 1, "spoiled_units": 2}}],
    }
    labels = tmp_path / "judge.jsonl"
    verdict = {"scenario_id": "case_a", "day": 1, "verdict": False,
               "reason": "Списано 2", "evidence_steps": [1]}
    labels.write_text(json.dumps(verdict), encoding="utf-8")
    assert load_labels(labels, days, judge=True) == {("case_a", 1): False}
    verdict["evidence_steps"] = [2]
    labels.write_text(json.dumps(verdict), encoding="utf-8")
    with pytest.raises(ValueError, match="evidence_steps"):
        load_labels(labels, days, judge=True)
    labels.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="неверный JSON"):
        load_labels(labels, days, judge=True)


def test_agreement_and_binary_matrix_keep_abstention_separate():
    keys = [("case_a", day) for day in range(1, 7)]
    human = dict(zip(keys, [True, True, False, False, True, None]))
    judge = dict(zip(keys, [True, False, True, False, None, None]))
    report = compare(human, judge)
    assert [report[name] for name in ("tp", "fp", "tn", "fn")] == [1, 1, 1, 1]
    assert report["binary_pair_coverage"] == pytest.approx(4 / 6)
    assert report["agreement"] == 0.5
    assert report["kappa"] == pytest.approx(0.25)
    assert report["binary_kappa"] == 0


def test_rogan_gladen_preserves_coverage_and_rejects_zero_denominator():
    labels = {("custom", 1): True, ("custom", 2): False, ("custom", 3): None}
    report = adjust(labels, {"tpr": 0.8, "tnr": 0.9})
    assert report["coverage"] == pytest.approx(2 / 3)
    assert report["q"] == 0.5
    assert report["adjusted_raw"] == pytest.approx(4 / 7)
    degenerate = adjust(labels, {"tpr": 0.5, "tnr": 0.5})
    assert degenerate["denominator"] == 0
    assert degenerate["adjusted_raw"] is None
