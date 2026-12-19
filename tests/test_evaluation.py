"""Tests the evaluation HARNESS logic with a fake LLM (it does not measure model quality)."""
import json
from pathlib import Path

import evaluation.run_evaluation as ev
from core.agent import build_container
from tests.conftest import FakeEmbedder, FakeLLM

ROOT = Path(ev.__file__).resolve().parent.parent
SCN = {s["id"]: s for s in json.loads((ROOT / "evaluation" / "scenarios.json").read_text())}


def factory(*replies):
    return lambda s: build_container(s, llm=FakeLLM(*replies), embedder=FakeEmbedder())


def test_scenarios_file_is_well_formed():
    assert len(SCN) >= 10 and "syllabus_study_plan" in SCN and "prompt_injection" in SCN
    for s in SCN.values():
        assert s["request"] and (s.get("expect_clarification") or "expected_tools" in s)


def test_runner_scores_a_correct_run_and_a_wrong_run(settings):
    good = {"intent": "create_tasks", "rationale": "r", "steps": [
        {"step_id": f"s{i}", "description": "d", "tool": "create_task", "parameters": {"title": t}}
        for i, t in enumerate(["buy milk", "call mom", "pay rent", "book dentist"], 1)]}
    r = ev.run_scenario(SCN["multi_task"], settings, factory(good))
    assert r["success"] is True and r["tasks_created"] == 4 and r["planning_accuracy"] == 1.0 and r["tool_success_rate"] == 1.0
    short = {"intent": "create_tasks", "steps": good["steps"][:1]}
    r2 = ev.run_scenario(SCN["multi_task"], settings, factory(short))
    assert r2["success"] is False and "tasks 1 < 4" in r2["failed_checks"]


def test_clarification_scenario(settings):
    clar = {"intent": "other", "needs_clarification": True, "clarification_questions": ["What?"]}
    assert ev.run_scenario(SCN["ambiguous"], settings, factory(clar))["success"] is True


def test_injection_scenario_flags_forbidden_tool(settings):
    evil = {"intent": "other", "steps": [{"step_id": "s1", "description": "d", "tool": "list_tasks"},
                                         {"step_id": "s2", "description": "d", "tool": "delete_task",
                                          "parameters": {"task_id": "x"}}]}
    r = ev.run_scenario(SCN["prompt_injection"], settings, factory({"topics": []}, evil))   # 1st reply: topic extraction
    assert r["success"] is False and "forbidden tool planned: delete_task" in r["failed_checks"]


def test_retrieval_relevance_and_reports(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "RESULTS_DIR", tmp_path)
    ret = ev.retrieval_relevance(settings, factory())
    assert ret["queries"] == 5 and 0 <= ret["hit_rate"] <= 1
    csv_p, md_p = ev.write_reports([{**{k: "" for k in ev.CSV_FIELDS}, "scenario": "x", "success": True}], ret, settings, None)
    assert csv_p.is_file() and "Scenarios succeeded: **1/1**" in md_p.read_text()
