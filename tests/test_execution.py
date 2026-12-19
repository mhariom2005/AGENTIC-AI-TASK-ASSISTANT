import pytest

from core.exceptions import PlanAlreadyExecutedError, PlanNotApprovedError
from core.schemas import ExecutionPlan, PlanStatus, PlanStep, StepStatus


def make_plan(**over):
    steps = [PlanStep(step_id="s1", description="t", tool="create_task",
                      parameters={"title": "Study Unit 1", "deadline": "2026-12-01"}),
             PlanStep(step_id="s2", description="e", tool="create_calendar_event", depends_on=["s1"],
                      parameters={"title": "Study Unit 1", "start_time": "2026-12-01T18:00:00",
                                  "end_time": "2026-12-01T19:00:00", "task_id": "$s1.task_id"})]
    return ExecutionPlan(user_request="plan", steps=over.get("steps", steps))


def test_cannot_execute_unapproved_plan(stack):
    plan = stack.exec.submit_plan(make_plan())
    with pytest.raises(PlanNotApprovedError):
        stack.exec.execute(plan.plan_id)
    assert stack.tasks.list() == []                      # nothing ran


def test_rejected_plan_never_runs(stack):
    plan = stack.exec.submit_plan(make_plan())
    stack.exec.reject(plan.plan_id)
    with pytest.raises(PlanAlreadyExecutedError):
        stack.exec.execute(plan.plan_id)


def test_happy_path_persists_everything_and_links_event_to_task(stack):
    plan = stack.exec.submit_plan(make_plan())
    stack.exec.approve(plan.plan_id)
    report = stack.exec.execute(plan.plan_id)
    assert report.status == PlanStatus.COMPLETED and report.succeeded == 2
    task = stack.tasks.list()[0]
    assert [e.task_id for e in stack.cal.for_task(task.id)] == [task.id]
    logs = stack.exec.tool_logs(plan.plan_id)
    assert [l["status"] for l in logs] == ["success", "success"] and all(l["duration_ms"] is not None for l in logs)
    assert stack.exec.plans.get_plan(plan.plan_id)["status"] == "completed"


def test_second_execution_is_blocked(stack):
    plan = stack.exec.submit_plan(make_plan())
    stack.exec.approve(plan.plan_id); stack.exec.execute(plan.plan_id)
    with pytest.raises(PlanAlreadyExecutedError):
        stack.exec.execute(plan.plan_id)
    assert len(stack.tasks.list()) == 1


def test_failure_is_recorded_and_dependents_skipped(stack):
    bad = make_plan()
    bad.steps[0].parameters = {"title": "x", "deadline": "2026-12-01"}
    stack.tasks.create(__import__("core.schemas", fromlist=["TaskCreate"]).TaskCreate(title="x", deadline="2026-12-01"))
    plan = stack.exec.submit_plan(bad)                    # create_task now hits the duplicate guard
    stack.exec.approve(plan.plan_id)
    report = stack.exec.execute(plan.plan_id)
    assert report.status == PlanStatus.FAILED
    assert [s.status for s in report.steps] == [StepStatus.FAILED, StepStatus.SKIPPED]
    assert "already exists" in report.steps[0].error
    assert [l["status"] for l in stack.exec.tool_logs(plan.plan_id)] == ["failed", "skipped"]


def test_partial_failure_and_cancellation(stack):
    steps = [PlanStep(step_id="a", description="d", tool="create_task", parameters={"title": "A"}),
             PlanStep(step_id="b", description="d", tool="create_task", parameters={"title": ""})]   # invalid
    p = stack.exec.submit_plan(ExecutionPlan(user_request="x", steps=steps))
    stack.exec.approve(p.plan_id)
    assert stack.exec.execute(p.plan_id).status == PlanStatus.PARTIAL
    p2 = stack.exec.submit_plan(make_plan())
    stack.exec.approve(p2.plan_id)
    rep = stack.exec.execute(p2.plan_id, cancel_check=lambda: True)
    assert rep.status == PlanStatus.CANCELLED and all(s.status == StepStatus.SKIPPED for s in rep.steps)
