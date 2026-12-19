"""Plan lifecycle + controlled execution + audit logging (human-in-the-loop).

Lifecycle: awaiting_approval -> approved -> executing -> completed | partial | failed
           awaiting_approval -> rejected ; awaiting_approval/approved -> cancelled
Guarantees:
  * execute() refuses any plan that is not 'approved' (PlanNotApprovedError).
  * approved->executing is an atomic compare-and-set, so a plan can run at most once.
  * every tool call (success, failure, skipped) gets a tool_executions row.
  * a step whose dependency did not succeed is SKIPPED, never run, never reported as success.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from core.exceptions import (AppError, NotFoundError, PlanAlreadyExecutedError, PlanNotApprovedError,
                             ToolValidationError)
from core.schemas import (ExecutionPlan, ExecutionReport, PlanStatus, PlanStep, StepReport, StepStatus, ToolResult,
                          is_reference)
from database.models import utcnow_iso
from database.repositories import PlanRepository, ToolLogRepository
from tools.base import ToolContext, ToolRegistry

logger = logging.getLogger(__name__)
_RERUN_STATES = {"executing", "completed", "partial", "failed", "cancelled", "rejected"}


def resolve_references(value: Any, outputs: dict[str, dict[str, Any]]) -> Any:
    """Replace "$step.field" placeholders by earlier step outputs (recursively)."""
    if is_reference(value):
        step, _, field = value[1:].partition(".")
        try:
            return outputs[step][field]
        except KeyError:
            raise ToolValidationError(f"Unresolvable reference {value}: step '{step}' has no output '{field}'") from None
    if isinstance(value, dict):
        return {k: resolve_references(v, outputs) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_references(v, outputs) for v in value]
    return value


class ExecutionService:
    def __init__(self, plans: PlanRepository, logs: ToolLogRepository, registry: ToolRegistry):
        self.plans, self.logs, self.registry = plans, logs, registry

    # ---- plan persistence -------------------------------------------------------
    def submit_plan(self, plan: ExecutionPlan) -> ExecutionPlan:
        self.plans.save_plan({"plan_id": plan.plan_id, "conversation_id": plan.conversation_id,
                              "user_request": plan.user_request, "intent": plan.intent.value,
                              "rationale": plan.rationale, "status": plan.status.value,
                              "approval_status": plan.approval_status.value,
                              "clarification_questions": plan.clarification_questions},
                             [s.model_dump(mode="json") for s in plan.steps])
        return plan

    def load_plan(self, plan_id: str) -> ExecutionPlan:
        row, steps = self.plans.get_plan(plan_id), self.plans.get_steps(plan_id)
        return ExecutionPlan(plan_id=row["plan_id"], conversation_id=row["conversation_id"],
                             user_request=row["user_request"], intent=row["intent"], rationale=row["rationale"],
                             status=row["status"], approval_status=row["approval_status"],
                             clarification_questions=row["clarification_questions"], summary=row["summary"],
                             steps=[PlanStep.model_validate({k: s[k] for k in (
                                 "step_id", "description", "tool", "parameters", "depends_on", "priority",
                                 "expected_output", "rationale", "status")}) for s in steps])

    # ---- approval -------------------------------------------------------------
    def approve(self, plan_id: str) -> None:
        if not self.plans.transition(plan_id, "awaiting_approval", "approved",
                                     approval_status="approved", approved_at=utcnow_iso()):
            raise PlanNotApprovedError(f"Plan {plan_id} cannot be approved (status: {self.plans.get_plan(plan_id)['status']})")

    def reject(self, plan_id: str) -> None:
        if not self.plans.transition(plan_id, "awaiting_approval", "rejected", approval_status="rejected"):
            raise PlanNotApprovedError(f"Plan {plan_id} cannot be rejected (status: {self.plans.get_plan(plan_id)['status']})")

    def cancel(self, plan_id: str) -> None:
        if not (self.plans.transition(plan_id, "awaiting_approval", "cancelled")
                or self.plans.transition(plan_id, "approved", "cancelled")):
            raise AppError("Only plans that have not started can be cancelled")

    # ---- execution ------------------------------------------------------------
    def execute(self, plan_id: str, cancel_check: Optional[Callable[[], bool]] = None) -> ExecutionReport:
        status = self.plans.get_plan(plan_id)["status"]
        if status in _RERUN_STATES:
            raise PlanAlreadyExecutedError(f"Plan {plan_id} is '{status}' and cannot be executed again")
        if status != "approved":
            raise PlanNotApprovedError(f"Plan {plan_id} is '{status}'; it must be approved before execution")
        if not self.plans.transition(plan_id, "approved", "executing", executed_at=utcnow_iso()):
            raise PlanAlreadyExecutedError(f"Plan {plan_id} was already started")

        plan = self.load_plan(plan_id)
        outputs: dict[str, dict[str, Any]] = {}
        outcome: dict[str, StepStatus] = {}
        reports: list[StepReport] = []
        cancelled = False
        for step in plan.ordered_steps():
            if cancel_check and not cancelled and cancel_check():
                cancelled = True
            reason = None
            if cancelled:
                reason = "cancelled by user"
            else:
                bad = [d for d in step.depends_on if outcome.get(d) != StepStatus.SUCCESS]
                if bad:
                    reason = f"dependency not successful: {', '.join(bad)}"
            if reason:
                eid = self.logs.record_skipped(plan_id, step.step_id, step.tool, reason)
                self.plans.set_step_status(plan_id, step.step_id, "skipped")
                outcome[step.step_id] = StepStatus.SKIPPED
                reports.append(StepReport(step_id=step.step_id, tool=step.tool, status=StepStatus.SKIPPED,
                                          error=reason, execution_id=eid))
                continue
            reports.append(self._run_step(plan_id, step, outputs, outcome))

        ok = sum(r.status == StepStatus.SUCCESS for r in reports)
        if ok == len(reports) and reports:
            final = PlanStatus.COMPLETED
        elif ok == 0:
            final = PlanStatus.CANCELLED if cancelled else PlanStatus.FAILED
        else:
            final = PlanStatus.PARTIAL
        summary = self._summarize(final, reports)
        self.plans.transition(plan_id, "executing", final.value, summary=summary)
        return ExecutionReport(plan_id=plan_id, status=final, steps=reports, summary=summary)

    def _run_step(self, plan_id: str, step: PlanStep, outputs: dict, outcome: dict) -> StepReport:
        params: dict[str, Any] = dict(step.parameters)
        eid = self.logs.start(plan_id, step.step_id, step.tool, params)
        self.plans.set_step_status(plan_id, step.step_id, "running")
        try:
            params = resolve_references(step.parameters, outputs)
            result: ToolResult = self.registry.get(step.tool).invoke(params, ToolContext(plan_id, step.step_id))
            if not result.success:
                raise AppError(result.error or result.summary or "tool reported failure")
        except Exception as exc:                                    # noqa: BLE001 - recorded, not swallowed
            logger.warning("Step %s (%s) failed: %s", step.step_id, step.tool, exc)
            self.logs.finish(eid, "failed", error=f"{type(exc).__name__}: {exc}")
            self.plans.set_step_status(plan_id, step.step_id, "failed")
            outcome[step.step_id] = StepStatus.FAILED
            return StepReport(step_id=step.step_id, tool=step.tool, status=StepStatus.FAILED,
                              error=str(exc), execution_id=eid, duration_ms=self._duration(eid))
        outputs[step.step_id] = result.output
        outcome[step.step_id] = StepStatus.SUCCESS
        self.logs.finish(eid, "success", output_summary=result.summary)
        self.plans.set_step_status(plan_id, step.step_id, "success")
        return StepReport(step_id=step.step_id, tool=step.tool, status=StepStatus.SUCCESS, summary=result.summary,
                          execution_id=eid, duration_ms=self._duration(eid))

    def _duration(self, eid: str) -> Optional[int]:
        for row in self.logs.list():
            if row["execution_id"] == eid:
                return row["duration_ms"]
        return None

    @staticmethod
    def _summarize(final: PlanStatus, reports: list[StepReport]) -> str:
        ok = [r for r in reports if r.status == StepStatus.SUCCESS]
        bad = [r for r in reports if r.status == StepStatus.FAILED]
        skip = [r for r in reports if r.status == StepStatus.SKIPPED]
        lines = [f"Execution {final.value}: {len(ok)} succeeded, {len(bad)} failed, {len(skip)} skipped "
                 f"of {len(reports)} step(s)."]
        lines += [f"  ✔ {r.step_id} {r.tool}: {r.summary}" for r in ok]
        lines += [f"  ✘ {r.step_id} {r.tool}: {r.error}" for r in bad]
        lines += [f"  ⏭ {r.step_id} {r.tool}: {r.error}" for r in skip]
        return "\n".join(lines)

    # ---- history ----------------------------------------------------------------
    def history(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.plans.list_plans(limit=limit)

    def tool_logs(self, plan_id: Optional[str] = None) -> list[dict[str, Any]]:
        return self.logs.list(plan_id=plan_id)
