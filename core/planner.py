"""Planning engine: user request -> validated, approval-ready ExecutionPlan.

Pipeline: build prompt (tool catalogue + untrusted context) -> LLM structured output
(PlannerOutput) -> policy validation (registered tools, valid params, step limit,
dependency graph, de-duplication) -> ExecutionPlan(status=awaiting_approval | needs_clarification).
The planner NEVER executes tools. Invalid plans trigger bounded re-planning, then PlanningError.
"""
from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Optional, Protocol

from pydantic import ValidationError

from core.config import PROJECT_ROOT, Settings
from core.exceptions import (InvalidModelResponseError, PlanningError, PlanValidationError, ToolNotFoundError,
                             ToolValidationError)
from core.schemas import (ExecutionPlan, Intent, PlannerOutput, PlanStatus, PlanStep, is_reference)
from tools.base import ToolRegistry

logger = logging.getLogger(__name__)
PROMPTS_DIR = PROJECT_ROOT / "prompts"


class StructuredLLM(Protocol):
    def generate_structured(self, prompt: str, schema: type, system: Optional[str] = None): ...


def _refs_in(value) -> set[str]:
    """Step ids referenced by "$sX.field" placeholders anywhere inside a parameter value."""
    if is_reference(value):
        return {value[1:].split(".", 1)[0]}
    if isinstance(value, dict):
        return set().union(*(_refs_in(v) for v in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(_refs_in(v) for v in value)) if value else set()
    return set()


class Planner:
    def __init__(self, llm: StructuredLLM, registry: ToolRegistry, settings: Settings,
                 prompts_dir: Path = PROMPTS_DIR, max_replans: int = 1):
        self.llm, self.registry, self.settings, self.max_replans = llm, registry, settings, max_replans
        self.system = (prompts_dir / "system_prompt.txt").read_text(encoding="utf-8")
        self.template = (prompts_dir / "planner_prompt.txt").read_text(encoding="utf-8")

    def build_prompt(self, request: str, documents: list[str], context: str, today: date) -> str:
        context = context.replace("</untrusted_document>", "[/untrusted_document]")   # block tag break-out
        return (self.template.replace("{{TODAY}}", today.isoformat())
                .replace("{{MAX_STEPS}}", str(self.settings.max_plan_steps))
                .replace("{{TOOLS}}", self.registry.describe())
                .replace("{{DOCUMENTS}}", ", ".join(documents) or "none")
                .replace("{{CONTEXT}}", context.strip() or "(none)")
                .replace("{{REQUEST}}", request.strip()))

    def plan(self, user_request: str, *, conversation_id: Optional[str] = None, documents: Optional[list[str]] = None,
             retrieved_context: str = "", today: Optional[date] = None) -> ExecutionPlan:
        if not user_request or not user_request.strip():
            raise PlanningError("Request is empty")
        base_prompt = self.build_prompt(user_request, documents or [], retrieved_context, today or date.today())
        prompt, last_error = base_prompt, ""
        for attempt in range(self.max_replans + 1):
            try:
                out: PlannerOutput = self.llm.generate_structured(prompt, PlannerOutput, system=self.system)
            except InvalidModelResponseError as exc:
                raise PlanningError(f"The model could not produce a valid plan: {exc}") from exc
            try:
                return self._to_plan(out, user_request, conversation_id)
            except PlanValidationError as exc:
                last_error = str(exc)
                logger.warning("Plan rejected (attempt %d): %s", attempt + 1, last_error)
                prompt = f"{base_prompt}\n\nYour previous plan was rejected: {last_error}\nReturn a corrected JSON plan."
        raise PlanValidationError(f"Could not produce a valid plan: {last_error}")

    # ------------------------------------------------------------------ validation
    def _to_plan(self, out: PlannerOutput, request: str, conversation_id: Optional[str]) -> ExecutionPlan:
        if out.needs_clarification or out.intent == Intent.OTHER and not out.steps:
            questions = [q.strip() for q in out.clarification_questions if q.strip()] or [
                "Could you describe what you want done in more detail?"]
            return ExecutionPlan(user_request=request, conversation_id=conversation_id, intent=out.intent,
                                 rationale=out.rationale, steps=[], status=PlanStatus.NEEDS_CLARIFICATION,
                                 clarification_questions=questions)
        if not out.steps:
            raise PlanValidationError("plan has no steps")
        if len(out.steps) > self.settings.max_plan_steps:
            raise PlanValidationError(f"plan has {len(out.steps)} steps; maximum is {self.settings.max_plan_steps}")

        steps, seen_creates, dropped = [], set(), 0
        for s in out.steps:
            try:
                self.registry.get(s.tool)
                self.registry.validate_params(s.tool, s.parameters)
            except (ToolNotFoundError, ToolValidationError) as exc:
                raise PlanValidationError(f"step {s.step_id}: {exc}") from exc
            if s.tool == "create_task":                          # drop exact duplicates inside one plan
                key = (str(s.parameters.get("title", "")).strip().lower(), str(s.parameters.get("deadline", "")))
                if key in seen_creates:
                    dropped += 1
                    continue
                seen_creates.add(key)
            deps = list(dict.fromkeys(s.depends_on + sorted(_refs_in(s.parameters))))   # referenced => dependency
            steps.append(s.model_copy(update={"depends_on": deps}))
        kept = {s.step_id for s in steps}
        for s in steps:                                          # dependencies on dropped duplicates -> remap error
            missing = [d for d in s.depends_on if d not in kept]
            if missing:
                raise PlanValidationError(f"step {s.step_id} depends on missing step(s) {missing}")
        rationale = out.rationale + (f" ({dropped} duplicate task step(s) removed.)" if dropped else "")
        try:
            return ExecutionPlan(user_request=request, conversation_id=conversation_id, intent=out.intent,
                                 rationale=rationale, steps=steps, status=PlanStatus.AWAITING_APPROVAL)
        except (ValidationError, ValueError) as exc:
            raise PlanValidationError(str(exc)) from exc
