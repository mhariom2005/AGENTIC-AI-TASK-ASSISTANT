"""Pydantic schemas: the typed contract between LLM, planner, tools, services and UI.

Pydantic v2 API. LLM-facing models use extra="ignore" so harmless extra keys from the
model do not fail validation, while required fields and enums are still enforced.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from database.models import ApprovalStatus, PlanStatus, Priority, StepStatus, TaskStatus  # re-exported

__all__ = ["Priority", "TaskStatus", "PlanStatus", "ApprovalStatus", "StepStatus", "Intent", "TaskCreate",
           "TaskUpdate", "Task", "EventCreate", "EventUpdate", "CalendarEvent", "PlanStep", "PlannerOutput",
           "ExecutionPlan", "ToolResult", "ExecutionReport", "StepReport", "is_reference"]


class Intent(str, Enum):
    CREATE_TASKS = "create_tasks"
    MANAGE_TASKS = "manage_tasks"
    SCHEDULE_EVENTS = "schedule_events"
    ANALYZE_DOCUMENT = "analyze_document"
    QUERY_DOCUMENTS = "query_documents"
    STUDY_PLAN = "study_plan"
    GENERAL_QUESTION = "general_question"
    OTHER = "other"

    @classmethod
    def _missing_(cls, value):          # unknown labels from a small LLM degrade to OTHER, not a crash
        return cls.OTHER


def _clean(v: Optional[str]) -> Optional[str]:
    return v.strip() if isinstance(v, str) else v


# ------------------------------------------------------------------ tasks
class TaskCreate(BaseModel):
    model_config = ConfigDict(extra="ignore", use_enum_values=False)
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=5000)
    priority: Priority = Priority.MEDIUM
    deadline: Optional[date] = None
    source_document_id: Optional[str] = None

    @field_validator("title")
    @classmethod
    def _title(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("title must not be blank")
        return v


class TaskUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: Optional[str] = Field(default=None, min_length=1, max_length=200)
    description: Optional[str] = Field(default=None, max_length=5000)
    priority: Optional[Priority] = None
    status: Optional[TaskStatus] = None
    deadline: Optional[date] = None

    @field_validator("title")
    @classmethod
    def _title(cls, v):
        if v is not None and not v.strip():
            raise ValueError("title must not be blank")
        return _clean(v)


class Task(BaseModel):
    id: str
    title: str
    description: str = ""
    priority: Priority
    status: TaskStatus
    deadline: Optional[date] = None
    source_document_id: Optional[str] = None
    plan_id: Optional[str] = None
    created_at: str
    updated_at: str
    completed_at: Optional[str] = None


# ----------------------------------------------------------------- calendar
class EventCreate(BaseModel):
    model_config = ConfigDict(extra="ignore")
    title: str = Field(min_length=1, max_length=200)
    start_time: datetime
    end_time: datetime
    description: str = Field(default="", max_length=5000)
    location: str = Field(default="", max_length=300)
    task_id: Optional[str] = None

    @model_validator(mode="after")
    def _order(self):
        if self.end_time <= self.start_time:
            raise ValueError("end_time must be after start_time")
        if not self.title.strip():
            raise ValueError("title must not be blank")
        return self


class EventUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: Optional[str] = Field(default=None, min_length=1, max_length=200)
    description: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    location: Optional[str] = None
    task_id: Optional[str] = None


class CalendarEvent(BaseModel):
    id: str
    title: str
    description: str = ""
    start_time: datetime
    end_time: datetime
    location: str = ""
    task_id: Optional[str] = None
    plan_id: Optional[str] = None
    created_at: str
    updated_at: str


# -------------------------------------------------------------------- plans
def is_reference(value: Any) -> bool:
    """True for placeholders like "$s1.task_id" that point at an earlier step's output."""
    return isinstance(value, str) and value.startswith("$") and "." in value[1:]


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="ignore")
    step_id: str = Field(pattern=r"^[A-Za-z0-9_\-]{1,32}$")
    description: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    priority: Priority = Priority.MEDIUM
    expected_output: str = ""
    rationale: str = ""                       # why this tool was chosen (EXPLAIN requirement)
    status: StepStatus = StepStatus.PENDING


class PlannerOutput(BaseModel):
    """Exactly what the LLM must return (validated; retried on failure)."""
    model_config = ConfigDict(extra="ignore")
    intent: Intent = Intent.OTHER
    rationale: str = ""
    needs_clarification: bool = False
    clarification_questions: list[str] = Field(default_factory=list)
    steps: list[PlanStep] = Field(default_factory=list)


class ExecutionPlan(BaseModel):
    plan_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    conversation_id: Optional[str] = None
    user_request: str
    intent: Intent = Intent.OTHER
    rationale: str = ""
    steps: list[PlanStep] = Field(default_factory=list)
    status: PlanStatus = PlanStatus.AWAITING_APPROVAL
    approval_status: ApprovalStatus = ApprovalStatus.PENDING
    clarification_questions: list[str] = Field(default_factory=list)
    summary: Optional[str] = None

    @model_validator(mode="after")
    def _structure(self):
        ids = [s.step_id for s in self.steps]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate step_id in plan")
        known = set(ids)
        for s in self.steps:
            for dep in s.depends_on:
                if dep not in known:
                    raise ValueError(f"step {s.step_id} depends on unknown step {dep}")
                if dep == s.step_id:
                    raise ValueError(f"step {s.step_id} depends on itself")
        self.ordered_steps()                  # raises ValueError on cycles
        return self

    def ordered_steps(self) -> list[PlanStep]:
        """Topological order (Kahn), stable w.r.t. original order. Raises ValueError on a cycle."""
        remaining = {s.step_id: s for s in self.steps}
        done: set[str] = set()
        ordered: list[PlanStep] = []
        while remaining:
            ready = [s for s in remaining.values() if all(d in done for d in s.depends_on)]
            if not ready:
                raise ValueError("plan contains a dependency cycle")
            for s in ready:
                ordered.append(s); done.add(s.step_id); del remaining[s.step_id]
        return ordered


# ----------------------------------------------------------------- results
class ToolResult(BaseModel):
    success: bool
    summary: str = ""
    output: dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None


class StepReport(BaseModel):
    step_id: str
    tool: str
    status: StepStatus
    summary: str = ""
    error: Optional[str] = None
    duration_ms: Optional[int] = None
    execution_id: Optional[str] = None


class ExecutionReport(BaseModel):
    plan_id: str
    status: PlanStatus
    steps: list[StepReport]
    summary: str

    @property
    def succeeded(self) -> int:
        return sum(1 for s in self.steps if s.status == StepStatus.SUCCESS)

    @property
    def failed(self) -> int:
        return sum(1 for s in self.steps if s.status == StepStatus.FAILED)
