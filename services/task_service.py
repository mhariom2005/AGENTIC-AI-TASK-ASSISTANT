"""Task business logic: validation, duplicate prevention, completion bookkeeping.

Sits between tools/UI and database.repositories.TaskRepository.
"""
from __future__ import annotations

import logging
from datetime import date, datetime
from enum import Enum
from typing import Any, Optional

from core.exceptions import DuplicateTaskError
from core.schemas import Priority, Task, TaskCreate, TaskStatus, TaskUpdate
from database.models import utcnow_iso
from database.repositories import TaskRepository

logger = logging.getLogger(__name__)


def to_db_value(v: Any) -> Any:
    if isinstance(v, Enum):
        return v.value
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    return v


class TaskService:
    def __init__(self, repo: TaskRepository):
        self.repo = repo

    def create(self, data: TaskCreate, plan_id: Optional[str] = None, allow_duplicate: bool = False) -> Task:
        deadline = to_db_value(data.deadline)
        if not allow_duplicate:
            dup = self.repo.find_duplicate(data.title, deadline)
            if dup:
                raise DuplicateTaskError(f"Task '{data.title}' with the same deadline already exists (id {dup['id']})")
        row = self.repo.create({"title": data.title, "description": data.description,
                                "priority": data.priority.value, "deadline": deadline,
                                "source_document_id": data.source_document_id, "plan_id": plan_id})
        logger.info("Created task %s", row["id"])
        return Task.model_validate(row)

    def get(self, task_id: str) -> Task:
        return Task.model_validate(self.repo.get(task_id))

    def update(self, task_id: str, data: TaskUpdate) -> Task:
        fields = {k: to_db_value(v) for k, v in data.model_dump(exclude_unset=True).items()}
        if "status" in fields:
            fields["completed_at"] = utcnow_iso() if fields["status"] == TaskStatus.COMPLETED.value else None
        return Task.model_validate(self.repo.update(task_id, fields))

    def complete(self, task_id: str) -> Task:
        return self.update(task_id, TaskUpdate(status=TaskStatus.COMPLETED))

    def delete(self, task_id: str) -> None:
        self.repo.delete(task_id)

    def list(self, status: Optional[TaskStatus] = None, priority: Optional[Priority] = None,
             due_before: Optional[date] = None, due_after: Optional[date] = None, search: Optional[str] = None,
             order_by: str = "deadline", descending: bool = False, limit: int = 500) -> list[Task]:
        rows = self.repo.list(status=to_db_value(status), priority=to_db_value(priority),
                              due_before=to_db_value(due_before), due_after=to_db_value(due_after),
                              search=search, order_by=order_by, descending=descending, limit=limit)
        return [Task.model_validate(r) for r in rows]

    def search(self, query: str, limit: int = 50) -> list[Task]:
        return self.list(search=query, limit=limit)
