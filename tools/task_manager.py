"""Task tools exposed to the planner: create_task, list_tasks, update_task, complete_task, delete_task."""
from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel, Field

from core.schemas import Priority, TaskCreate, TaskStatus, TaskUpdate, ToolResult
from services.task_service import TaskService
from tools.base import Tool, ToolContext


class TaskIdArgs(BaseModel):
    task_id: str = Field(min_length=1)


class UpdateTaskArgs(TaskUpdate):
    task_id: str = Field(min_length=1)


class ListTasksArgs(BaseModel):
    status: Optional[TaskStatus] = None
    priority: Optional[Priority] = None
    search: Optional[str] = None
    due_before: Optional[date] = None
    limit: int = Field(default=50, ge=1, le=500)


class _TaskTool(Tool):
    def __init__(self, service: TaskService):
        self.service = service


class CreateTaskTool(_TaskTool):
    name = "create_task"
    description = "Create one task (title, description, priority, deadline YYYY-MM-DD). Rejects duplicates."
    args_schema = TaskCreate

    def run(self, args: TaskCreate, ctx: ToolContext) -> ToolResult:
        t = self.service.create(args, plan_id=ctx.plan_id)
        return ToolResult(success=True, summary=f"Created task '{t.title}' (due {t.deadline or 'n/a'}, {t.priority.value})",
                          output={"task_id": t.id, "title": t.title})


class ListTasksTool(_TaskTool):
    name = "list_tasks"
    description = "List/search existing tasks, optionally filtered by status, priority, text or due date."
    args_schema = ListTasksArgs

    def run(self, args: ListTasksArgs, ctx: ToolContext) -> ToolResult:
        tasks = self.service.list(status=args.status, priority=args.priority, search=args.search,
                                  due_before=args.due_before, limit=args.limit)
        return ToolResult(success=True, summary=f"Found {len(tasks)} task(s)",
                          output={"count": len(tasks), "tasks": [{"id": t.id, "title": t.title, "status": t.status.value,
                                                                  "deadline": str(t.deadline or "")} for t in tasks]})


class UpdateTaskTool(_TaskTool):
    name = "update_task"
    description = "Update fields of an existing task identified by task_id."
    args_schema = UpdateTaskArgs

    def run(self, args: UpdateTaskArgs, ctx: ToolContext) -> ToolResult:
        data = args.model_dump(exclude_unset=True, exclude={"task_id"})
        t = self.service.update(args.task_id, TaskUpdate(**data))
        return ToolResult(success=True, summary=f"Updated task '{t.title}'", output={"task_id": t.id})


class CompleteTaskTool(_TaskTool):
    name = "complete_task"
    description = "Mark a task as completed."
    args_schema = TaskIdArgs

    def run(self, args: TaskIdArgs, ctx: ToolContext) -> ToolResult:
        t = self.service.complete(args.task_id)
        return ToolResult(success=True, summary=f"Completed task '{t.title}'", output={"task_id": t.id})


class DeleteTaskTool(_TaskTool):
    name = "delete_task"
    description = "Permanently delete a task (destructive)."
    args_schema = TaskIdArgs

    def run(self, args: TaskIdArgs, ctx: ToolContext) -> ToolResult:
        self.service.delete(args.task_id)
        return ToolResult(success=True, summary=f"Deleted task {args.task_id}", output={"task_id": args.task_id})


def task_tools(service: TaskService) -> list[Tool]:
    return [CreateTaskTool(service), ListTasksTool(service), UpdateTaskTool(service),
            CompleteTaskTool(service), DeleteTaskTool(service)]
