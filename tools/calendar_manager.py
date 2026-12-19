"""Calendar tools: create_calendar_event, list_upcoming_events, delete_calendar_event, export_ics."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from core.schemas import EventCreate, ToolResult
from services.calendar_service import CalendarService
from tools.base import Tool, ToolContext


class UpcomingArgs(BaseModel):
    days: int = Field(default=14, ge=1, le=365)
    limit: int = Field(default=50, ge=1, le=500)


class EventIdArgs(BaseModel):
    event_id: str = Field(min_length=1)


class ExportArgs(BaseModel):
    filename: str = Field(default="calendar.ics", pattern=r"^[\w\-. ]{1,80}$")
    event_ids: Optional[list[str]] = None


class CreateEventTool(Tool):
    name = "create_calendar_event"
    description = ("Create a local calendar event (ISO datetimes). Set task_id (e.g. \"$s1.task_id\") "
                   "to link the event to a task created in an earlier step.")
    args_schema = EventCreate

    def __init__(self, service: CalendarService):
        self.service = service

    def run(self, args: EventCreate, ctx: ToolContext) -> ToolResult:
        e = self.service.create(args, plan_id=ctx.plan_id)
        return ToolResult(success=True, summary=f"Created event '{e.title}' at {e.start_time:%Y-%m-%d %H:%M}",
                          output={"event_id": e.id, "title": e.title})


class ListUpcomingTool(Tool):
    name = "list_upcoming_events"
    description = "List upcoming calendar events within the next N days."
    args_schema = UpcomingArgs

    def __init__(self, service: CalendarService):
        self.service = service

    def run(self, args: UpcomingArgs, ctx: ToolContext) -> ToolResult:
        ev = self.service.upcoming(args.days, args.limit)
        return ToolResult(success=True, summary=f"{len(ev)} upcoming event(s)",
                          output={"count": len(ev), "events": [{"id": e.id, "title": e.title,
                                                                "start": e.start_time.isoformat()} for e in ev]})


class DeleteEventTool(Tool):
    name = "delete_calendar_event"
    description = "Delete a calendar event by event_id (destructive)."
    args_schema = EventIdArgs

    def __init__(self, service: CalendarService):
        self.service = service

    def run(self, args: EventIdArgs, ctx: ToolContext) -> ToolResult:
        self.service.delete(args.event_id)
        return ToolResult(success=True, summary=f"Deleted event {args.event_id}", output={"event_id": args.event_id})


class ExportIcsTool(Tool):
    name = "export_ics"
    description = "Export calendar events (all, or given event_ids) to an .ics file in the exports folder."
    args_schema = ExportArgs

    def __init__(self, service: CalendarService, exports_dir: Path):
        self.service, self.exports_dir = service, exports_dir

    def run(self, args: ExportArgs, ctx: ToolContext) -> ToolResult:
        name = re.sub(r"[^\w\-. ]", "_", Path(args.filename).name)
        if not name.lower().endswith(".ics"):
            name += ".ics"
        path = self.exports_dir / name
        self.service.export_ics(args.event_ids, path)
        return ToolResult(success=True, summary=f"Exported calendar to {name}", output={"path": str(path)})


def calendar_tools(service: CalendarService, exports_dir: Path) -> list[Tool]:
    return [CreateEventTool(service), ListUpcomingTool(service), DeleteEventTool(service),
            ExportIcsTool(service, exports_dir)]
