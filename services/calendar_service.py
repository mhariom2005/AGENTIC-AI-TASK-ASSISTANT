"""Local calendar logic: events CRUD, task association, upcoming view, ICS export.

No external calendar API is used. ICS files import into Google/Outlook/Apple Calendar manually.
`icalendar` is imported lazily so the rest of the app works if it is missing.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from core.exceptions import AppError, DuplicateEventError, NotFoundError
from core.schemas import CalendarEvent, EventCreate, EventUpdate
from database.repositories import EventRepository, TaskRepository
from services.task_service import to_db_value

logger = logging.getLogger(__name__)


class CalendarService:
    def __init__(self, events: EventRepository, tasks: Optional[TaskRepository] = None):
        self.events, self.tasks = events, tasks

    def create(self, data: EventCreate, plan_id: Optional[str] = None, allow_duplicate: bool = False) -> CalendarEvent:
        start = to_db_value(data.start_time)
        if data.task_id and self.tasks is not None:
            self.tasks.get(data.task_id)                      # raises NotFoundError if the task is missing
        if not allow_duplicate and self.events.find_duplicate(data.title, start):
            raise DuplicateEventError(f"Event '{data.title}' at {start} already exists")
        row = self.events.create({"title": data.title.strip(), "description": data.description,
                                  "start_time": start, "end_time": to_db_value(data.end_time),
                                  "location": data.location, "task_id": data.task_id, "plan_id": plan_id})
        return CalendarEvent.model_validate(row)

    def get(self, event_id: str) -> CalendarEvent:
        return CalendarEvent.model_validate(self.events.get(event_id))

    def update(self, event_id: str, data: EventUpdate) -> CalendarEvent:
        current = self.events.get(event_id)
        fields = {k: to_db_value(v) for k, v in data.model_dump(exclude_unset=True).items()}
        start = fields.get("start_time", current["start_time"])
        end = fields.get("end_time", current["end_time"])
        if datetime.fromisoformat(end) <= datetime.fromisoformat(start):
            raise AppError("end_time must be after start_time")
        return CalendarEvent.model_validate(self.events.update(event_id, fields))

    def delete(self, event_id: str) -> None:
        self.events.delete(event_id)

    def upcoming(self, days: int = 14, limit: int = 100, now: Optional[datetime] = None) -> list[CalendarEvent]:
        now = now or datetime.now()
        rows = self.events.list(start_from=now.isoformat(), start_to=(now + timedelta(days=days)).isoformat(),
                                limit=limit)
        return [CalendarEvent.model_validate(r) for r in rows]

    def for_task(self, task_id: str) -> list[CalendarEvent]:
        return [CalendarEvent.model_validate(r) for r in self.events.list(task_id=task_id)]

    def export_ics(self, event_ids: Optional[list[str]] = None, path: Optional[Path] = None) -> bytes:
        """Return ICS bytes for the given events (all events if None); also write to `path` if given."""
        try:
            from icalendar import Calendar, Event
        except ImportError as exc:
            raise AppError("ICS export needs the 'icalendar' package: pip install icalendar") from exc
        rows = [self.events.get(i) for i in event_ids] if event_ids else self.events.list(limit=5000)
        if not rows:
            raise NotFoundError("No events to export")
        cal = Calendar()
        cal.add("prodid", "-//Agentic AI Task Assistant//EN")
        cal.add("version", "2.0")
        for r in rows:
            ev = Event()
            ev.add("uid", f"{r['id']}@agentic-task-assistant")
            ev.add("summary", r["title"])
            ev.add("dtstart", datetime.fromisoformat(r["start_time"]))
            ev.add("dtend", datetime.fromisoformat(r["end_time"]))
            ev.add("dtstamp", datetime.now(timezone.utc))
            if r["description"]:
                ev.add("description", r["description"])
            if r["location"]:
                ev.add("location", r["location"])
            cal.add_component(ev)
        data = cal.to_ical()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return data
