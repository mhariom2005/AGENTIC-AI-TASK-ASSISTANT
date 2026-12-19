import pytest
from datetime import datetime

from core.exceptions import DuplicateEventError, NotFoundError
from core.schemas import EventCreate, EventUpdate, TaskCreate


def ev(**kw):
    base = dict(title="Study", start_time=datetime(2026, 12, 1, 18), end_time=datetime(2026, 12, 1, 19))
    return EventCreate(**{**base, **kw})


def test_create_update_delete_upcoming_and_task_link(stack):
    t = stack.tasks.create(TaskCreate(title="T"))
    e = stack.cal.create(ev(task_id=t.id))
    assert stack.cal.for_task(t.id)[0].id == e.id
    assert stack.cal.update(e.id, EventUpdate(location="Library")).location == "Library"
    assert len(stack.cal.upcoming(days=30, now=datetime(2026, 11, 25))) == 1
    stack.cal.delete(e.id)
    with pytest.raises(NotFoundError):
        stack.cal.get(e.id)


def test_validation_and_duplicates(stack):
    with pytest.raises(ValueError):
        ev(end_time=datetime(2026, 12, 1, 17))
    stack.cal.create(ev())
    with pytest.raises(DuplicateEventError):
        stack.cal.create(ev())
    with pytest.raises(NotFoundError):
        stack.cal.create(ev(title="Other", task_id="missing"))


def test_ics_export(stack, tmp_path):
    stack.cal.create(ev(location="Room 1"))
    out = tmp_path / "x.ics"
    data = stack.cal.export_ics(path=out)
    assert b"BEGIN:VEVENT" in data and b"SUMMARY:Study" in data and out.exists()
