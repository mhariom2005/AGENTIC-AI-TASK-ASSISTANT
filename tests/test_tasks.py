import pytest
from datetime import date

from core.exceptions import DuplicateTaskError, NotFoundError
from core.schemas import Priority, TaskCreate, TaskStatus, TaskUpdate


def test_crud_complete_and_filters(stack):
    s = stack.tasks
    t = s.create(TaskCreate(title="  Read  ", priority=Priority.HIGH, deadline=date(2026, 12, 1)))
    assert t.title == "Read" and t.deadline == date(2026, 12, 1)
    assert s.update(t.id, TaskUpdate(description="ch1")).description == "ch1"
    done = s.complete(t.id)
    assert done.status == TaskStatus.COMPLETED and done.completed_at
    assert s.update(t.id, TaskUpdate(status=TaskStatus.PENDING)).completed_at is None
    s.create(TaskCreate(title="Other"))
    assert len(s.list(priority=Priority.HIGH)) == 1 and len(s.search("other")) == 1
    s.delete(t.id)
    with pytest.raises(NotFoundError):
        s.get(t.id)


def test_duplicate_and_validation(stack):
    stack.tasks.create(TaskCreate(title="A", deadline=date(2026, 1, 1)))
    with pytest.raises(DuplicateTaskError):
        stack.tasks.create(TaskCreate(title="a", deadline=date(2026, 1, 1)))
    stack.tasks.create(TaskCreate(title="A", deadline=date(2026, 1, 2)))          # different deadline is fine
    with pytest.raises(ValueError):
        TaskCreate(title="   ")
