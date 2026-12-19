"""Persistence-layer tests. stdlib only (unittest style, also collected by pytest)."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from core.exceptions import DatabaseError, NotFoundError
from database.connection import Database
from database.repositories import (DocumentRepository, EventRepository, FeedbackRepository, PlanRepository,
                                   TaskRepository, ToolLogRepository, ConversationRepository)


def make_db(tmp: str) -> Database:
    db = Database(Path(tmp) / "t.db")
    db.migrate()
    return db


def plan_dict(pid="p1", status="awaiting_approval"):
    return {"plan_id": pid, "user_request": "do it", "intent": "create_tasks", "status": status}


class TestDatabase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db = make_db(self._tmp.name)
        self.tasks = TaskRepository(self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def test_migrate_is_idempotent(self):
        self.assertEqual(self.db.migrate(), [])

    def test_task_crud_and_persistence(self):
        t = self.tasks.create({"title": "Read ch1", "priority": "high", "deadline": "2026-12-01"})
        reopened = TaskRepository(Database(Path(self._tmp.name) / "t.db"))
        self.assertEqual(reopened.get(t["id"])["title"], "Read ch1")
        upd = self.tasks.update(t["id"], {"status": "completed"})
        self.assertEqual(upd["status"], "completed")
        self.tasks.delete(t["id"])
        with self.assertRaises(NotFoundError):
            self.tasks.get(t["id"])

    def test_constraints_reject_bad_values(self):
        with self.assertRaises(DatabaseError):
            self.tasks.create({"title": "x", "priority": "nope"})
        with self.assertRaises(DatabaseError):
            self.tasks.create({"title": "   "})

    def test_update_rejects_unknown_field(self):
        t = self.tasks.create({"title": "a"})
        with self.assertRaises(ValueError):
            self.tasks.update(t["id"], {"id": "hijack"})

    def test_filter_sort_search(self):
        self.tasks.create({"title": "Alpha", "priority": "low", "deadline": "2026-12-03"})
        self.tasks.create({"title": "Beta", "priority": "urgent", "deadline": "2026-12-01", "description": "50% done_"})
        self.tasks.create({"title": "Gamma", "priority": "high"})
        self.assertEqual([t["title"] for t in self.tasks.list(order_by="deadline")], ["Beta", "Alpha", "Gamma"])
        self.assertEqual([t["title"] for t in self.tasks.list(order_by="priority")], ["Beta", "Gamma", "Alpha"])
        self.assertEqual(len(self.tasks.list(priority="high")), 1)
        self.assertEqual(len(self.tasks.list(due_before="2026-12-02")), 1)
        self.assertEqual(len(self.tasks.list(search="50%")), 1)       # LIKE wildcard escaped
        self.assertEqual(len(self.tasks.list(search="zzz")), 0)
        with self.assertRaises(ValueError):
            self.tasks.list(order_by="title; DROP TABLE tasks")

    def test_find_duplicate(self):
        self.tasks.create({"title": "Study Unit 1", "deadline": "2026-12-01"})
        self.assertIsNotNone(self.tasks.find_duplicate("  study unit 1 ", "2026-12-01"))
        self.assertIsNone(self.tasks.find_duplicate("Study Unit 1", "2026-12-02"))

    def test_events_and_task_link(self):
        t = self.tasks.create({"title": "T"})
        ev = EventRepository(self.db)
        e = ev.create({"title": "Study", "start_time": "2026-12-01T10:00:00", "end_time": "2026-12-01T11:00:00",
                       "task_id": t["id"]})
        self.assertEqual(len(ev.list(task_id=t["id"])), 1)
        with self.assertRaises(DatabaseError):  # end <= start
            ev.create({"title": "bad", "start_time": "2026-12-01T10:00:00", "end_time": "2026-12-01T09:00:00"})
        with self.assertRaises(DatabaseError):  # FK to missing task
            ev.create({"title": "x", "start_time": "2026-12-01T10:00:00", "end_time": "2026-12-01T11:00:00",
                       "task_id": "missing"})
        self.tasks.delete(t["id"])               # ON DELETE SET NULL
        self.assertIsNone(ev.get(e["id"])["task_id"])

    def test_plan_roundtrip_and_atomic_transition(self):
        plans = PlanRepository(self.db)
        steps = [{"step_id": "s1", "description": "d", "tool": "create_task", "parameters": {"title": "x"}},
                 {"step_id": "s2", "description": "e", "tool": "create_calendar_event", "depends_on": ["s1"]}]
        plans.save_plan(plan_dict(), steps)
        got = plans.get_steps("p1")
        self.assertEqual([s["step_id"] for s in got], ["s1", "s2"])
        self.assertEqual(got[1]["depends_on"], ["s1"])
        self.assertTrue(plans.transition("p1", "awaiting_approval", "approved", approval_status="approved"))
        self.assertFalse(plans.transition("p1", "awaiting_approval", "approved"))   # lost the race
        self.assertTrue(plans.transition("p1", "approved", "executing"))
        self.assertFalse(plans.transition("p1", "approved", "executing"))           # no double execution

    def test_save_plan_is_atomic(self):
        plans = PlanRepository(self.db)
        dup = [{"step_id": "s1", "description": "d", "tool": "t"}, {"step_id": "s1", "description": "d", "tool": "t"}]
        with self.assertRaises(DatabaseError):
            plans.save_plan(plan_dict("p2"), dup)
        with self.assertRaises(NotFoundError):
            plans.get_plan("p2")          # rolled back, no orphan plan row

    def test_tool_log_success_failure_stats(self):
        PlanRepository(self.db).save_plan(plan_dict(), [])
        logs = ToolLogRepository(self.db)
        a = logs.start("p1", "s1", "create_task", {"title": "x"})
        logs.finish(a, "success", "ok")
        b = logs.start("p1", "s2", "create_task", {})
        logs.finish(b, "failed", error="boom")
        logs.record_skipped("p1", "s3", "create_calendar_event", "dependency failed")
        rows = logs.list("p1")
        self.assertEqual([r["status"] for r in rows], ["success", "failed", "skipped"])
        self.assertIsNotNone(rows[0]["duration_ms"])
        self.assertEqual(rows[1]["error"], "boom")
        s = logs.stats()
        self.assertEqual((s["total"], s["success"], s["failed"]), (2, 1, 1))
        self.assertEqual(s["success_rate"], 0.5)

    def test_documents_unique_hash_and_feedback_conversations(self):
        docs = DocumentRepository(self.db)
        docs.add("a.pdf", "h1", None, 3)
        with self.assertRaises(DatabaseError):
            docs.add("b.pdf", "h1", None, 1)
        self.assertEqual(docs.get_by_hash("h1")["filename"], "a.pdf")
        PlanRepository(self.db).save_plan(plan_dict(), [])
        fb = FeedbackRepository(self.db)
        fb.add("p1", 4); fb.add("p1", 5, "good")
        self.assertEqual(fb.average_rating(), 4.5)
        with self.assertRaises(DatabaseError):
            fb.add("p1", 9)
        conv = ConversationRepository(self.db)
        cid = conv.create()
        conv.add_message(cid, "user", "hi"); conv.add_message(cid, "assistant", "hello")
        self.assertEqual([m["role"] for m in conv.messages(cid)], ["user", "assistant"])


if __name__ == "__main__":
    unittest.main()
