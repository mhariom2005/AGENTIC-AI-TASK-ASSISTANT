"""Repositories: the only place SQL is written. They accept/return plain dicts.

Services convert dicts <-> Pydantic models, so this layer has no Pydantic
dependency. Every write runs inside Database.transaction().
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from typing import Any, Optional

from core.exceptions import NotFoundError
from database.connection import Database
from database.models import utcnow_iso

_PRIORITY_RANK = "CASE priority WHEN 'urgent' THEN 0 WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END"


def _d(row: Optional[sqlite3.Row]) -> Optional[dict[str, Any]]:
    return dict(row) if row is not None else None


def _like(term: str) -> str:
    esc = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{esc}%"


class _Base:
    def __init__(self, db: Database):
        self.db = db


# --------------------------------------------------------------------------- tasks
class TaskRepository(_Base):
    SORTABLE = {"created_at", "updated_at", "deadline", "title", "status", "priority"}
    UPDATABLE = {"title", "description", "priority", "status", "deadline", "source_document_id", "completed_at"}

    def create(self, data: dict[str, Any]) -> dict[str, Any]:
        now = utcnow_iso()
        row = {
            "id": data.get("id") or str(uuid.uuid4()),
            "title": data["title"], "description": data.get("description", ""),
            "priority": data.get("priority", "medium"), "status": data.get("status", "pending"),
            "deadline": data.get("deadline"), "source_document_id": data.get("source_document_id"),
            "plan_id": data.get("plan_id"), "created_at": now, "updated_at": now,
            "completed_at": None,
        }
        with self.db.transaction() as c:
            c.execute(
                "INSERT INTO tasks(id,title,description,priority,status,deadline,source_document_id,"
                "plan_id,created_at,updated_at,completed_at) VALUES "
                "(:id,:title,:description,:priority,:status,:deadline,:source_document_id,"
                ":plan_id,:created_at,:updated_at,:completed_at)", row)
        return row

    def get(self, task_id: str) -> dict[str, Any]:
        with self.db.read() as c:
            row = _d(c.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone())
        if row is None:
            raise NotFoundError(f"Task {task_id} not found")
        return row

    def update(self, task_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        bad = set(fields) - self.UPDATABLE
        if bad:
            raise ValueError(f"Fields not updatable: {sorted(bad)}")
        if not fields:
            return self.get(task_id)
        sets = ", ".join(f"{k}=:{k}" for k in fields)
        params = {**fields, "id": task_id, "updated_at": utcnow_iso()}
        with self.db.transaction() as c:
            cur = c.execute(f"UPDATE tasks SET {sets}, updated_at=:updated_at WHERE id=:id", params)
            if cur.rowcount == 0:
                raise NotFoundError(f"Task {task_id} not found")
        return self.get(task_id)

    def delete(self, task_id: str) -> None:
        with self.db.transaction() as c:
            if c.execute("DELETE FROM tasks WHERE id=?", (task_id,)).rowcount == 0:
                raise NotFoundError(f"Task {task_id} not found")

    def list(self, status: Optional[str] = None, priority: Optional[str] = None,
             due_before: Optional[str] = None, due_after: Optional[str] = None,
             search: Optional[str] = None, source_document_id: Optional[str] = None,
             order_by: str = "deadline", descending: bool = False,
             limit: int = 500) -> list[dict[str, Any]]:
        if order_by not in self.SORTABLE:
            raise ValueError(f"order_by must be one of {sorted(self.SORTABLE)}")
        where, p = ["1=1"], {}
        for col, val, op in (("status", status, "="), ("priority", priority, "="),
                             ("source_document_id", source_document_id, "="),
                             ("deadline", due_before, "<="), ("deadline", due_after, ">=")):
            if val is not None:
                key = f"{col}_{len(p)}"
                where.append(f"{col} {op} :{key}")
                p[key] = val
        if search:
            where.append("(title LIKE :s ESCAPE '\\' OR description LIKE :s ESCAPE '\\')")
            p["s"] = _like(search)
        direction = "DESC" if descending else "ASC"
        if order_by == "priority":
            order = f"{_PRIORITY_RANK} {direction}"
        elif order_by == "deadline":  # NULL deadlines always last
            order = f"deadline IS NULL, deadline {direction}"
        else:
            order = f"{order_by} {direction}"
        sql = f"SELECT * FROM tasks WHERE {' AND '.join(where)} ORDER BY {order}, created_at ASC LIMIT :lim"
        p["lim"] = limit
        with self.db.read() as c:
            return [dict(r) for r in c.execute(sql, p).fetchall()]

    def find_duplicate(self, title: str, deadline: Optional[str]) -> Optional[dict[str, Any]]:
        """Open (non-cancelled) task with same case-insensitive title and same deadline."""
        with self.db.read() as c:
            row = c.execute(
                "SELECT * FROM tasks WHERE lower(trim(title))=lower(trim(?)) AND "
                "COALESCE(deadline,'')=COALESCE(?, '') AND status != 'cancelled' LIMIT 1",
                (title, deadline)).fetchone()
        return _d(row)


# ----------------------------------------------------------------------- events
class EventRepository(_Base):
    UPDATABLE = {"title", "description", "start_time", "end_time", "location", "task_id"}

    def create(self, data: dict[str, Any]) -> dict[str, Any]:
        now = utcnow_iso()
        row = {"id": data.get("id") or str(uuid.uuid4()), "title": data["title"],
               "description": data.get("description", ""), "start_time": data["start_time"],
               "end_time": data["end_time"], "location": data.get("location", ""),
               "task_id": data.get("task_id"), "plan_id": data.get("plan_id"),
               "created_at": now, "updated_at": now}
        with self.db.transaction() as c:
            c.execute("INSERT INTO calendar_events(id,title,description,start_time,end_time,location,"
                      "task_id,plan_id,created_at,updated_at) VALUES (:id,:title,:description,:start_time,"
                      ":end_time,:location,:task_id,:plan_id,:created_at,:updated_at)", row)
        return row

    def get(self, event_id: str) -> dict[str, Any]:
        with self.db.read() as c:
            row = _d(c.execute("SELECT * FROM calendar_events WHERE id=?", (event_id,)).fetchone())
        if row is None:
            raise NotFoundError(f"Event {event_id} not found")
        return row

    def update(self, event_id: str, fields: dict[str, Any]) -> dict[str, Any]:
        bad = set(fields) - self.UPDATABLE
        if bad:
            raise ValueError(f"Fields not updatable: {sorted(bad)}")
        if not fields:
            return self.get(event_id)
        sets = ", ".join(f"{k}=:{k}" for k in fields)
        with self.db.transaction() as c:
            cur = c.execute(f"UPDATE calendar_events SET {sets}, updated_at=:updated_at WHERE id=:id",
                            {**fields, "id": event_id, "updated_at": utcnow_iso()})
            if cur.rowcount == 0:
                raise NotFoundError(f"Event {event_id} not found")
        return self.get(event_id)

    def delete(self, event_id: str) -> None:
        with self.db.transaction() as c:
            if c.execute("DELETE FROM calendar_events WHERE id=?", (event_id,)).rowcount == 0:
                raise NotFoundError(f"Event {event_id} not found")

    def list(self, start_from: Optional[str] = None, start_to: Optional[str] = None,
             task_id: Optional[str] = None, limit: int = 500) -> list[dict[str, Any]]:
        where, p = ["1=1"], {"lim": limit}
        if start_from:
            where.append("start_time >= :a"); p["a"] = start_from
        if start_to:
            where.append("start_time <= :b"); p["b"] = start_to
        if task_id:
            where.append("task_id = :t"); p["t"] = task_id
        with self.db.read() as c:
            rows = c.execute(f"SELECT * FROM calendar_events WHERE {' AND '.join(where)} "
                             "ORDER BY start_time ASC LIMIT :lim", p).fetchall()
        return [dict(r) for r in rows]

    def find_duplicate(self, title: str, start_time: str) -> Optional[dict[str, Any]]:
        with self.db.read() as c:
            row = c.execute("SELECT * FROM calendar_events WHERE lower(trim(title))=lower(trim(?)) "
                            "AND start_time=? LIMIT 1", (title, start_time)).fetchone()
        return _d(row)


# ------------------------------------------------------------------------ plans
class PlanRepository(_Base):
    def save_plan(self, plan: dict[str, Any], steps: list[dict[str, Any]]) -> None:
        """Insert plan + steps atomically. `plan` keys follow execution_plans columns."""
        now = utcnow_iso()
        with self.db.transaction() as c:
            c.execute(
                "INSERT INTO execution_plans(plan_id,conversation_id,user_request,intent,rationale,status,"
                "approval_status,clarification_questions,created_at,updated_at) VALUES "
                "(?,?,?,?,?,?,?,?,?,?)",
                (plan["plan_id"], plan.get("conversation_id"), plan["user_request"], plan["intent"],
                 plan.get("rationale", ""), plan["status"], plan.get("approval_status", "pending"),
                 json.dumps(plan.get("clarification_questions", [])), now, now))
            for i, s in enumerate(steps):
                c.execute(
                    "INSERT INTO execution_steps(plan_id,step_id,position,description,tool,parameters,"
                    "depends_on,priority,expected_output,rationale,status) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (plan["plan_id"], s["step_id"], i, s["description"], s["tool"],
                     json.dumps(s.get("parameters", {}), default=str), json.dumps(s.get("depends_on", [])),
                     s.get("priority", "medium"), s.get("expected_output", ""), s.get("rationale", ""),
                     s.get("status", "pending")))

    def get_plan(self, plan_id: str) -> dict[str, Any]:
        with self.db.read() as c:
            row = _d(c.execute("SELECT * FROM execution_plans WHERE plan_id=?", (plan_id,)).fetchone())
        if row is None:
            raise NotFoundError(f"Plan {plan_id} not found")
        row["clarification_questions"] = json.loads(row["clarification_questions"] or "[]")
        return row

    def get_steps(self, plan_id: str) -> list[dict[str, Any]]:
        with self.db.read() as c:
            rows = c.execute("SELECT * FROM execution_steps WHERE plan_id=? ORDER BY position", (plan_id,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["parameters"] = json.loads(d["parameters"])
            d["depends_on"] = json.loads(d["depends_on"])
            out.append(d)
        return out

    def list_plans(self, status: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
        sql, p = "SELECT * FROM execution_plans", []
        if status:
            sql += " WHERE status=?"; p.append(status)
        sql += " ORDER BY created_at DESC LIMIT ?"; p.append(limit)
        with self.db.read() as c:
            return [dict(r) for r in c.execute(sql, p).fetchall()]

    def transition(self, plan_id: str, expected: str, new: str, **extra: Any) -> bool:
        """Atomic compare-and-set on status. Returns False if the plan was not in `expected`.

        This is the duplicate-execution guard: two concurrent executions race on
        approved -> executing and exactly one wins.
        """
        allowed = {"approval_status", "approved_at", "executed_at", "summary"}
        if set(extra) - allowed:
            raise ValueError(f"Unsupported fields: {sorted(set(extra) - allowed)}")
        sets = ["status=:new", "updated_at=:now"] + [f"{k}=:{k}" for k in extra]
        with self.db.transaction() as c:
            cur = c.execute(f"UPDATE execution_plans SET {', '.join(sets)} WHERE plan_id=:id AND status=:exp",
                            {"new": new, "now": utcnow_iso(), "id": plan_id, "exp": expected, **extra})
            return cur.rowcount == 1

    def set_step_status(self, plan_id: str, step_id: str, status: str) -> None:
        with self.db.transaction() as c:
            c.execute("UPDATE execution_steps SET status=? WHERE plan_id=? AND step_id=?", (status, plan_id, step_id))


# --------------------------------------------------------------- tool exec logs
class ToolLogRepository(_Base):
    def start(self, plan_id: Optional[str], step_id: Optional[str], tool_name: str, params: dict[str, Any]) -> str:
        eid = str(uuid.uuid4())
        with self.db.transaction() as c:
            c.execute("INSERT INTO tool_executions(execution_id,plan_id,step_id,tool_name,input_json,status,started_at)"
                      " VALUES (?,?,?,?,?, 'running', ?)",
                      (eid, plan_id, step_id, tool_name, json.dumps(params, default=str), utcnow_iso()))
        return eid

    def finish(self, execution_id: str, status: str, output_summary: str = "", error: Optional[str] = None) -> None:
        """status: success | failed | skipped. Duration is computed from started_at."""
        from datetime import datetime
        end = utcnow_iso()
        with self.db.transaction() as c:
            row = c.execute("SELECT started_at FROM tool_executions WHERE execution_id=?", (execution_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"Execution {execution_id} not found")
            ms = int((datetime.fromisoformat(end) - datetime.fromisoformat(row["started_at"])).total_seconds() * 1000)
            c.execute("UPDATE tool_executions SET status=?, ended_at=?, duration_ms=?, output_summary=?, error=? "
                      "WHERE execution_id=?", (status, end, ms, output_summary, error, execution_id))

    def record_skipped(self, plan_id: str, step_id: str, tool_name: str, reason: str) -> str:
        eid = self.start(plan_id, step_id, tool_name, {})
        self.finish(eid, "skipped", error=reason)
        return eid

    def list(self, plan_id: Optional[str] = None, status: Optional[str] = None, limit: int = 500) -> list[dict[str, Any]]:
        where, p = ["1=1"], []
        if plan_id:
            where.append("plan_id=?"); p.append(plan_id)
        if status:
            where.append("status=?"); p.append(status)
        p.append(limit)
        with self.db.read() as c:
            rows = c.execute(f"SELECT * FROM tool_executions WHERE {' AND '.join(where)} "
                             "ORDER BY started_at ASC LIMIT ?", p).fetchall()
        out = []
        for r in rows:
            d = dict(r); d["input_json"] = json.loads(d["input_json"]); out.append(d)
        return out

    def stats(self) -> dict[str, Any]:
        with self.db.read() as c:
            r = c.execute("SELECT COUNT(*) n, SUM(status='success') ok, SUM(status='failed') bad, "
                          "AVG(duration_ms) avg_ms FROM tool_executions WHERE status IN ('success','failed')").fetchone()
        n = r["n"] or 0
        return {"total": n, "success": r["ok"] or 0, "failed": r["bad"] or 0,
                "success_rate": (r["ok"] or 0) / n if n else None, "avg_duration_ms": r["avg_ms"]}


# -------------------------------------------------------------------- documents
class DocumentRepository(_Base):
    def add(self, filename: str, file_hash: str, stored_path: Optional[str], page_count: int,
            chunk_count: int = 0, doc_id: Optional[str] = None) -> dict[str, Any]:
        row = {"id": doc_id or str(uuid.uuid4()), "filename": filename, "file_hash": file_hash,
               "stored_path": stored_path, "page_count": page_count, "chunk_count": chunk_count,
               "status": "ingested", "error": None, "uploaded_at": utcnow_iso()}
        with self.db.transaction() as c:
            c.execute("INSERT INTO documents(id,filename,file_hash,stored_path,page_count,chunk_count,status,error,"
                      "uploaded_at) VALUES (:id,:filename,:file_hash,:stored_path,:page_count,:chunk_count,"
                      ":status,:error,:uploaded_at)", row)
        return row

    def get(self, doc_id: str) -> dict[str, Any]:
        with self.db.read() as c:
            row = _d(c.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone())
        if row is None:
            raise NotFoundError(f"Document {doc_id} not found")
        return row

    def get_by_hash(self, file_hash: str) -> Optional[dict[str, Any]]:
        with self.db.read() as c:
            return _d(c.execute("SELECT * FROM documents WHERE file_hash=?", (file_hash,)).fetchone())

    def list(self) -> list[dict[str, Any]]:
        with self.db.read() as c:
            return [dict(r) for r in c.execute("SELECT * FROM documents WHERE status!='removed' "
                                               "ORDER BY uploaded_at DESC").fetchall()]

    def set_chunk_count(self, doc_id: str, n: int) -> None:
        with self.db.transaction() as c:
            c.execute("UPDATE documents SET chunk_count=? WHERE id=?", (n, doc_id))

    def delete(self, doc_id: str) -> None:
        with self.db.transaction() as c:
            if c.execute("DELETE FROM documents WHERE id=?", (doc_id,)).rowcount == 0:
                raise NotFoundError(f"Document {doc_id} not found")


# ---------------------------------------------------- conversations & feedback
class ConversationRepository(_Base):
    def create(self, title: str = "New conversation") -> str:
        cid = str(uuid.uuid4())
        with self.db.transaction() as c:
            c.execute("INSERT INTO conversations(id,title,created_at) VALUES (?,?,?)", (cid, title, utcnow_iso()))
        return cid

    def add_message(self, conversation_id: str, role: str, content: str, plan_id: Optional[str] = None) -> int:
        with self.db.transaction() as c:
            cur = c.execute("INSERT INTO messages(conversation_id,role,content,plan_id,created_at) VALUES (?,?,?,?,?)",
                            (conversation_id, role, content, plan_id, utcnow_iso()))
            return int(cur.lastrowid)

    def messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self.db.read() as c:
            return [dict(r) for r in c.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY id",
                                               (conversation_id,)).fetchall()]

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.read() as c:
            return [dict(r) for r in c.execute("SELECT * FROM conversations ORDER BY created_at DESC LIMIT ?",
                                               (limit,)).fetchall()]


class FeedbackRepository(_Base):
    def add(self, plan_id: str, rating: int, comment: str = "") -> int:
        with self.db.transaction() as c:
            cur = c.execute("INSERT INTO feedback(plan_id,rating,comment,created_at) VALUES (?,?,?,?)",
                            (plan_id, rating, comment, utcnow_iso()))
            return int(cur.lastrowid)

    def list(self, plan_id: Optional[str] = None) -> list[dict[str, Any]]:
        with self.db.read() as c:
            if plan_id:
                rows = c.execute("SELECT * FROM feedback WHERE plan_id=? ORDER BY id", (plan_id,)).fetchall()
            else:
                rows = c.execute("SELECT * FROM feedback ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def average_rating(self) -> Optional[float]:
        with self.db.read() as c:
            return c.execute("SELECT AVG(rating) a FROM feedback").fetchone()["a"]
