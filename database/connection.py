"""SQLite connection management, transactions and migrations.

Responsibility: hand out safe connections (foreign keys ON, WAL, Row factory),
provide a `transaction()` context manager, and apply numbered .sql migrations.
A fresh connection is opened per transaction, which is safe under Streamlit's
multi-threaded reruns. ':memory:' is supported via one shared connection.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Union

from core.exceptions import DatabaseError

logger = logging.getLogger(__name__)
MIGRATIONS_DIR = Path(__file__).parent / "migrations"


class Database:
    def __init__(self, path: Union[str, Path]):
        self.path = str(path)
        self._memory = self.path == ":memory:"
        self._shared: sqlite3.Connection | None = None
        self._lock = threading.RLock()
        if not self._memory:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)

    def _open(self) -> sqlite3.Connection:
        if self._memory and self._shared is not None:
            return self._shared
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        if not self._memory:
            conn.execute("PRAGMA journal_mode = WAL")
        if self._memory:
            self._shared = conn
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """BEGIN IMMEDIATE ... COMMIT, or ROLLBACK on any exception."""
        with self._lock:
            conn = self._open()
            try:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                self._safe_rollback(conn)
                raise DatabaseError(f"Database error: {exc}") from exc
            except BaseException:
                self._safe_rollback(conn)
                raise
            finally:
                if not self._memory:
                    conn.close()

    @staticmethod
    def _safe_rollback(conn: sqlite3.Connection) -> None:
        try:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        except sqlite3.Error:  # pragma: no cover
            logger.exception("Rollback failed")

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        """Read-only helper (no explicit transaction)."""
        with self._lock:
            conn = self._open()
            try:
                yield conn
            except sqlite3.Error as exc:
                raise DatabaseError(f"Database error: {exc}") from exc
            finally:
                if not self._memory:
                    conn.close()

    def close(self) -> None:
        if self._shared is not None:
            self._shared.close()
            self._shared = None

    # ---- migrations -------------------------------------------------------
    def migrate(self) -> list[str]:
        """Apply unapplied migrations in filename order. Returns applied names."""
        applied: list[str] = []
        with self.transaction() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations "
                "(name TEXT PRIMARY KEY, applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
            )
            done = {r["name"] for r in conn.execute("SELECT name FROM schema_migrations")}
        for sql_file in sorted(MIGRATIONS_DIR.glob("*.sql")):
            if sql_file.name in done:
                continue
            script = sql_file.read_text(encoding="utf-8")
            with self.transaction() as conn:
                # executescript() would COMMIT implicitly, so split statements manually.
                for stmt in _split_sql(script):
                    conn.execute(stmt)
                conn.execute("INSERT INTO schema_migrations(name) VALUES (?)", (sql_file.name,))
            applied.append(sql_file.name)
            logger.info("Applied migration %s", sql_file.name)
        return applied


def _split_sql(script: str) -> list[str]:
    """Split a script on ';' using sqlite3.complete_statement (handles strings/triggers)."""
    statements, buf = [], ""
    for line in script.splitlines():
        if line.strip().startswith("--") and not buf:
            continue
        buf += line + "\n"
        if sqlite3.complete_statement(buf):
            if buf.strip():
                statements.append(buf.strip())
            buf = ""
    if buf.strip():
        statements.append(buf.strip())
    return statements
