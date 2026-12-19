"""Shared pytest fixtures. All use temp files and fake LLMs: no Ollama needed."""
import json
import pytest

from core.config import Settings
from database.connection import Database
from database.repositories import EventRepository, PlanRepository, TaskRepository, ToolLogRepository
from services.calendar_service import CalendarService
from services.execution_service import ExecutionService
from services.task_service import TaskService
from tools.base import ToolRegistry
from tools.calendar_manager import calendar_tools
from tools.task_manager import task_tools


@pytest.fixture
def settings(tmp_path):
    return Settings.from_env(env={"DB_PATH": str(tmp_path / "t.db"), "DOCUMENTS_DIR": str(tmp_path / "docs"),
                                  "EXPORTS_DIR": str(tmp_path / "exp"), "CHROMA_DIR": str(tmp_path / "chroma"),
                                  "LLM_MAX_RETRIES": "1"}, dotenv=tmp_path / "none.env")


@pytest.fixture
def db(settings):
    d = Database(settings.db_path)
    d.migrate()
    return d


@pytest.fixture
def stack(db, settings):
    settings.ensure_dirs()
    tasks_repo, ev_repo = TaskRepository(db), EventRepository(db)
    task_svc = TaskService(tasks_repo)
    cal_svc = CalendarService(ev_repo, tasks_repo)
    registry = ToolRegistry()
    for t in task_tools(task_svc) + calendar_tools(cal_svc, settings.exports_dir):
        registry.register(t)
    execsvc = ExecutionService(PlanRepository(db), ToolLogRepository(db), registry)
    return type("Stack", (), dict(db=db, tasks=task_svc, cal=cal_svc, registry=registry, exec=execsvc,
                                  logs=ToolLogRepository(db), settings=settings))


class FakeLLM:
    """Returns canned JSON replies in order; records prompts."""
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def generate_structured(self, prompt, schema, system=None):
        from core.exceptions import InvalidModelResponseError
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return schema.model_validate(json.loads(reply) if isinstance(reply, str) else reply)


# ---------------------------------------------------------------- RAG fixtures
import hashlib
import math
import re as _re
from pathlib import Path as _Path


class FakeEmbedder:
    """Deterministic hashed bag-of-words embedder: texts sharing words get high cosine similarity."""
    def __init__(self, dim: int = 128, fail: bool = False):
        self.dim, self.fail, self.calls = dim, fail, 0

    def embed(self, texts):
        self.calls += 1
        if self.fail:
            from core.exceptions import LLMConnectionError
            raise LLMConnectionError("embedder down")
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in _re.findall(r"[a-z0-9]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


@pytest.fixture
def store():
    import chromadb, uuid
    from rag.vector_store import VectorStore
    client = chromadb.EphemeralClient()
    s = VectorStore(client=client)
    s.client.delete_collection("documents")                 # EphemeralClient shares state in-process: start clean
    return VectorStore(client=client)


@pytest.fixture
def make_pdf(tmp_path):
    from reportlab.pdfgen import canvas
    def _make(name="doc.pdf", pages=(("Hello world",),)):
        p = tmp_path / name
        c = canvas.Canvas(str(p))
        for lines in pages:
            y = 800
            for line in lines:
                c.drawString(50, y, line); y -= 16
            c.showPage()
        c.save()
        return p
    return _make


@pytest.fixture
def syllabus_pdf(tmp_path):
    import sys
    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
    from scripts.make_sample_syllabus import main
    p = tmp_path / "syllabus.pdf"
    main(p)
    return p
