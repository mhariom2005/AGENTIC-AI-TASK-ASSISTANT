"""REAL end-to-end acceptance test (spec section 15). Needs Ollama + `ollama pull llama3.2:3b nomic-embed-text`.
Skipped automatically when Ollama or the models are unavailable.   Run: pytest -m integration -s"""
from pathlib import Path

import pytest

from core.agent import build_container
from core.config import Settings
from core.exceptions import AppError
from core.llm import OllamaClient
from core.schemas import PlanStatus

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def live(tmp_path):
    base = Settings.from_env()
    try:
        OllamaClient(base).ensure_ready()
    except AppError as exc:
        pytest.skip(f"Ollama not ready: {exc}")
    from dataclasses import replace
    s = replace(base, db_path=tmp_path / "i.db", chroma_dir=tmp_path / "c", documents_dir=tmp_path / "d",
                exports_dir=tmp_path / "e", llm_timeout_s=max(base.llm_timeout_s, 300))
    return build_container(s)


def test_acceptance_study_plan(live):
    c = live
    doc = c.documents.ingest(ROOT / "sample_data" / "syllabus.pdf", "syllabus.pdf")
    cid = c.conversations.create()
    plan = c.agent.handle_message(
        cid, "Analyze this syllabus, identify the topics, create a prioritized study plan, distribute the tasks "
             "across the next 14 days, and prepare calendar events.", uploaded_doc_ids=[doc["id"]])
    assert plan.status == PlanStatus.AWAITING_APPROVAL and plan.steps and c.tasks.list() == []
    report = c.agent.approve_and_execute(plan.plan_id)
    assert report.status in (PlanStatus.COMPLETED, PlanStatus.PARTIAL)
    assert len(c.tasks.list()) >= 3 and len(c.calendar.events.list(limit=1000)) >= 3
    assert len(c.logs.list(plan_id=plan.plan_id)) == len(plan.steps)
