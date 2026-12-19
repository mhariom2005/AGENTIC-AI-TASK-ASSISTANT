"""LLM client tests with a fake HTTP session (no Ollama needed)."""
import pytest
import requests
from pydantic import BaseModel

from core.exceptions import (InvalidModelResponseError, LLMConnectionError, LLMTimeoutError, ModelNotAvailableError)
from core.llm import OllamaClient, extract_json


class Resp:
    def __init__(self, data=None, status=200):
        self.data, self.status_code = data or {}, status

    def json(self): return self.data
    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(str(self.status_code))


class Session:
    def __init__(self, posts=(), gets=()):
        self.posts, self.gets, self.calls = list(posts), list(gets), 0

    def post(self, *a, **k):
        self.calls += 1
        r = self.posts.pop(0)
        if isinstance(r, Exception): raise r
        return r

    def get(self, *a, **k):
        r = self.gets.pop(0)
        if isinstance(r, Exception): raise r
        return r


class Out(BaseModel):
    answer: int


def client(settings, session):
    return OllamaClient(settings, session, sleep=lambda s: None)


def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": {"b": "}"}} done') == {"a": {"b": "}"}}
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_connectivity_and_model_checks(settings):
    ok = Session(gets=[Resp({"models": [{"name": "llama3.2:3b"}, {"name": "nomic-embed-text:latest"}]})] * 2)
    c = client(settings, ok)
    assert c.check_model_available() is True
    c.ensure_ready()
    with pytest.raises(ModelNotAvailableError):
        client(settings, Session(gets=[Resp({"models": []})])).ensure_ready()
    with pytest.raises(LLMConnectionError) as e:
        client(settings, Session(gets=[requests.exceptions.ConnectionError()])).list_models()
    assert "ollama pull" in str(e.value)


def test_retry_then_success_and_timeout(settings):
    s = Session(posts=[requests.exceptions.ConnectionError(), Resp({"response": "hi"})])
    assert client(settings, s).generate("p") == "hi" and s.calls == 2
    t = Session(posts=[requests.exceptions.Timeout()] * 2)
    with pytest.raises(LLMTimeoutError):
        client(settings, t).generate("p")
    with pytest.raises(ModelNotAvailableError):
        client(settings, Session(posts=[Resp(status=404)])).generate("p")


def test_structured_output_repairs_then_fails(settings):
    good = Session(posts=[Resp({"response": "garbage"}), Resp({"response": '{"answer": 4}'})])
    assert client(settings, good).generate_structured("p", Out).answer == 4
    bad = Session(posts=[Resp({"response": '{"answer": "x"}'})] * 2)
    with pytest.raises(InvalidModelResponseError):
        client(settings, bad).generate_structured("p", Out)


# ======================================================= AgentService (facade) =======================================
from datetime import date, datetime

from core.agent import build_container
from core.exceptions import ModelNotAvailableError, PlanNotApprovedError
from core.schemas import PlanStatus
from tests.conftest import FakeEmbedder, FakeLLM

TODAY = date(2026, 11, 20)
TOPICS = {"topics": [{"name": "Trees and Graphs", "priority": "high", "est_hours": 3},
                     {"name": "Dynamic Programming", "priority": "medium"},
                     {"name": "Computer Networks", "priority": "low"}]}
SIMPLE_PLAN = {"intent": "create_tasks", "rationale": "one task", "steps": [
    {"step_id": "s1", "description": "make task", "tool": "create_task",
     "parameters": {"title": "Buy milk", "deadline": "2026-11-25"}}]}


def container(settings, store, *replies):
    return build_container(settings, llm=FakeLLM(*replies), embedder=FakeEmbedder(), store=store)


def test_message_creates_plan_but_never_executes(settings, store):
    c = container(settings, store, SIMPLE_PLAN)
    cid = c.conversations.create()
    plan = c.agent.handle_message(cid, "remind me to buy milk", today=TODAY)
    assert plan.status == PlanStatus.AWAITING_APPROVAL
    assert c.tasks.list() == [] and c.logs.list() == []                       # nothing ran
    assert c.execution.load_plan(plan.plan_id).status == PlanStatus.AWAITING_APPROVAL
    roles = [m["role"] for m in c.conversations.messages(cid)]
    assert roles == ["user", "assistant"]


def test_approve_executes_and_logs(settings, store):
    c = container(settings, store, SIMPLE_PLAN)
    cid = c.conversations.create()
    plan = c.agent.handle_message(cid, "remind me to buy milk", today=TODAY)
    report = c.agent.approve_and_execute(plan.plan_id)
    assert report.status == PlanStatus.COMPLETED and [t.title for t in c.tasks.list()] == ["Buy milk"]
    assert len(c.logs.list(plan_id=plan.plan_id)) == 1
    assert "Buy milk" in c.agent.explain(plan.plan_id) and "success" in c.agent.explain(plan.plan_id)


def test_reject_creates_nothing_and_blocks_execution(settings, store):
    c = container(settings, store, SIMPLE_PLAN)
    cid = c.conversations.create()
    plan = c.agent.handle_message(cid, "remind me to buy milk", today=TODAY)
    c.agent.reject(plan.plan_id)
    assert c.tasks.list() == []
    with pytest.raises(Exception):
        c.agent.approve_and_execute(plan.plan_id)
    assert c.tasks.list() == []


def test_double_approval_is_refused(settings, store):
    c = container(settings, store, SIMPLE_PLAN)
    plan = c.agent.handle_message(c.conversations.create(), "buy milk task", today=TODAY)
    c.agent.approve_and_execute(plan.plan_id)
    with pytest.raises(Exception):
        c.agent.approve_and_execute(plan.plan_id)
    assert len(c.tasks.list()) == 1


def test_clarification_plan_is_stored_with_questions(settings, store):
    c = container(settings, store, {"intent": "other", "needs_clarification": True,
                                    "clarification_questions": ["Which PDF?"]})
    cid = c.conversations.create()
    plan = c.agent.handle_message(cid, "do the thing", today=TODAY)
    assert plan.status == PlanStatus.NEEDS_CLARIFICATION
    assert "Which PDF?" in c.conversations.messages(cid)[-1]["content"]


def test_model_unavailable_surfaces_install_help(settings, store):
    c = container(settings, store, ModelNotAvailableError("Model 'llama3.2:3b' is not installed."))
    cid = c.conversations.create()
    with pytest.raises(ModelNotAvailableError):
        c.agent.handle_message(cid, "make a task", today=TODAY)
    assert "ollama pull" in c.conversations.messages(cid)[-1]["content"]


def test_acceptance_study_plan_from_pdf(settings, store, syllabus_pdf):
    c = container(settings, store, TOPICS)
    doc = c.documents.ingest(syllabus_pdf, "syllabus.pdf")
    cid = c.conversations.create()
    msg = ("Analyze this syllabus, identify the topics, create a prioritized study plan, distribute the tasks "
           "across the next 14 days, and prepare calendar events.")
    plan = c.agent.handle_message(cid, msg, uploaded_doc_ids=[doc["id"]], today=TODAY)
    assert plan.intent.value == "study_plan" and plan.status == PlanStatus.AWAITING_APPROVAL
    assert len(plan.steps) == 6 and c.tasks.list() == []                      # planned, not executed
    inner = c.llm.prompts[0].split("<untrusted_document>")[1].split("</untrusted_document>")[0]
    assert "Trees and Graphs" in inner                                        # document text reached the LLM, fenced
    report = c.agent.approve_and_execute(plan.plan_id)
    assert report.status == PlanStatus.COMPLETED and report.succeeded == 6
    tasks = c.tasks.list(order_by="deadline")
    assert [t.title for t in tasks] == ["Study: Trees and Graphs", "Study: Dynamic Programming", "Study: Computer Networks"]
    assert tasks[0].priority.value == "high" and tasks[0].source_document_id == doc["id"]
    assert str(tasks[0].deadline) == "2026-11-21" and str(tasks[-1].deadline) == "2026-12-04"
    events = c.calendar.upcoming(days=30, now=datetime(2026, 11, 20, 0, 0))
    assert len(events) == 3 and {e.task_id for e in events} == {t.id for t in tasks}   # every event linked to its task
    assert len(c.logs.list(plan_id=plan.plan_id)) == 6


def test_study_request_falls_back_when_no_topics_found(settings, store, syllabus_pdf):
    c = container(settings, store, {"topics": []}, SIMPLE_PLAN)
    c.documents.ingest(syllabus_pdf, "syllabus.pdf")
    plan = c.agent.handle_message(c.conversations.create(), "make a study plan from my syllabus", today=TODAY)
    assert plan.steps[0].tool == "create_task" and plan.steps[0].parameters["title"] == "Buy milk"


def test_retrieved_context_reaches_general_planner_inside_untrusted_tags(settings, store, syllabus_pdf):
    c = container(settings, store, SIMPLE_PLAN)
    c.documents.ingest(syllabus_pdf, "syllabus.pdf")
    c.agent.handle_message(c.conversations.create(), "add a task about operating system concepts", today=TODAY)
    prompt = c.llm.prompts[0]
    inner = prompt.split("<untrusted_document>")[1].split("</untrusted_document>")[0]
    assert "Operating System" in inner and "syllabus.pdf" in inner
