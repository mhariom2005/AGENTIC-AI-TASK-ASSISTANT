"""Headless Streamlit smoke test: every tab renders without exceptions (no Ollama needed)."""
import pytest

pytest.importorskip("streamlit")
from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app" / "main.py")


def test_app_renders_all_tabs(tmp_path, monkeypatch):
    st.cache_resource.clear()                     # container is cached per process; isolate tests
    for k, v in {"DB_PATH": tmp_path / "a.db", "CHROMA_DIR": tmp_path / "c", "DOCUMENTS_DIR": tmp_path / "d",
                 "EXPORTS_DIR": tmp_path / "e"}.items():
        monkeypatch.setenv(k, str(v))
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 7
    assert any("No tasks" in i.value for i in at.info)


def test_approve_button_runs_plan_and_then_disappears(tmp_path, monkeypatch):
    st.cache_resource.clear()
    from core.agent import build_container
    from core.config import Settings
    from tests.conftest import FakeEmbedder, FakeLLM
    env = {"DB_PATH": tmp_path / "a.db", "CHROMA_DIR": tmp_path / "c", "DOCUMENTS_DIR": tmp_path / "d",
           "EXPORTS_DIR": tmp_path / "e"}
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    plan_json = {"intent": "create_tasks", "rationale": "r", "steps": [
        {"step_id": "s1", "description": "make", "tool": "create_task", "parameters": {"title": "UI task"}}]}
    seed = build_container(Settings.from_env(), llm=FakeLLM(plan_json), embedder=FakeEmbedder())
    cid = seed.conversations.create()
    plan = seed.agent.handle_message(cid, "add UI task")

    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["conversation_id"] = cid
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    approve = [b for b in at.button if b.label and "Approve" in b.label]
    assert len(approve) == 1
    approve[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert not [b for b in at.button if b.label and "Approve" in b.label]       # cannot be double-clicked
    assert [t.title for t in seed.tasks.list()] == ["UI task"]
    assert seed.execution.load_plan(plan.plan_id).status.value == "completed"
