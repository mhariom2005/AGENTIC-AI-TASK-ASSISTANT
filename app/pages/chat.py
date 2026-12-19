"""Chat page: request -> plan preview -> Approve & Run / Reject -> report."""
from __future__ import annotations

import streamlit as st

from app.components.common import guarded, plan_card
from core.schemas import PlanStatus


def render(c) -> None:
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = c.conversations.create()
    cid = st.session_state.conversation_id

    with st.sidebar:
        st.subheader("📄 Documents")
        up = st.file_uploader("Upload a PDF", type=["pdf"], key=f"uploader_{st.session_state.get('upload_n', 0)}")
        if up is not None and st.button("Add to knowledge base", width="stretch"):
            with guarded(), st.spinner("Reading, chunking and embedding…"):
                doc = c.documents.ingest(up.getvalue(), up.name)
                st.success(f"Added {doc['filename']} ({doc['page_count']} pages, {doc['chunk_count']} chunks)")
                st.session_state.upload_n = st.session_state.get("upload_n", 0) + 1
        st.caption(f"{len(c.documents.list())} document(s) available")
        if st.button("New conversation", width="stretch"):
            st.session_state.conversation_id = c.conversations.create()
            st.rerun()

    for m in c.conversations.messages(cid):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m["plan_id"]:
                _plan_block(c, m["plan_id"], m["id"])

    text = st.chat_input("e.g. Analyze my syllabus and create a 14-day study plan")
    if text:
        with guarded(), st.spinner("Planning… (local model, may take a moment)"):
            c.agent.handle_message(cid, text)
        st.rerun()


def _plan_block(c, plan_id: str, msg_id: int) -> None:
    plan = c.execution.load_plan(plan_id)
    plan_card(plan)
    key = f"{plan_id}_{msg_id}"
    if plan.status == PlanStatus.AWAITING_APPROVAL:
        a, b = st.columns(2)
        if a.button("✅ Approve & Run", key=f"ok_{key}", type="primary"):
            with guarded(), st.status("Executing approved plan…", expanded=True) as status:
                report = c.agent.approve_and_execute(plan_id)
                status.update(label=f"Plan {report.status.value}", state="complete" if report.failed == 0 else "error")
            st.rerun()
        if b.button("🚫 Reject", key=f"no_{key}"):
            with guarded():
                c.agent.reject(plan_id)
            st.rerun()
    else:
        st.caption(f"Status: **{plan.status.value}**")
        with st.expander("Explain this plan"):
            st.text(c.agent.explain(plan_id))
