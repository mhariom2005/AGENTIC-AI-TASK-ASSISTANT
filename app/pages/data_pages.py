
"""Tasks, Calendar, Documents, History, Feedback and System pages."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pandas as pd
import streamlit as st

from app.components.common import guarded
from core.llm import GeminiClient
from core.schemas import EventCreate, Priority, TaskCreate, TaskStatus, TaskUpdate
from rag.embeddings import GeminiEmbedder


def tasks_page(c) -> None:
    f1, f2, f3 = st.columns(3)
    status = f1.selectbox("Status", ["all"] + [s.value for s in TaskStatus])
    prio = f2.selectbox("Priority", ["all"] + [p.value for p in Priority])
    q = f3.text_input("Search")
    rows = c.tasks.list(
        status=None if status == "all" else TaskStatus(status),
        priority=None if prio == "all" else Priority(prio),
        search=q or None,
    )

    if rows:
        st.dataframe(
            pd.DataFrame([
                {
                    "title": t.title,
                    "priority": t.priority.value,
                    "status": t.status.value,
                    "deadline": t.deadline,
                    "id": t.id,
                }
                for t in rows
            ]),
            width="stretch",
            hide_index=True,
        )
        pick = st.selectbox(
            "Select a task",
            rows,
            format_func=lambda t: f"{t.title} ({t.deadline or 'no deadline'})",
        )
        a, b, d = st.columns(3)

        if a.button("Mark complete"):
            with guarded():
                c.tasks.complete(pick.id)
            st.rerun()

        if d.button("Delete"):
            with guarded():
                c.tasks.delete(pick.id)
            st.rerun()

        with b.popover("Edit"):
            new_title = st.text_input("Title", pick.title)
            new_prio = st.selectbox(
                "Priority ",
                [p.value for p in Priority],
                index=[p.value for p in Priority].index(pick.priority.value),
            )
            if st.button("Save changes"):
                with guarded():
                    c.tasks.update(
                        pick.id,
                        TaskUpdate(
                            title=new_title,
                            priority=Priority(new_prio),
                        ),
                    )
                st.rerun()
    else:
        st.info("No tasks match.")

    with st.expander("➕ Add task manually"):
        t = st.text_input("New task title")
        dl = st.date_input("Deadline", value=None)
        if st.button("Create task") and t:
            with guarded():
                c.tasks.create(TaskCreate(title=t, deadline=dl))
            st.rerun()


def calendar_page(c) -> None:
    days = st.slider("Show next N days", 1, 60, 14)
    events = c.calendar.upcoming(days=days)

    if events:
        st.dataframe(
            pd.DataFrame([
                {
                    "title": e.title,
                    "start": e.start_time,
                    "end": e.end_time,
                    "linked task": e.task_id,
                    "id": e.id,
                }
                for e in events
            ]),
            width="stretch",
            hide_index=True,
        )
        pick = st.selectbox(
            "Select an event",
            events,
            format_func=lambda e: (
                f"{e.title} @ {e.start_time:%Y-%m-%d %H:%M}"
            ),
        )

        if st.button("Delete event"):
            with guarded():
                c.calendar.delete(pick.id)
            st.rerun()

        with guarded():
            st.download_button(
                "⬇️ Download all as .ics",
                c.calendar.export_ics(),
                "calendar.ics",
                "text/calendar",
            )
    else:
        st.info("No upcoming events.")

    with st.expander("➕ Add event manually"):
        title = st.text_input("Event title")
        d = st.date_input("Date", value=date.today() + timedelta(days=1))
        t = st.time_input("Start", value=time(18, 0))
        mins = st.number_input(
            "Duration (minutes)", 15, 480, 60, step=15
        )

        if st.button("Create event") and title:
            with guarded():
                start = datetime.combine(d, t)
                c.calendar.create(
                    EventCreate(
                        title=title,
                        start_time=start,
                        end_time=start + timedelta(minutes=int(mins)),
                    )
                )
            st.rerun()


def documents_page(c) -> None:
    docs = c.documents.list()

    if not docs:
        st.info("No documents yet. Upload a PDF from the Chat sidebar.")
        return

    st.dataframe(
        pd.DataFrame([
            {
                k: d[k]
                for k in (
                    "filename",
                    "page_count",
                    "chunk_count",
                    "uploaded_at",
                    "id",
                )
            }
            for d in docs
        ]),
        width="stretch",
        hide_index=True,
    )

    pick = st.selectbox(
        "Select a document",
        docs,
        format_func=lambda d: d["filename"],
    )

    if st.button("Remove document (file, vectors and record)"):
        with guarded():
            c.documents.remove(pick["id"])
        st.rerun()


def history_page(c) -> None:
    plans = c.execution.history(100)

    st.subheader("Plans")
    st.dataframe(
        pd.DataFrame([
            {
                k: p[k]
                for k in (
                    "created_at",
                    "status",
                    "intent",
                    "user_request",
                    "plan_id",
                )
            }
            for p in plans
        ]) if plans else pd.DataFrame(),
        width="stretch",
        hide_index=True,
    )

    st.subheader("Tool executions")
    logs = c.execution.tool_logs()

    if not logs:
        st.caption("Nothing executed yet.")
        return

    df = pd.DataFrame([
        {
            k: l.get(k)
            for k in (
                "started_at",
                "tool_name",
                "status",
                "duration_ms",
                "error",
                "plan_id",
            )
        }
        for l in logs
    ])

    st.dataframe(
        df.style.apply(
            lambda r: [
                "background-color: #5c1a1a"
                if r["status"] == "failed"
                else ""
                for _ in r
            ],
            axis=1,
        ),
        width="stretch",
        hide_index=True,
    )

    stats = c.logs.stats()
    if stats["total"]:
        st.caption(
            f"Tool success rate: {stats['success_rate']:.0%} "
            f"over {stats['total']} call(s)"
        )


def feedback_page(c) -> None:
    plans = [
        p
        for p in c.execution.history(100)
        if p["status"] in ("completed", "partial", "failed")
    ]

    if not plans:
        st.info("Run a plan first, then rate it here.")
        return

    pick = st.selectbox(
        "Plan",
        plans,
        format_func=lambda p: (
            f"{p['created_at'][:16]} · {p['user_request'][:60]}"
        ),
    )
    rating = st.select_slider(
        "Rating",
        [1, 2, 3, 4, 5],
        value=4,
        format_func=lambda n: "★" * n,
    )
    comment = st.text_area("Comment (optional)")

    if st.button("Submit feedback"):
        with guarded():
            c.feedback.add(pick["plan_id"], rating, comment)
            st.success("Thanks!")

    avg = c.feedback.average_rating()
    if avg is not None:
        st.caption(f"Average rating so far: {avg:.2f}")


def system_page(c) -> None:
    s = c.settings

    st.write(
        f"Chat model: `{s.llm_model}` · "
        f"Embedding model: `{s.embedding_model}`"
    )

    if st.button("Run health check"):
        try:
            with st.spinner("Checking Gemini text generation..."):
                GeminiClient(s).ensure_ready()

            st.success(
                f"Gemini text generation is available: {s.llm_model}"
            )

            with st.spinner("Checking Gemini embeddings..."):
                GeminiEmbedder(s).embed_query("health check")

            st.success(
                f"Gemini embeddings are available: {s.embedding_model}"
            )

        except Exception as exc:  # noqa: BLE001
            message = (
                str(exc)
                if type(exc).__module__.startswith("core")
                else "Health check failed. Check your Gemini API key, "
                     "model configuration, network access and API quota."
            )
            st.error(message)

    st.caption(
        f"Database: {s.db_path.name} · "
        f"Vector chunks stored: {c.store.count()}"
    )
