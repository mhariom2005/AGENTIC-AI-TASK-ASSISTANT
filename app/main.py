
"""Streamlit entry point: streamlit run app/main.py."""
import sys
import uuid
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.components.common import guarded
from app.pages import chat, data_pages
from core.agent import build_container
from core.config import Settings
from core.exceptions import AppError

st.set_page_config(
    page_title="Agentic AI Task Assistant",
    page_icon="🤖",
    layout="wide",
)


@st.cache_resource
def get_container(session_id: str):
    """Create an isolated backend for one Streamlit browser session."""
    base = Settings.from_env()
    session_dir = Path("data") / "sessions" / session_id

    settings = replace(
        base,
        db_path=session_dir / "assistant.db",
        chroma_dir=session_dir / "chroma",
        documents_dir=session_dir / "documents",
        exports_dir=session_dir / "exports",
    )

    return build_container(settings)


def main() -> None:
    if "app_session_id" not in st.session_state:
        st.session_state.app_session_id = uuid.uuid4().hex

    st.title("🤖 Agentic AI Task Assistant")
    st.caption(
        "Understand → Plan → Approve → Execute → Store → Explain"
        " · Private session workspace"
    )

    try:
        c = get_container(st.session_state.app_session_id)
    except AppError as exc:
        st.error(str(exc))
        st.stop()

    tabs = st.tabs([
        "💬 Chat",
        "✅ Tasks",
        "📅 Calendar",
        "📄 Documents",
        "🧾 History",
        "⭐ Feedback",
        "🩺 System",
    ])

    pages = [
        chat.render,
        data_pages.tasks_page,
        data_pages.calendar_page,
        data_pages.documents_page,
        data_pages.history_page,
        data_pages.feedback_page,
        data_pages.system_page,
    ]

    for tab, fn in zip(tabs, pages):
        with tab, guarded():
            fn(c)


main()
