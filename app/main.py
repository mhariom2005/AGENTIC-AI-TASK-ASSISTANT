"""Streamlit entry point: `python run.py` or `streamlit run app/main.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

from app.components.common import guarded
from app.pages import chat, data_pages
from core.agent import build_container
from core.config import Settings
from core.exceptions import AppError

st.set_page_config(page_title="Agentic AI Task Assistant", page_icon="🤖", layout="wide")


@st.cache_resource
def get_container():
    return build_container(Settings.from_env())


def main() -> None:
    st.title("🤖 Agentic AI Task Assistant")
    st.caption("Understand → Plan → Approve → Execute → Store → Explain · 100% local (Ollama + SQLite + Chroma)")
    try:
        c = get_container()
    except AppError as exc:
        st.error(str(exc))
        st.stop()
    tabs = st.tabs(["💬 Chat", "✅ Tasks", "📅 Calendar", "📄 Documents", "🧾 History", "⭐ Feedback", "🩺 System"])
    pages = [chat.render, data_pages.tasks_page, data_pages.calendar_page, data_pages.documents_page,
             data_pages.history_page, data_pages.feedback_page, data_pages.system_page]
    for tab, fn in zip(tabs, pages):
        with tab, guarded():
            fn(c)


main()
