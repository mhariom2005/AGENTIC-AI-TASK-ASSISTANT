"""Shared UI helpers: safe error display (never tracebacks / env values) and plan rendering."""
from __future__ import annotations

import logging
from contextlib import contextmanager

import streamlit as st

from core.exceptions import AppError

logger = logging.getLogger(__name__)
STATUS_ICON = {"pending": "⏳", "running": "🔄", "success": "✅", "failed": "❌", "skipped": "⏭️"}


@contextmanager
def guarded():
    """Show every AppError as st.error; unexpected errors are logged and shown generically."""
    try:
        yield
    except AppError as exc:
        st.error(str(exc))
    except Exception:                                   # noqa: BLE001 - UI boundary: log, don't leak internals
        logger.exception("Unexpected UI error")
        st.error("Something unexpected went wrong. Details were written to the application log.")


def plan_card(plan) -> None:
    """Preview of a plan: intent, rationale, every step with tool, params, dependencies, priority, rationale."""
    st.markdown(f"**Intent:** `{plan.intent.value}`  \n**Why:** {plan.rationale or '—'}")
    if plan.clarification_questions:
        st.info("Questions:\n" + "\n".join(f"- {q}" for q in plan.clarification_questions))
    for s in plan.ordered_steps():
        icon = STATUS_ICON.get(s.status.value, "•")
        with st.expander(f"{icon} {s.step_id} · {s.tool} · {s.description}", expanded=len(plan.steps) <= 4):
            st.markdown(f"**Priority:** {s.priority.value}  \n**Depends on:** {', '.join(s.depends_on) or '—'}  \n"
                        f"**Why this tool:** {s.rationale or '—'}  \n**Expected output:** {s.expected_output or '—'}")
            st.json(s.parameters)
