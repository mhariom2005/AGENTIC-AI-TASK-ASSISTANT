
"""Agent facade: the single entry point used by the UI and scripts.

Flow: Natural Language -> Understand -> Plan -> Approve -> Execute -> Store -> Explain.
handle_message NEVER executes anything; execution only happens in approve_and_execute.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable, Optional

from core import study_plan
from core.config import Settings
from core.exceptions import (
    AppError,
    LLMError,
    ModelNotAvailableError,
    PlanningError,
)
from core.llm import INSTALL_HELP, GeminiClient
from core.planner import Planner
from core.schemas import ExecutionPlan, ExecutionReport, Intent, PlanStatus
from database.connection import Database
from database.repositories import (
    ConversationRepository,
    DocumentRepository,
    EventRepository,
    FeedbackRepository,
    PlanRepository,
    TaskRepository,
    ToolLogRepository,
)
from rag.embeddings import GeminiEmbedder
from rag.retriever import Retriever
from rag.vector_store import VectorStore
from services.calendar_service import CalendarService
from services.document_service import DocumentService
from services.execution_service import ExecutionService
from services.task_service import TaskService
from tools.base import ToolRegistry
from tools.calendar_manager import calendar_tools
from tools.document_reader import ReadDocumentTool
from tools.retrieval_tool import SearchDocumentsTool
from tools.task_manager import task_tools

logger = logging.getLogger(__name__)

STUDY_QUERY = "syllabus course topics units chapters weightage marks exam schedule"


class AgentService:
    def __init__(
        self,
        settings: Settings,
        llm,
        planner: Planner,
        retriever: Retriever,
        document_service: DocumentService,
        execution_service: ExecutionService,
        task_service: TaskService,
        calendar_service: CalendarService,
        conversations: ConversationRepository,
    ):
        self.settings = settings
        self.llm = llm
        self.planner = planner
        self.retriever = retriever
        self.documents = document_service
        self.execution = execution_service
        self.tasks = task_service
        self.calendar = calendar_service
        self.conversations = conversations

    def handle_message(
        self,
        conversation_id: str,
        text: str,
        uploaded_doc_ids: Optional[list[str]] = None,
        today: Optional[date] = None,
    ) -> ExecutionPlan:
        """Store the message and create a plan awaiting human approval."""
        text = (text or "").strip()

        if not text:
            raise PlanningError("Please type a request.")

        self.conversations.add_message(conversation_id, "user", text)
        today = today or date.today()

        try:
            plan = self._plan(
                conversation_id,
                text,
                uploaded_doc_ids,
                today,
            )
        except ModelNotAvailableError as exc:
            self._assistant_note(
                conversation_id,
                f"{exc}\n\n{INSTALL_HELP.format(model=self.settings.llm_model, embed=self.settings.embedding_model)}",
            )
            raise
        except AppError as exc:
            self._assistant_note(
                conversation_id,
                f"I could not build a plan: {exc}",
            )
            raise

        self.execution.submit_plan(plan)

        if plan.status == PlanStatus.NEEDS_CLARIFICATION:
            content = (
                "I need a bit more information:\n"
                + "\n".join(
                    f"- {question}"
                    for question in plan.clarification_questions
                )
            )
        else:
            content = (
                f"{plan.rationale or 'Here is my plan.'}\n\n"
                f"I prepared {len(plan.steps)} step(s). "
                "Nothing has been run yet - review and approve to execute."
            )

        self.conversations.add_message(
            conversation_id,
            "assistant",
            content,
            plan_id=plan.plan_id,
        )

        return plan

    def _assistant_note(
        self,
        conversation_id: str,
        content: str,
    ) -> None:
        self.conversations.add_message(
            conversation_id,
            "assistant",
            content,
        )

    def _plan(
        self,
        conversation_id: str,
        text: str,
        doc_ids: Optional[list[str]],
        today: date,
    ) -> ExecutionPlan:
        have_docs = bool(self.documents.list())

        if have_docs and study_plan.is_study_plan_request(text):
            plan = self._study_plan(
                conversation_id,
                text,
                doc_ids,
                today,
            )

            if plan is not None:
                return plan

            logger.info(
                "Study-plan shortcut found no topics; "
                "falling back to the general planner"
            )

        context = ""

        if have_docs:
            chunks = self.retriever.retrieve(
                text,
                doc_ids=doc_ids or None,
            )
            context = self.retriever.format_context(chunks)

        return self.planner.plan(
            text,
            conversation_id=conversation_id,
            documents=self.documents.filenames(),
            retrieved_context=context,
            today=today,
        )

    def _study_plan(
        self,
        conversation_id: str,
        text: str,
        doc_ids: Optional[list[str]],
        today: date,
    ) -> Optional[ExecutionPlan]:
        chunks = self.retriever.retrieve(
            f"{text} {STUDY_QUERY}",
            k=max(self.settings.retrieval_top_k, 12),
            doc_ids=doc_ids or None,
        )

        if not chunks:
            return None

        context = self.retriever.format_context(
            chunks,
            max_chars=9000,
        )

        max_topics = max(
            1,
            self.settings.max_plan_steps // 2,
        )

        try:
            topics = study_plan.extract_topics(
                self.llm,
                context,
                max_topics,
            )
        except LLMError as exc:
            if isinstance(exc, ModelNotAvailableError):
                raise

            logger.warning(
                "Topic extraction failed: %s",
                exc,
            )
            return None

        if not topics:
            return None

        days = study_plan.parse_days(text, 14)

        steps = study_plan.build_study_steps(
            topics,
            today + timedelta(days=1),
            days,
            self.settings.study_start_hour,
            self.settings.study_session_minutes,
            self.settings.max_plan_steps,
            source_document_id=(
                chunks[0].doc_id
                if len({chunk.doc_id for chunk in chunks}) == 1
                else None
            ),
        )

        for step in steps:
            self.execution.registry.validate_params(
                step.tool,
                step.parameters,
            )

        n_topics = len(steps) // 2

        rationale = (
            f"Found {n_topics} topic(s) in the document. "
            f"Ordered by priority and spread over the next {days} day(s), "
            f"one {self.settings.study_session_minutes}-minute session per topic "
            f"starting {self.settings.study_start_hour:02d}:00. "
            "Dates were computed by code, not the model."
        )

        return ExecutionPlan(
            user_request=text,
            conversation_id=conversation_id,
            intent=Intent.STUDY_PLAN,
            rationale=rationale,
            steps=steps,
            status=PlanStatus.AWAITING_APPROVAL,
        )

    def approve_and_execute(
        self,
        plan_id: str,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> ExecutionReport:
        self.execution.approve(plan_id)

        report = self.execution.execute(
            plan_id,
            cancel_check=cancel_check,
        )

        plan = self.execution.load_plan(plan_id)

        if plan.conversation_id:
            self.conversations.add_message(
                plan.conversation_id,
                "assistant",
                report.summary,
                plan_id=plan_id,
            )

        return report

    def reject(self, plan_id: str) -> None:
        self.execution.reject(plan_id)
        plan = self.execution.load_plan(plan_id)

        if plan.conversation_id:
            self.conversations.add_message(
                plan.conversation_id,
                "assistant",
                "Plan rejected. Nothing was changed.",
                plan_id=plan_id,
            )

    def explain(self, plan_id: str) -> str:
        plan = self.execution.load_plan(plan_id)

        logs = {
            row["step_id"]: row
            for row in self.execution.tool_logs(plan_id)
        }

        lines = [
            f"Request: {plan.user_request}",
            f"Intent: {plan.intent.value}",
            f"Why this plan: {plan.rationale or '(none given)'}",
            f"Status: {plan.status.value}",
            "",
        ]

        for step in plan.ordered_steps():
            log = logs.get(step.step_id)
            outcome = f" -> {log['status']}" if log else ""

            lines.append(
                f"{step.step_id} [{step.tool}] "
                f"{step.description}{outcome}"
            )

            if step.rationale:
                lines.append(
                    f"    why this tool: {step.rationale}"
                )

            if log and log.get("error"):
                lines.append(
                    f"    error: {log['error']}"
                )

        if plan.summary:
            lines += ["", plan.summary]

        return "\n".join(lines)


@dataclass
class AppContainer:
    settings: Settings
    db: Database
    llm: object
    embedder: object
    store: VectorStore
    registry: ToolRegistry
    agent: AgentService
    tasks: TaskService
    calendar: CalendarService
    documents: DocumentService
    execution: ExecutionService
    conversations: ConversationRepository
    feedback: FeedbackRepository
    logs: ToolLogRepository
    plans: PlanRepository
    retriever: Retriever


def build_container(
    settings: Settings,
    llm=None,
    embedder=None,
    store: Optional[VectorStore] = None,
) -> AppContainer:
    """Build the application using Gemini and Chroma by default."""
    settings.ensure_dirs()

    db = Database(settings.db_path)
    db.migrate()

    llm = llm or GeminiClient(settings)
    embedder = embedder or GeminiEmbedder(settings)
    store = store or VectorStore(path=settings.chroma_dir)

    task_repo = TaskRepository(db)
    event_repo = EventRepository(db)
    plan_repo = PlanRepository(db)
    log_repo = ToolLogRepository(db)

    doc_repo = DocumentRepository(db)
    conv_repo = ConversationRepository(db)
    fb_repo = FeedbackRepository(db)

    task_svc = TaskService(task_repo)
    cal_svc = CalendarService(event_repo, task_repo)

    doc_svc = DocumentService(
        doc_repo,
        embedder,
        store,
        settings,
    )

    retriever = Retriever(
        embedder,
        store,
        settings,
    )

    registry = ToolRegistry()

    registered_tools = (
        task_tools(task_svc)
        + calendar_tools(cal_svc, settings.exports_dir)
        + [
            ReadDocumentTool(
                settings.documents_dir,
                settings.max_upload_mb,
            ),
            SearchDocumentsTool(retriever, doc_svc),
        ]
    )

    for tool in registered_tools:
        registry.register(tool)

    exec_svc = ExecutionService(
        plan_repo,
        log_repo,
        registry,
    )

    planner = Planner(
        llm,
        registry,
        settings,
    )

    agent = AgentService(
        settings,
        llm,
        planner,
        retriever,
        doc_svc,
        exec_svc,
        task_svc,
        cal_svc,
        conv_repo,
    )

    return AppContainer(
        settings,
        db,
        llm,
        embedder,
        store,
        registry,
        agent,
        task_svc,
        cal_svc,
        doc_svc,
        exec_svc,
        conv_repo,
        fb_repo,
        log_repo,
        plan_repo,
        retriever,
    )
