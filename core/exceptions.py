"""Exception hierarchy for the Agentic AI Task Assistant.

Every error raised intentionally by the application derives from AppError so the
UI layer can catch one base type and show a clear message instead of a traceback.
"""
from __future__ import annotations


class AppError(Exception):
    """Base class for all application errors."""


class ConfigurationError(AppError):
    """Invalid or missing configuration."""


class LLMError(AppError):
    """Base class for local-LLM problems."""


class LLMConnectionError(LLMError):
    """The Ollama server cannot be reached."""


class ModelNotAvailableError(LLMError):
    """The configured model is not pulled in Ollama."""


class LLMTimeoutError(LLMError):
    """The model did not answer within the configured timeout."""


class InvalidModelResponseError(LLMError):
    """The model output could not be parsed/validated after all retries."""


class PlanningError(AppError):
    """The planner could not produce a valid plan."""


class PlanValidationError(PlanningError):
    """A generated plan violates structural or policy rules."""


class ExecutionError(AppError):
    """Base class for execution-time problems."""


class PlanNotApprovedError(ExecutionError):
    """Attempt to execute a plan that has not been approved."""


class PlanAlreadyExecutedError(ExecutionError):
    """Attempt to execute a plan that is already running/finished."""


class ToolNotFoundError(ExecutionError):
    """Plan references a tool that is not registered."""


class ToolValidationError(ExecutionError):
    """Tool arguments failed validation."""


class ToolExecutionError(ExecutionError):
    """A tool failed while running."""


class NotFoundError(AppError):
    """Requested record does not exist."""


class DuplicateError(AppError):
    """Creating this record would duplicate an existing one."""


class DuplicateTaskError(DuplicateError):
    pass


class DuplicateEventError(DuplicateError):
    pass


class DuplicateDocumentError(DuplicateError):
    pass


class DocumentError(AppError):
    """PDF could not be read (corrupt, encrypted, empty, missing)."""


class DatabaseError(AppError):
    """Persistence-layer failure."""
