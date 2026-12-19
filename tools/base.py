"""Tool abstraction + registry (controlled tool routing).

Every capability the agent may use is a Tool with a Pydantic `args_schema`.
The registry is the single allow-list: a plan may only reference registered tools.
Parameters may contain references like "$s1.task_id" to an earlier step's output;
they are resolved by ExecutionService before `invoke`, and validated leniently by the planner.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Optional, Type

from pydantic import BaseModel, ValidationError

from core.exceptions import AppError, ToolExecutionError, ToolNotFoundError, ToolValidationError
from core.schemas import ToolResult, is_reference

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolContext:
    plan_id: Optional[str] = None
    step_id: Optional[str] = None


class Tool(ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    args_schema: ClassVar[Type[BaseModel]]

    @abstractmethod
    def run(self, args: Any, ctx: ToolContext) -> ToolResult:
        """Perform the action with already-validated args."""

    def invoke(self, params: dict[str, Any], ctx: Optional[ToolContext] = None) -> ToolResult:
        ctx = ctx or ToolContext()
        try:
            args = self.args_schema.model_validate(params)
        except ValidationError as exc:
            raise ToolValidationError(f"{self.name}: invalid arguments: {_short(exc)}") from exc
        try:
            return self.run(args, ctx)
        except AppError:
            raise
        except Exception as exc:                        # noqa: BLE001 - converted, logged, never swallowed
            logger.exception("Tool %s crashed", self.name)
            raise ToolExecutionError(f"{self.name} failed: {exc}") from exc


def _short(exc: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in exc.errors())


def _describe_schema(schema: Type[BaseModel]) -> str:
    js = schema.model_json_schema()
    req = set(js.get("required", []))
    parts = []
    for key, prop in js.get("properties", {}).items():
        typ = prop.get("type") or "/".join(a.get("type", "any") for a in prop.get("anyOf", [])) or "any"
        if "enum" in prop:
            typ = "|".join(map(str, prop["enum"]))
        elif "$ref" in prop or "allOf" in prop:
            typ = "enum"
        if prop.get("format"):
            typ += f"({prop['format']})"
        parts.append(f"{key}: {typ}{' [required]' if key in req else ''}")
    return ", ".join(parts)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolNotFoundError(f"Unknown tool '{name}'. Available: {', '.join(self.names())}") from None

    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe(self) -> str:
        """Compact tool catalogue injected into the planner prompt."""
        return "\n".join(f"- {t.name}: {t.description}\n    params: {_describe_schema(t.args_schema)}"
                         for t in (self._tools[n] for n in self.names()))

    def validate_params(self, name: str, params: dict[str, Any]) -> None:
        """Validate params for planning time. Fields holding "$step.field" references are skipped
        (they only resolve at run time and are re-validated then). Raises ToolValidationError."""
        tool = self.get(name)
        ref_fields = {k for k, v in params.items() if is_reference(v)}
        try:
            tool.args_schema.model_validate(params)
        except ValidationError as exc:
            real = [e for e in exc.errors() if not (e["loc"] and e["loc"][0] in ref_fields)]
            if real:
                msg = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in real)
                raise ToolValidationError(f"{name}: {msg}") from exc
