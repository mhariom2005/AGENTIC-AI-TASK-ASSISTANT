"""Local Llama client for Ollama (REST). No paid API is ever contacted.

Responsibility: connectivity/model checks, text generation with timeout + retry,
and *structured* generation validated against a Pydantic model.
Why raw REST instead of a LangChain wrapper: it gives exact control over timeouts,
retries and JSON mode, and makes the client trivially mockable (inject `session`).
Dependencies: requests, pydantic. Integration: used by core/planner.py (and agent).
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable, Optional, Type, TypeVar

import requests
from pydantic import BaseModel, ValidationError

from core.config import Settings
from core.exceptions import (InvalidModelResponseError, LLMConnectionError, LLMError, LLMTimeoutError,
                             ModelNotAvailableError)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

INSTALL_HELP = ("Install Ollama from https://ollama.com/download, start it (`ollama serve`), then run:\n"
                "  ollama pull {model}\n  ollama pull {embed}")


def extract_json(raw: str) -> Any:
    """Parse JSON from model output, tolerating ```json fences and leading/trailing prose."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start != -1:                       # try each '{' until a balanced, parseable object is found
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc: esc = False
                elif ch == "\\": esc = True
                elif ch == '"': in_str = False
            elif ch == '"': in_str = True
            elif ch == "{": depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    raise ValueError("no valid JSON object found in model output")


class OllamaClient:
    def __init__(self, settings: Settings, session: Optional[requests.Session] = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.settings = settings
        self.session = session or requests.Session()
        self._sleep = sleep

    # ---- connectivity ------------------------------------------------------
    def _url(self, path: str) -> str:
        return f"{self.settings.ollama_base_url}{path}"

    def list_models(self) -> list[str]:
        try:
            r = self.session.get(self._url("/api/tags"), timeout=min(10.0, self.settings.llm_timeout_s))
            r.raise_for_status()
            return [m.get("name", "") for m in r.json().get("models", [])]
        except requests.exceptions.Timeout as exc:
            raise LLMTimeoutError("Ollama did not answer /api/tags in time") from exc
        except (requests.exceptions.ConnectionError, requests.exceptions.HTTPError, ValueError) as exc:
            raise LLMConnectionError(
                f"Cannot reach Ollama at {self.settings.ollama_base_url}: {exc}\n"
                + INSTALL_HELP.format(model=self.settings.llm_model, embed=self.settings.embedding_model)) from exc

    @staticmethod
    def _matches(wanted: str, available: str) -> bool:
        norm = lambda n: n if ":" in n else f"{n}:latest"
        return norm(wanted) == norm(available)

    def check_model_available(self, model: Optional[str] = None) -> bool:
        wanted = model or self.settings.llm_model
        return any(self._matches(wanted, m) for m in self.list_models())

    def ensure_ready(self) -> None:
        """Raise a descriptive error unless both the chat and embedding models are installed."""
        models = self.list_models()
        for wanted in (self.settings.llm_model, self.settings.embedding_model):
            if not any(self._matches(wanted, m) for m in models):
                raise ModelNotAvailableError(f"Model '{wanted}' is not installed. Run: ollama pull {wanted}")

    # ---- generation --------------------------------------------------------
    def generate(self, prompt: str, system: Optional[str] = None, json_mode: bool = False) -> str:
        payload: dict[str, Any] = {"model": self.settings.llm_model, "prompt": prompt, "stream": False,
                                   "options": {"temperature": self.settings.llm_temperature}}
        if system:
            payload["system"] = system
        if json_mode:
            payload["format"] = "json"
        last: Exception | None = None
        for attempt in range(self.settings.llm_max_retries + 1):
            try:
                r = self.session.post(self._url("/api/generate"), json=payload, timeout=self.settings.llm_timeout_s)
                if r.status_code == 404:
                    raise ModelNotAvailableError(
                        f"Model '{self.settings.llm_model}' not found. Run: ollama pull {self.settings.llm_model}")
                r.raise_for_status()
                text = r.json().get("response")
                if not isinstance(text, str) or not text.strip():
                    raise LLMError("Model returned an empty response")
                return text
            except ModelNotAvailableError:
                raise                                   # retrying cannot help
            except requests.exceptions.Timeout as exc:
                last = LLMTimeoutError(f"Model timed out after {self.settings.llm_timeout_s}s")
                last.__cause__ = exc
            except requests.exceptions.ConnectionError as exc:
                last = LLMConnectionError(f"Cannot reach Ollama at {self.settings.ollama_base_url}")
                last.__cause__ = exc
            except (requests.exceptions.HTTPError, ValueError, LLMError) as exc:
                last = exc if isinstance(exc, LLMError) else LLMError(f"Ollama error: {exc}")
            logger.warning("LLM attempt %d/%d failed: %s", attempt + 1, self.settings.llm_max_retries + 1, last)
            if attempt < self.settings.llm_max_retries:
                self._sleep(min(2 ** attempt, 5))
        assert last is not None
        raise last

    def generate_structured(self, prompt: str, schema: Type[T], system: Optional[str] = None) -> T:
        """Generate JSON and validate it against `schema`; on invalid output re-prompt with the error."""
        current, last_err = prompt, ""
        for attempt in range(self.settings.llm_max_retries + 1):
            raw = self.generate(current, system=system, json_mode=True)
            try:
                return schema.model_validate(extract_json(raw))
            except (ValueError, ValidationError) as exc:      # ValidationError subclasses ValueError in v2
                last_err = str(exc)[:800]
                logger.warning("Invalid model output (attempt %d): %s", attempt + 1, last_err)
                current = (f"{prompt}\n\nYour previous reply was invalid: {last_err}\n"
                           "Reply again with ONLY one corrected JSON object that matches the schema.")
        raise InvalidModelResponseError(f"Model output failed validation after retries: {last_err}")
