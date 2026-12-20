
"""Fast hosted Gemini client using the REST API.

Uses bounded request timeouts and avoids nested retry loops.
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
from core.exceptions import (
    InvalidModelResponseError,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    ModelNotAvailableError,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# Prevent a configured 120-second timeout from making the UI wait too long.
MAX_REQUEST_TIMEOUT = 45.0

INSTALL_HELP = (
    "Configure GEMINI_API_KEY in your environment or Streamlit secrets. "
    "Check that the configured Gemini model IDs are available to your API key."
)


def extract_json(raw: str) -> Any:
    """Parse JSON from model output, tolerating fences and surrounding prose."""
    text = raw.strip()
    fence = re.search(
        r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE
    )
    if fence:
        text = fence.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)

    raise ValueError("No valid JSON object found in model output")


class GeminiClient:
    """Gemini API client with bounded request timeouts."""

    def __init__(
        self,
        settings: Settings,
        session: Optional[requests.Session] = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.settings = settings
        self.session = session or requests.Session()
        self._sleep = sleep

    def _headers(self) -> dict[str, str]:
        if not self.settings.gemini_api_key:
            raise LLMConnectionError(
                "GEMINI_API_KEY is missing. Add it to Streamlit Cloud Secrets."
            )
        return {
            "x-goog-api-key": self.settings.gemini_api_key,
            "Content-Type": "application/json",
        }

    def _url(self, model: str, action: str = "generateContent") -> str:
        return (
            f"{self.settings.gemini_base_url.rstrip('/')}/models/"
            f"{model}:{action}"
        )

    def _timeout(self) -> float:
        configured = float(self.settings.llm_timeout_s)
        return min(configured, MAX_REQUEST_TIMEOUT)

    # ---- connectivity -----------------------------------------------------

    def list_models(self) -> list[str]:
        """List models visible to this API key."""
        try:
            response = self.session.get(
                f"{self.settings.gemini_base_url.rstrip('/')}/models",
                headers=self._headers(),
                timeout=min(15.0, self._timeout()),
            )
            response.raise_for_status()
            return [
                item.get("name", "").removeprefix("models/")
                for item in response.json().get("models", [])
                if item.get("name")
            ]
        except requests.exceptions.Timeout as exc:
            raise LLMTimeoutError(
                "Gemini model-list request timed out."
            ) from exc
        except requests.exceptions.HTTPError as exc:
            raise LLMConnectionError(
                f"Gemini rejected the model-list request: {exc}"
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise LLMConnectionError(
                f"Cannot connect to Gemini: {exc}"
            ) from exc
        except ValueError as exc:
            raise LLMConnectionError(
                f"Gemini returned an invalid model-list response: {exc}"
            ) from exc

    @staticmethod
    def _matches(wanted: str, available: str) -> bool:
        return wanted.removeprefix("models/") == available.removeprefix(
            "models/"
        )

    def check_model_available(self, model: Optional[str] = None) -> bool:
        wanted = model or self.settings.llm_model
        return any(
            self._matches(wanted, item) for item in self.list_models()
        )

    def ensure_ready(self) -> None:
        """Check that both configured models are visible to the API key."""
        models = self.list_models()
        for wanted in (
            self.settings.llm_model,
            self.settings.embedding_model,
        ):
            if not any(self._matches(wanted, item) for item in models):
                raise ModelNotAvailableError(
                    f"Gemini model '{wanted}' is not available to this API key."
                )

    # ---- one API request --------------------------------------------------

    def _generate_once(
        self,
        prompt: str,
        system: Optional[str] = None,
        json_mode: bool = False,
    ) -> str:
        payload: dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}],
                }
            ],
            "generationConfig": {
                "temperature": self.settings.llm_temperature,
            },
        }

        if system:
            payload["systemInstruction"] = {
                "parts": [{"text": system}]
            }

        if json_mode:
            payload["generationConfig"]["responseMimeType"] = (
                "application/json"
            )

        try:
            response = self.session.post(
                self._url(self.settings.llm_model),
                headers=self._headers(),
                json=payload,
                timeout=self._timeout(),
            )

            if response.status_code == 404:
                raise ModelNotAvailableError(
                    f"Gemini model '{self.settings.llm_model}' was not found "
                    "or is unavailable to this API key."
                )

            if response.status_code in (401, 403):
                raise LLMConnectionError(
                    "Gemini authentication failed. Check GEMINI_API_KEY "
                    "and its project permissions."
                )

            if response.status_code == 429:
                raise LLMConnectionError(
                    "Gemini API quota or rate limit reached. Check your "
                    "Google AI Studio usage limits."
                )

            response.raise_for_status()
            data = response.json()

            candidates = data.get("candidates", [])
            if not candidates:
                raise LLMError(
                    "Gemini returned no candidates. The request may have "
                    "been blocked or stopped."
                )

            parts = candidates[0].get("content", {}).get("parts", [])
            result = "".join(
                part.get("text", "")
                for part in parts
                if isinstance(part.get("text"), str)
            ).strip()

            if not result:
                raise LLMError("Gemini returned an empty response.")

            return result

        except (ModelNotAvailableError, LLMConnectionError, LLMError):
            raise
        except requests.exceptions.Timeout as exc:
            raise LLMTimeoutError(
                f"Gemini timed out after {self._timeout():.0f}s."
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise LLMConnectionError(
                "Cannot connect to the Gemini API."
            ) from exc
        except requests.exceptions.HTTPError as exc:
            raise LLMError(f"Gemini HTTP error: {exc}") from exc
        except requests.exceptions.RequestException as exc:
            raise LLMConnectionError(
                f"Gemini request failed: {exc}"
            ) from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMError(
                "Gemini returned an invalid response."
            ) from exc

    # ---- generation -------------------------------------------------------

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        json_mode: bool = False,
    ) -> str:
        """Generate a response with one bounded API request."""
        return self._generate_once(
            prompt,
            system=system,
            json_mode=json_mode,
        )

    def generate_structured(
        self,
        prompt: str,
        schema: Type[T],
        system: Optional[str] = None,
    ) -> T:
        """Generate and validate JSON, with at most one correction attempt."""
        current = prompt
        last_err = ""

        for attempt in range(2):
            raw = self._generate_once(
                current,
                system=system,
                json_mode=True,
            )
            try:
                return schema.model_validate(extract_json(raw))
            except (ValueError, ValidationError) as exc:
                last_err = str(exc)[:800]
                logger.warning(
                    "Invalid Gemini output (attempt %d/2): %s",
                    attempt + 1,
                    last_err,
                )
                if attempt == 0:
                    current = (
                        f"{prompt}\n\nYour previous reply was invalid: "
                        f"{last_err}\nReply again with ONLY one corrected "
                        "JSON object that matches the schema."
                    )

        raise InvalidModelResponseError(
            f"Gemini output failed validation after correction: {last_err}"
        )


# Backward compatibility for existing imports.
OllamaClient = GeminiClient
