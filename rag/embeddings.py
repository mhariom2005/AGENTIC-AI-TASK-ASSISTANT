
"""Gemini embedding client for document indexing and semantic retrieval."""
from __future__ import annotations

import logging
import time
from typing import Optional

import requests

from core.config import Settings
from core.exceptions import (
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
    ModelNotAvailableError,
)

logger = logging.getLogger(__name__)

BATCH_SIZE = 32


class GeminiEmbedder:
    """Create document and query embeddings using the Gemini REST API."""

    def __init__(
        self,
        settings: Settings,
        session: Optional[requests.Session] = None,
        sleep=time.sleep,
    ):
        self.settings = settings
        self.session = session or requests.Session()
        self.sleep = sleep

    def _headers(self) -> dict:
        if not self.settings.gemini_api_key:
            raise LLMConnectionError(
                "GEMINI_API_KEY is not configured. "
                "Add it under Streamlit Cloud app Secrets."
            )

        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self.settings.gemini_api_key,
        }

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed document text chunks."""
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        vectors = self._embed([text], "RETRIEVAL_QUERY")
        return vectors[0]

    def _embed(
        self,
        texts: list[str],
        task_type: str,
    ) -> list[list[float]]:
        if not texts:
            return []

        results: list[list[float]] = []

        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            results.extend(self._embed_batch(batch, task_type))

        return results

    def _embed_batch(
        self,
        texts: list[str],
        task_type: str,
    ) -> list[list[float]]:
        url = (
            f"{self.settings.gemini_base_url.rstrip('/')}/models/"
            f"{self.settings.embedding_model}:batchEmbedContents"
        )

        requests_payload = [
            {
                "model": f"models/{self.settings.embedding_model}",
                "content": {
                    "parts": [{"text": text}]
                },
                "taskType": task_type,
                "outputDimensionality": self.settings.embedding_dimensions,
            }
            for text in texts
        ]

        payload = {"requests": requests_payload}
        last_error: Optional[Exception] = None

        for attempt in range(self.settings.llm_max_retries + 1):
            try:
                response = self.session.post(
                    url,
                    headers=self._headers(),
                    json=payload,
                    timeout=self.settings.llm_timeout_s,
                )

                if response.status_code == 404:
                    raise ModelNotAvailableError(
                        f"Gemini embedding model "
                        f"'{self.settings.embedding_model}' was not found."
                    )

                if response.status_code in (401, 403):
                    raise LLMConnectionError(
                        "Gemini authentication failed. Check GEMINI_API_KEY."
                    )

                if response.status_code == 429:
                    raise LLMConnectionError(
                        "Gemini API quota or rate limit reached. "
                        "Check your Google AI Studio quota."
                    )

                response.raise_for_status()
                data = response.json()

                embeddings = data.get("embeddings", [])

                if len(embeddings) != len(texts):
                    raise LLMError(
                        "Gemini returned an unexpected number of embeddings."
                    )

                vectors: list[list[float]] = []

                for item in embeddings:
                    vector = item.get("values", [])

                    if not vector:
                        raise LLMError(
                            "Gemini returned an empty embedding."
                        )

                    if len(vector) != self.settings.embedding_dimensions:
                        raise LLMError(
                            "Gemini returned an embedding with "
                            f"{len(vector)} dimensions; expected "
                            f"{self.settings.embedding_dimensions}."
                        )

                    vectors.append(vector)

                return vectors

            except ModelNotAvailableError:
                raise
            except LLMConnectionError:
                raise
            except requests.exceptions.Timeout as exc:
                last_error = LLMTimeoutError(
                    "Gemini embedding request timed out."
                )
                last_error.__cause__ = exc
            except requests.exceptions.ConnectionError as exc:
                last_error = LLMConnectionError(
                    "Could not connect to the Gemini embedding API."
                )
                last_error.__cause__ = exc
            except requests.exceptions.HTTPError as exc:
                last_error = LLMError(
                    f"Gemini embedding API returned HTTP "
                    f"{response.status_code}."
                )
                last_error.__cause__ = exc
            except requests.exceptions.RequestException as exc:
                last_error = LLMConnectionError(
                    "Gemini embedding request failed."
                )
                last_error.__cause__ = exc
            except (ValueError, KeyError, TypeError) as exc:
                last_error = LLMError(
                    "Gemini returned an invalid embedding response."
                )
                last_error.__cause__ = exc
            except LLMError:
                raise

            if attempt < self.settings.llm_max_retries:
                delay = min(2 ** attempt, 8)
                logger.warning(
                    "Gemini embedding attempt %s failed; retrying in %ss",
                    attempt + 1,
                    delay,
                )
                self.sleep(delay)

        raise last_error or LLMError("Gemini embedding failed.")


# Backward compatibility for existing document service imports.
Embedder = GeminiEmbedder
