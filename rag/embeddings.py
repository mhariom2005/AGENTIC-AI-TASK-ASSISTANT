"""Local embeddings via Ollama (`POST /api/embed`, model nomic-embed-text).

Responsibility: texts -> vectors, with batching, retry, and strict output validation.
Errors reuse the exception types from core/llm.py conventions so the UI shows install help.
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Optional, Protocol

import requests

from core.config import Settings
from core.exceptions import LLMConnectionError, LLMError, LLMTimeoutError, ModelNotAvailableError

logger = logging.getLogger(__name__)
BATCH_SIZE = 32


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OllamaEmbedder:
    def __init__(self, settings: Settings, session: Optional[requests.Session] = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.settings = settings
        self.session = session or requests.Session()
        self._sleep = sleep

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise LLMError("Cannot embed empty text")
        vectors: list[list[float]] = []
        for i in range(0, len(texts), BATCH_SIZE):
            vectors.extend(self._embed_batch(texts[i:i + BATCH_SIZE]))
        dims = {len(v) for v in vectors}
        if len(dims) != 1:
            raise LLMError(f"Embedding model returned inconsistent vector sizes: {sorted(dims)}")
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        url = f"{self.settings.ollama_base_url}/api/embed"
        payload = {"model": self.settings.embedding_model, "input": batch}
        last: Exception | None = None
        for attempt in range(self.settings.llm_max_retries + 1):
            try:
                r = self.session.post(url, json=payload, timeout=self.settings.llm_timeout_s)
                if r.status_code == 404:
                    raise ModelNotAvailableError(f"Embedding model '{self.settings.embedding_model}' not found. "
                                                 f"Run: ollama pull {self.settings.embedding_model}")
                r.raise_for_status()
                data = r.json().get("embeddings")
                if (not isinstance(data, list) or len(data) != len(batch)
                        or any(not isinstance(v, list) or not v for v in data)):
                    raise LLMError("Ollama returned a malformed or incomplete embeddings payload")
                return data
            except ModelNotAvailableError:
                raise
            except requests.exceptions.Timeout as exc:
                last = LLMTimeoutError(f"Embedding request timed out after {self.settings.llm_timeout_s}s")
                last.__cause__ = exc
            except requests.exceptions.ConnectionError as exc:
                last = LLMConnectionError(f"Cannot reach Ollama at {self.settings.ollama_base_url}")
                last.__cause__ = exc
            except (requests.exceptions.HTTPError, ValueError, LLMError) as exc:
                last = exc if isinstance(exc, LLMError) else LLMError(f"Ollama embedding error: {exc}")
            logger.warning("Embedding attempt %d failed: %s", attempt + 1, last)
            if attempt < self.settings.llm_max_retries:
                self._sleep(min(2 ** attempt, 5))
        assert last is not None
        raise last
