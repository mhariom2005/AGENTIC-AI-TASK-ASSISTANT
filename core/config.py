
"""Configuration loaded from environment variables and optional .env."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

from core.exceptions import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def _resolve(p: str) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class Settings:
    # Hosted Gemini API
    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    llm_model: str = "gemini-3.8-flash"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768

    # Request behavior
    llm_timeout_s: float = 120.0
    llm_max_retries: int = 2
    llm_temperature: float = 0.1

    # Legacy field retained for compatibility; no Ollama connection is used.
    ollama_base_url: str = "http://localhost:11434"

    # Storage
    db_path: Path = PROJECT_ROOT / "data" / "assistant.db"
    chroma_dir: Path = PROJECT_ROOT / "data" / "chroma"
    documents_dir: Path = PROJECT_ROOT / "data" / "documents"
    exports_dir: Path = PROJECT_ROOT / "data" / "exports"

    # Application limits
    log_level: str = "INFO"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    retrieval_top_k: int = 5
    max_plan_steps: int = 25
    max_upload_mb: int = 25
    study_start_hour: int = 18
    study_session_minutes: int = 60

    @classmethod
    def from_env(
        cls,
        env: Optional[Mapping[str, str]] = None,
        dotenv: Optional[Path] = None,
    ) -> "Settings":
        merged = load_env_file(dotenv or PROJECT_ROOT / ".env")
        merged.update(os.environ if env is None else env)
        d = cls()

        def get(key: str, default):
            return merged.get(key, default)

        try:
            s = cls(
                gemini_api_key=str(get("GEMINI_API_KEY", d.gemini_api_key)).strip(),
                gemini_base_url=str(get("GEMINI_BASE_URL", d.gemini_base_url)).rstrip("/"),
                llm_model=str(get("LLM_MODEL", d.llm_model)),
                embedding_model=str(get("EMBEDDING_MODEL", d.embedding_model)),
                embedding_dimensions=int(get("EMBEDDING_DIMENSIONS", d.embedding_dimensions)),
                llm_timeout_s=float(get("LLM_TIMEOUT_S", d.llm_timeout_s)),
                llm_max_retries=int(get("LLM_MAX_RETRIES", d.llm_max_retries)),
                llm_temperature=float(get("LLM_TEMPERATURE", d.llm_temperature)),
                ollama_base_url=str(get("OLLAMA_BASE_URL", d.ollama_base_url)).rstrip("/"),
                db_path=_resolve(str(get("DB_PATH", d.db_path))),
                chroma_dir=_resolve(str(get("CHROMA_DIR", d.chroma_dir))),
                documents_dir=_resolve(str(get("DOCUMENTS_DIR", d.documents_dir))),
                exports_dir=_resolve(str(get("EXPORTS_DIR", d.exports_dir))),
                log_level=str(get("LOG_LEVEL", d.log_level)).upper(),
                chunk_size=int(get("CHUNK_SIZE", d.chunk_size)),
                chunk_overlap=int(get("CHUNK_OVERLAP", d.chunk_overlap)),
                retrieval_top_k=int(get("RETRIEVAL_TOP_K", d.retrieval_top_k)),
                max_plan_steps=int(get("MAX_PLAN_STEPS", d.max_plan_steps)),
                max_upload_mb=int(get("MAX_UPLOAD_MB", d.max_upload_mb)),
                study_start_hour=int(get("STUDY_START_HOUR", d.study_start_hour)),
                study_session_minutes=int(get("STUDY_SESSION_MINUTES", d.study_session_minutes)),
            )
        except ValueError as exc:
            raise ConfigurationError(f"Invalid numeric environment value: {exc}") from exc

        s.validate()
        return s

    def validate(self) -> None:
        if not self.gemini_base_url.startswith("https://"):
            raise ConfigurationError("GEMINI_BASE_URL must use HTTPS")
        if not self.llm_model.strip() or not self.embedding_model.strip():
            raise ConfigurationError("LLM_MODEL and EMBEDDING_MODEL must be non-empty")
        if not 1 <= self.embedding_dimensions <= 3072:
            raise ConfigurationError("EMBEDDING_DIMENSIONS must be between 1 and 3072")
        if self.llm_timeout_s <= 0:
            raise ConfigurationError("LLM_TIMEOUT_S must be > 0")
        if not 0 <= self.llm_max_retries <= 10:
            raise ConfigurationError("LLM_MAX_RETRIES must be between 0 and 10")
        if not 0.0 <= self.llm_temperature <= 2.0:
            raise ConfigurationError("LLM_TEMPERATURE must be between 0 and 2")
        if self.chunk_size < 100 or not 0 <= self.chunk_overlap < self.chunk_size:
            raise ConfigurationError("CHUNK_SIZE must be >=100 and 0 <= CHUNK_OVERLAP < CHUNK_SIZE")
        if self.retrieval_top_k < 1 or self.max_plan_steps < 1:
            raise ConfigurationError("RETRIEVAL_TOP_K and MAX_PLAN_STEPS must be >= 1")
        if not 0 <= self.study_start_hour <= 22 or not 15 <= self.study_session_minutes <= 240:
            raise ConfigurationError("STUDY_START_HOUR must be 0-22 and STUDY_SESSION_MINUTES 15-240")
        if self.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ConfigurationError(f"Invalid LOG_LEVEL {self.log_level!r}")

    def ensure_dirs(self) -> None:
        for p in (self.db_path.parent, self.chroma_dir, self.documents_dir, self.exports_dir):
            p.mkdir(parents=True, exist_ok=True)
