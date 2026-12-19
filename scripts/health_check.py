"""Verify config, database, Ollama connectivity and models: `python scripts/health_check.py`.
Exit code 0 = everything OK. Never prints secrets."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import Settings
from core.exceptions import AppError
from database.connection import Database


def main() -> int:
    ok = True
    try:
        s = Settings.from_env()
        print(f"[ok] config (model={s.llm_model}, embeddings={s.embedding_model}, ollama={s.ollama_base_url})")
    except AppError as exc:
        print(f"[FAIL] config: {exc}"); return 1
    try:
        s.ensure_dirs(); Database(s.db_path).migrate()
        print(f"[ok] database at {s.db_path}")
    except Exception as exc:
        print(f"[FAIL] database: {exc}"); ok = False
    try:
        from core.llm import OllamaClient       # needs pydantic + requests
        OllamaClient(s).ensure_ready()
        print("[ok] Ollama reachable; chat and embedding models installed")
    except ImportError as exc:
        print(f"[FAIL] dependencies missing: {exc}. Run: pip install -r requirements.txt"); ok = False
    except AppError as exc:
        print(f"[FAIL] ollama: {exc}"); ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
