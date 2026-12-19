"""Create/upgrade the SQLite schema: `python scripts/initialize_db.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import Settings
from database.connection import Database


def main() -> int:
    settings = Settings.from_env()
    settings.ensure_dirs()
    applied = Database(settings.db_path).migrate()
    print(f"Database: {settings.db_path}")
    print("Applied migrations:", ", ".join(applied) if applied else "none (already up to date)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
