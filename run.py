"""Launch the app after validating configuration: `python run.py`."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from core.config import Settings
from core.exceptions import AppError


def main() -> int:
    try:
        Settings.from_env().ensure_dirs()
    except AppError as exc:
        print(f"Configuration error: {exc}")
        return 1
    return subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "main.py")]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
