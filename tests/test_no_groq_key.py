"""tests/test_no_groq_key.py — the API starts with no Groq key (local model only)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_api_imports_without_any_groq_key():
    # Set to empty rather than removed, so a developer's .env cannot fill them back in.
    env = {**os.environ, "GROQ_API_KEY": "", "GROQ_CSV_API_KEY": "", "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run(
        [sys.executable, "-c", "from file_processor import api; print('CSV', api.CSV_ENABLED)"],
        cwd=Path(__file__).resolve().parent.parent, env=env,
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
    )
    assert done.returncode == 0, done.stderr[-1500:]
    assert "CSV False" in done.stdout
