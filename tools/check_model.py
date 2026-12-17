"""Command-line wrapper for `otpu-check-model` (opentpu.llm.check_model)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from opentpu.llm.check_model import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
