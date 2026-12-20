"""CLI wrapper around :func:`checks.detection.crop.crop_to_files`."""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from checks.detection.crop import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
