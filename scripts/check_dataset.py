"""Verify the on-disk dataset layout and report counts and known inconsistencies.

Run from the project root:

    uv run python scripts/check_dataset.py

The script does not modify anything – it walks ``CheckImages/``,
``CheckImages-Test/``, and ``NLP-Project/`` and prints a summary so we can
detect missing files (e.g., the bounding box for ``ac00048.tif``) before
training. Exit code is ``0`` if every required folder is present, ``1``
otherwise; flagged inconsistencies do **not** fail the run because they are
already part of the course-provided data.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_DIRS = {
    "CheckImages": PROJECT_ROOT / "CheckImages",
    "CheckImages-Test": PROJECT_ROOT / "CheckImages-Test",
    "NLP-Project": PROJECT_ROOT / "NLP-Project",
}

NLP_SUBDIRS = {
    "BoundingBoxes": PROJECT_ROOT / "NLP-Project" / "BoundingBoxes",
    "CourtesyAmounts_raw": PROJECT_ROOT / "NLP-Project" / "CourtesyAmounts_raw",
    "CourtesyAmounts": PROJECT_ROOT / "NLP-Project" / "CourtesyAmounts",
    "LegalAmounts_raw_text": PROJECT_ROOT / "NLP-Project" / "LegalAmounts_raw_text",
    "LegalAmounts_tokenized": PROJECT_ROOT / "NLP-Project" / "LegalAmounts_tokenized",
}

EXPECTED_TRAIN_IMAGES = 1800
EXPECTED_TEST_IMAGES = 600
EXPECTED_BBOXES = 1800  # one per train image
EXPECTED_BATCH_FILES = 24  # raw and tokenised batch files


def _count(path: Path, suffix: str | None = None) -> int:
    if not path.is_dir():
        return -1
    if suffix is None:
        return sum(1 for _ in path.iterdir() if _.is_file())
    return sum(1 for _ in path.iterdir() if _.is_file() and _.name.endswith(suffix))


def _missing_bboxes(images_dir: Path, bbox_dir: Path) -> list[str]:
    if not images_dir.is_dir() or not bbox_dir.is_dir():
        return []
    image_stems = {p.stem for p in images_dir.iterdir() if p.suffix.lower() == ".tif"}
    bbox_stems = {p.stem for p in bbox_dir.iterdir() if p.suffix.lower() == ".txt"}
    return sorted(image_stems - bbox_stems)


def main() -> int:
    print(f"Project root: {PROJECT_ROOT}")
    print("=" * 72)

    missing_required: list[str] = []
    for label, path in REQUIRED_DIRS.items():
        present = path.is_dir()
        status = "OK " if present else "MISSING"
        print(f"[{status}] {label:<20s} {path}")
        if not present:
            missing_required.append(label)

    print("-" * 72)
    print("Counts:")
    train_count = _count(REQUIRED_DIRS["CheckImages"], ".tif")
    test_count = _count(REQUIRED_DIRS["CheckImages-Test"], ".tif")
    print(f"  CheckImages/        {train_count:>5} .tif (expected {EXPECTED_TRAIN_IMAGES})")
    print(f"  CheckImages-Test/   {test_count:>5} .tif (expected {EXPECTED_TEST_IMAGES})")

    for label, path in NLP_SUBDIRS.items():
        suffix = ".txt"
        count = _count(path, suffix)
        print(f"  NLP-Project/{label}/ {count:>5} {suffix}")

    print("-" * 72)
    print("Known inconsistencies:")

    bbox_count = _count(NLP_SUBDIRS["BoundingBoxes"], ".txt")
    if bbox_count != EXPECTED_BBOXES:
        missing = _missing_bboxes(REQUIRED_DIRS["CheckImages"], NLP_SUBDIRS["BoundingBoxes"])
        delta = EXPECTED_BBOXES - bbox_count
        print(
            f"  - BoundingBoxes has {bbox_count}/{EXPECTED_BBOXES} files "
            f"(short by {delta}). Missing labels for: {missing}"
        )
    else:
        print("  - BoundingBoxes: full coverage.")

    raw_count = _count(NLP_SUBDIRS["CourtesyAmounts_raw"], ".txt")
    if raw_count != EXPECTED_BATCH_FILES:
        delta = EXPECTED_BATCH_FILES - raw_count
        print(
            f"  - CourtesyAmounts_raw has {raw_count}/{EXPECTED_BATCH_FILES} batch files "
            f"(short by {delta}). The tokenised CourtesyAmounts/ folder is the "
            f"authoritative source until the raw files are restored."
        )
    else:
        print("  - CourtesyAmounts_raw: full coverage.")

    print("=" * 72)

    if missing_required:
        print(f"FAIL: missing required folders: {missing_required}")
        return 1

    print("OK: all required folders present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
