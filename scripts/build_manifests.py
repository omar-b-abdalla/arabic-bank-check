"""Generate the audit report, legal vocab, and train / val / smoke manifests.

Idempotent: every output is overwritten with deterministic content (seeded
splits, sorted vocab). Run from the repo root::

    uv run python scripts/build_manifests.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Allow running as a script without installing the package.
_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from checks.data.audit import (  # noqa: E402  (sys.path mutation above)
    build_legal_vocab,
    build_splits,
    compare_legal_tokenization,
    load_all_records,
    project_paths,
    write_audit_report,
)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logger = logging.getLogger("build_manifests")
    paths = project_paths()
    manifests = paths["manifests"]
    manifests.mkdir(parents=True, exist_ok=True)

    logger.info("loading records from %s", paths["images"])
    records = load_all_records(paths)
    logger.info("discovered %d unique check ids", len(records))

    audit_csv = manifests / "audit_report.csv"
    summary = write_audit_report(records, audit_csv)
    logger.info("wrote %s", audit_csv)
    for label, count in sorted(summary.counts_per_label.items()):
        logger.info("  %s: %d / %d", label, count, summary.total_check_ids)
    logger.info(
        "fully labelled: %d, partial: %d, total: %d",
        summary.fully_labelled,
        summary.partial,
        summary.total_check_ids,
    )
    if summary.missing_bbox_ids:
        logger.info("checks missing bbox label: %s", summary.missing_bbox_ids)
    if summary.missing_courtesy_raw_ids:
        logger.info(
            "checks with tokenised but no raw courtesy: %d (e.g. %s)",
            len(summary.missing_courtesy_raw_ids),
            summary.missing_courtesy_raw_ids[:5],
        )
    if summary.inconsistent_courtesy_ids:
        logger.info(
            "checks with raw / tokenised courtesy disagreement (excluded from splits): %s",
            summary.inconsistent_courtesy_ids,
        )
    logger.info("clean fully-labelled (used for splits): %d", summary.clean_fully_labelled)

    vocab_path = manifests / "legal_vocab.json"
    legal_tok = build_legal_vocab(records)
    legal_tok.save(vocab_path)
    logger.info("wrote %s with %d sub-tokens", vocab_path, legal_tok.vocab_size)

    consistency = compare_legal_tokenization(records)
    logger.info(
        "legal tokeniser vs gold: matched=%d, mismatched=%d",
        consistency.matched,
        consistency.mismatched,
    )

    splits = build_splits(records, manifests)
    for name, ids in splits.items():
        logger.info("%s split: %d ids", name, len(ids))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
