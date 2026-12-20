"""Reconcile, audit, and split the bank-check label set.

This module discovers every check id present on disk, reports per-id
coverage across the five label types, persists the report as a CSV under
``data/manifests/``, and produces deterministic train / val / smoke splits
restricted to the *fully-labelled* set (all five labels present).

It is the only place that walks ``CheckImages/`` and ``NLP-Project/`` and
should be the single source of truth for "what label exists for this
check?" elsewhere in the codebase.

Run it via :mod:`scripts.build_manifests`.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

import numpy as np

from .tokenizers import (
    CourtesyTokenizer,
    LegalTokenizer,
    canonical_id,
    iter_label_file,
    legal_subtokenize,
    parse_courtesy_raw_line,
    parse_courtesy_tokenized_line,
    parse_legal_raw_line,
    parse_legal_tokenized_line,
)

T = TypeVar("T")

LABEL_TYPES: tuple[str, ...] = (
    "bbox",
    "courtesy_raw",
    "courtesy_tokenized",
    "legal_raw",
    "legal_tokenized",
)

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Paths (resolved against the repo root)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def project_paths(root: Path | None = None) -> dict[str, Path]:
    base = root if root is not None else PROJECT_ROOT
    return {
        "images": base / "CheckImages",
        "test_images": base / "CheckImages-Test",
        "bbox": base / "NLP-Project" / "BoundingBoxes",
        "courtesy_raw": base / "NLP-Project" / "CourtesyAmounts_raw",
        "courtesy_tok": base / "NLP-Project" / "CourtesyAmounts",
        "legal_raw": base / "NLP-Project" / "LegalAmounts_raw_text",
        "legal_tok": base / "NLP-Project" / "LegalAmounts_tokenized",
        "manifests": base / "data" / "manifests",
    }


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class CheckRecord:
    """All known information about a single check id."""

    check_id: str
    bbox_path: Path | None = None
    courtesy_raw: str | None = None
    courtesy_tokens: list[int | str] | None = None
    legal_raw: str | None = None
    legal_tokens: list[str] | None = None

    def has(self, label: str) -> bool:
        if label == "bbox":
            return self.bbox_path is not None
        if label == "courtesy_raw":
            return self.courtesy_raw is not None
        if label == "courtesy_tokenized":
            return self.courtesy_tokens is not None
        if label == "legal_raw":
            return self.legal_raw is not None
        if label == "legal_tokenized":
            return self.legal_tokens is not None
        raise KeyError(f"unknown label type {label!r}")

    def fully_labelled(self) -> bool:
        return all(self.has(label) for label in LABEL_TYPES)


@dataclass
class AuditSummary:
    """Aggregate counts produced by :func:`build_audit`."""

    total_check_ids: int
    counts_per_label: dict[str, int] = field(default_factory=dict)
    fully_labelled: int = 0
    partial: int = 0
    missing_bbox_ids: list[str] = field(default_factory=list)
    missing_courtesy_raw_ids: list[str] = field(default_factory=list)
    inconsistent_courtesy_ids: list[str] = field(default_factory=list)
    clean_fully_labelled: int = 0


def find_courtesy_inconsistencies(records: dict[str, CheckRecord]) -> list[str]:
    """Return ids whose courtesy raw and gold tokenised forms disagree."""

    tok = CourtesyTokenizer()
    bad: list[str] = []
    for cid in sorted(records):
        rec = records[cid]
        if rec.courtesy_raw is None or rec.courtesy_tokens is None:
            continue
        ours = tok.encode(rec.courtesy_raw)
        try:
            gold = CourtesyTokenizer.from_course_tokens(rec.courtesy_tokens)
        except ValueError:
            bad.append(cid)
            continue
        if ours != gold:
            bad.append(cid)
    return bad


# ---------------------------------------------------------------------------
# Discovery + parsing
# ---------------------------------------------------------------------------


def _iter_image_ids(images_dir: Path) -> Iterator[str]:
    if not images_dir.is_dir():
        return
    for path in sorted(images_dir.iterdir()):
        if path.suffix.lower() in {".tif", ".tiff"}:
            try:
                yield canonical_id(path.name)
            except ValueError:
                LOGGER.warning("could not canonicalise %s", path.name)


def _load_bboxes(bbox_dir: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if not bbox_dir.is_dir():
        return out
    for path in sorted(bbox_dir.iterdir()):
        if path.suffix.lower() == ".txt":
            try:
                out[canonical_id(path.name)] = path
            except ValueError:
                LOGGER.warning("skipping bbox file with unparseable name %s", path.name)
    return out


def _load_batched(
    folder: Path,
    parser: Callable[[str], tuple[str, T]],
    label_name: str,
) -> dict[str, T]:
    """Parse every ``.txt`` file in ``folder`` using ``parser`` per line."""

    out: dict[str, T] = {}
    if not folder.is_dir():
        return out
    for batch in sorted(folder.iterdir()):
        if batch.suffix.lower() != ".txt":
            continue
        for raw_line in iter_label_file(batch):
            try:
                check_id, payload = parser(raw_line)
            except (ValueError, SyntaxError) as exc:
                LOGGER.warning(
                    "%s: could not parse line %r (%s)",
                    batch.name,
                    raw_line.rstrip(),
                    exc,
                )
                continue
            if check_id in out:
                LOGGER.warning(
                    "%s: duplicate id %s in %s (overwriting)",
                    label_name,
                    check_id,
                    batch.name,
                )
            out[check_id] = payload
    return out


def load_all_records(paths: dict[str, Path] | None = None) -> dict[str, CheckRecord]:
    paths = paths or project_paths()
    records: dict[str, CheckRecord] = {}

    for check_id in _iter_image_ids(paths["images"]):
        records[check_id] = CheckRecord(check_id=check_id)

    for check_id, bbox_path in _load_bboxes(paths["bbox"]).items():
        records.setdefault(check_id, CheckRecord(check_id=check_id)).bbox_path = bbox_path

    for check_id, raw_amount in _load_batched(
        paths["courtesy_raw"], parse_courtesy_raw_line, "courtesy_raw"
    ).items():
        records.setdefault(check_id, CheckRecord(check_id=check_id)).courtesy_raw = raw_amount

    for check_id, tok_list in _load_batched(
        paths["courtesy_tok"], parse_courtesy_tokenized_line, "courtesy_tok"
    ).items():
        records.setdefault(check_id, CheckRecord(check_id=check_id)).courtesy_tokens = list(
            tok_list
        )

    for check_id, raw_text in _load_batched(
        paths["legal_raw"], parse_legal_raw_line, "legal_raw"
    ).items():
        records.setdefault(check_id, CheckRecord(check_id=check_id)).legal_raw = raw_text

    for check_id, sub_tokens in _load_batched(
        paths["legal_tok"], parse_legal_tokenized_line, "legal_tok"
    ).items():
        records.setdefault(check_id, CheckRecord(check_id=check_id)).legal_tokens = list(sub_tokens)

    return records


# ---------------------------------------------------------------------------
# Audit reporting
# ---------------------------------------------------------------------------


def write_audit_report(records: dict[str, CheckRecord], csv_path: Path) -> AuditSummary:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary = AuditSummary(total_check_ids=len(records))

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["check_id", *LABEL_TYPES])
        for check_id in sorted(records):
            rec = records[check_id]
            row = [check_id]
            for label in LABEL_TYPES:
                present = rec.has(label)
                row.append("1" if present else "0")
                if present:
                    summary.counts_per_label[label] = summary.counts_per_label.get(label, 0) + 1
            writer.writerow(row)
            if rec.fully_labelled():
                summary.fully_labelled += 1
            else:
                summary.partial += 1
            if not rec.has("bbox") and rec.has("legal_raw"):
                # Image+labels exist but bbox is missing — flag explicitly.
                summary.missing_bbox_ids.append(check_id)

    for check_id, rec in records.items():
        if rec.has("courtesy_tokenized") and not rec.has("courtesy_raw"):
            summary.missing_courtesy_raw_ids.append(check_id)
    summary.missing_bbox_ids.sort()
    summary.missing_courtesy_raw_ids.sort()

    summary.inconsistent_courtesy_ids = find_courtesy_inconsistencies(records)
    bad = set(summary.inconsistent_courtesy_ids)
    summary.clean_fully_labelled = sum(
        1 for cid, rec in records.items() if rec.fully_labelled() and cid not in bad
    )

    return summary


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------


def _length_bucket(length: int) -> str:
    """Rough bucket used to stratify the splits."""

    if length <= 4:
        return "short"
    if length <= 8:
        return "medium"
    return "long"


def _stratified_indices(
    keys: list[str],
    bucket_fn: Callable[[str], str],
    val_fraction: float,
    rng: np.random.Generator,
) -> tuple[list[str], list[str]]:
    buckets: dict[str, list[str]] = {}
    for key in sorted(keys):
        buckets.setdefault(bucket_fn(key), []).append(key)

    train: list[str] = []
    val: list[str] = []
    for bucket_name in sorted(buckets):
        ids = buckets[bucket_name]
        rng.shuffle(ids)
        cut = max(1, int(round(len(ids) * val_fraction))) if len(ids) > 1 else 0
        val.extend(ids[:cut])
        train.extend(ids[cut:])

    train.sort()
    val.sort()
    return train, val


def build_splits(
    records: dict[str, CheckRecord],
    out_dir: Path,
    seed: int = 42,
    val_fraction: float = 0.10,
    smoke_size: int = 16,
) -> dict[str, list[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)

    bad = set(find_courtesy_inconsistencies(records))
    fully = sorted(cid for cid, rec in records.items() if rec.fully_labelled() and cid not in bad)
    if not fully:
        raise RuntimeError("no fully-labelled checks found; cannot build splits")

    legal_lengths: dict[str, int] = {cid: len(records[cid].legal_tokens or []) for cid in fully}

    def legal_bucket(cid: str) -> str:
        return _length_bucket(legal_lengths[cid])

    rng = np.random.default_rng(seed)
    train, val = _stratified_indices(fully, legal_bucket, val_fraction, rng)

    # Smoke set: sample stratified across the same buckets so smoke tests
    # see the full distribution shape, not just one bucket.
    smoke_rng = np.random.default_rng(seed + 1)
    bucket_to_ids: dict[str, list[str]] = {}
    for cid in fully:
        bucket_to_ids.setdefault(legal_bucket(cid), []).append(cid)
    bucket_names = sorted(bucket_to_ids)
    per_bucket = max(1, smoke_size // len(bucket_names))
    smoke: list[str] = []
    for name in bucket_names:
        ids = list(bucket_to_ids[name])
        smoke_rng.shuffle(ids)
        smoke.extend(ids[:per_bucket])
    # Top up if we are short of `smoke_size`, draw from the largest bucket.
    if len(smoke) < smoke_size:
        leftovers = [cid for cid in fully if cid not in smoke]
        smoke_rng.shuffle(leftovers)
        smoke.extend(leftovers[: smoke_size - len(smoke)])
    smoke = sorted(smoke[:smoke_size])

    splits = {"train": train, "val": val, "smoke": smoke}
    for name, ids in splits.items():
        (out_dir / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    return splits


# ---------------------------------------------------------------------------
# Vocab helpers
# ---------------------------------------------------------------------------


def build_legal_vocab(records: dict[str, CheckRecord]) -> LegalTokenizer:
    """Fit a :class:`LegalTokenizer` on the union of every gold sub-token list."""

    def _iter() -> Iterable[list[str]]:
        for rec in records.values():
            if rec.legal_tokens is not None:
                yield rec.legal_tokens

    return LegalTokenizer.fit(_iter())


# ---------------------------------------------------------------------------
# Tokenizer ↔ gold consistency
# ---------------------------------------------------------------------------


@dataclass
class LegalConsistency:
    matched: int = 0
    mismatched: int = 0
    examples: list[tuple[str, list[str], list[str]]] = field(default_factory=list)


def compare_legal_tokenization(
    records: dict[str, CheckRecord], max_examples: int = 5
) -> LegalConsistency:
    out = LegalConsistency()
    for cid in sorted(records):
        rec = records[cid]
        if rec.legal_raw is None or rec.legal_tokens is None:
            continue
        ours = legal_subtokenize(rec.legal_raw)
        if ours == rec.legal_tokens:
            out.matched += 1
        else:
            out.mismatched += 1
            if len(out.examples) < max_examples:
                out.examples.append((cid, ours, rec.legal_tokens))
    return out
