"""Evaluation for the courtesy CRNN.

Implements the four Part-B grading metrics:

1. **Digit-level accuracy**: ``(1 - (I + D + S) / N) * 100``.
2. **% amounts with no errors**.
3. **% amounts with exactly one error**.
4. **% amounts with two or more errors**.

All counts are computed in the digit string space (digits ``0-9`` plus
``.`` and ``/``); CTC blank and PAD are stripped before scoring. We use
:func:`jiwer.process_characters` for the I / D / S decomposition – it
runs the same Levenshtein under the hood as our own
:func:`levenshtein_breakdown`, which is exercised in unit tests for
parity.

Note on the inference loop in :func:`predict_dataset`: PyTorch's CTC
target tensor is a *batch-local* concatenation, so the cursor that walks
``batch["labels"]`` MUST reset to zero on every batch. Reusing a
loader-global cursor reads off the end of the per-batch tensor, the GT
strings come back empty, and metric aggregation explodes downstream.

CLI usage::

    uv run python -m checks.recognition.courtesy.evaluate \\
        --checkpoint runs/courtesy/smoke/best.pt \\
        --manifest data/manifests/smoke.txt \\
        --out runs/courtesy/smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jiwer
import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[4]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from checks.recognition.courtesy.dataset import (  # noqa: E402
    CourtesyDataset,
    PreprocessConfig,
    collate_batch,
)
from checks.recognition.courtesy.loader import load_courtesy_model  # noqa: E402

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Edit-distance primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EditCounts:
    insertions: int
    deletions: int
    substitutions: int

    @property
    def total(self) -> int:
        return self.insertions + self.deletions + self.substitutions


def levenshtein_breakdown(reference: Sequence[Any], hypothesis: Sequence[Any]) -> EditCounts:
    """Levenshtein with explicit I / D / S counts.

    We backtrack through the DP table to attribute each unit of distance
    to insertion, deletion, or substitution. Used as a parity oracle in
    the test suite so that any future swap of the metric library is
    auditable.
    """

    n = len(reference)
    m = len(hypothesis)
    # dp[i][j] = edit distance of reference[:i] vs hypothesis[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],  # deletion
                    dp[i][j - 1],  # insertion
                    dp[i - 1][j - 1],  # substitution
                )

    ins = del_ = sub = 0
    i, j = n, m
    while i > 0 or j > 0:
        if (
            i > 0
            and j > 0
            and reference[i - 1] == hypothesis[j - 1]
            and dp[i][j] == dp[i - 1][j - 1]
        ):
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            sub += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            del_ += 1
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ins += 1
            j -= 1
        else:  # pragma: no cover – defensive
            raise RuntimeError(
                f"could not back-trace edit path at (i={i}, j={j}); dp matrix corrupted"
            )
    return EditCounts(insertions=ins, deletions=del_, substitutions=sub)


# ---------------------------------------------------------------------------
# Metric aggregation
# ---------------------------------------------------------------------------


@dataclass
class CourtesyMetrics:
    n_samples: int
    total_digits: int
    insertions: int
    deletions: int
    substitutions: int
    digit_accuracy: float  # 1 - (I+D+S)/N
    sequence_accuracy: float  # exact-match rate
    pct_zero_errors: float
    pct_one_error: float
    pct_two_plus_errors: float
    error_count_histogram: dict[int, int]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["error_count_histogram"] = {str(k): v for k, v in d["error_count_histogram"].items()}
        return d


def compute_metrics(references: Sequence[str], hypotheses: Sequence[str]) -> CourtesyMetrics:
    """Aggregate per-sample I/D/S counts into the Part-B metric table."""

    if len(references) != len(hypotheses):
        raise ValueError(
            f"reference / hypothesis length mismatch: {len(references)} vs {len(hypotheses)}"
        )

    ins = dels = subs = 0
    total_n = 0
    error_counts: list[int] = []
    sequence_correct = 0

    for ref, hyp in zip(references, hypotheses, strict=True):
        if ref == hyp:
            sequence_correct += 1
        # ``jiwer.process_characters`` rejects empty references. An empty
        # ref is exotic for courtesy amounts, but it can happen if the
        # gold ids degenerate to PAD-only after stripping; treat it as
        # ``len(hyp)`` insertions and move on.
        if not ref:
            per_ins = len(hyp)
            per_del = 0
            per_sub = 0
        else:
            result = jiwer.process_characters([ref], [hyp])
            per_ins = int(result.insertions)
            per_del = int(result.deletions)
            per_sub = int(result.substitutions)
        ins += per_ins
        dels += per_del
        subs += per_sub
        error_counts.append(per_ins + per_del + per_sub)
        total_n += len(ref)

    n_samples = len(references)
    digit_accuracy = 1.0 - (ins + dels + subs) / total_n if total_n > 0 else 0.0
    sequence_accuracy = sequence_correct / n_samples if n_samples else 0.0
    histogram = Counter(error_counts)
    zero = histogram.get(0, 0) / n_samples if n_samples else 0.0
    one = histogram.get(1, 0) / n_samples if n_samples else 0.0
    two_plus = sum(v for k, v in histogram.items() if k >= 2) / n_samples if n_samples else 0.0

    return CourtesyMetrics(
        n_samples=n_samples,
        total_digits=total_n,
        insertions=ins,
        deletions=dels,
        substitutions=subs,
        digit_accuracy=digit_accuracy,
        sequence_accuracy=sequence_accuracy,
        pct_zero_errors=zero,
        pct_one_error=one,
        pct_two_plus_errors=two_plus,
        error_count_histogram=dict(sorted(histogram.items())),
    )


# ---------------------------------------------------------------------------
# Inference loop
# ---------------------------------------------------------------------------


def predict_dataset(
    checkpoint: Path,
    dataset: CourtesyDataset,
    *,
    batch_size: int = 8,
    device: str = "cpu",
) -> tuple[list[str], list[str], list[str]]:
    """Return ``(check_ids, references, hypotheses)`` for every sample.

    The decode function comes from the architecture-aware loader, so
    both legacy CRNN (CTCVocab) and CRNN-character
    (CharacterCourtesyTokenizer) checkpoints produce the same string
    output here.
    """

    loaded = load_courtesy_model(checkpoint, map_location=device)
    model = loaded.model
    model.to(device)
    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=0,
    )

    check_ids: list[str] = []
    refs: list[str] = []
    hyps: list[str] = []
    for batch in loader:
        images = batch["images"].to(device)
        with torch.no_grad():
            logits = model(images)
        decoded_batches = model.greedy_decode(logits)

        # ``labels`` is a batch-local concatenation, so the cursor must
        # reset on every batch — not accumulate across the whole loader.
        labels = batch["labels"].cpu().tolist()
        lengths = batch["label_lengths"].cpu().tolist()
        cursor = 0
        for i, ctc_ids in enumerate(decoded_batches):
            length = int(lengths[i])
            ref_ids = labels[cursor : cursor + length]
            cursor += length
            check_ids.append(batch["check_ids"][i])
            refs.append(loaded.decode(ref_ids))
            hyps.append(loaded.decode(ctc_ids))
    return check_ids, refs, hyps


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def evaluate_checkpoint(
    checkpoint: Path,
    manifest: Path,
    out_dir: Path,
    *,
    crops_dir: Path | None = None,
    batch_size: int = 8,
    device: str = "cpu",
    image_height: int | None = None,
    max_width: int | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Peek at architecture so we can pick the right tokenizer + geometry
    # without forcing the caller to know which checkpoint they have.
    loaded = load_courtesy_model(checkpoint, map_location=device)
    image_height = image_height if image_height is not None else loaded.image_height
    max_width = max_width if max_width is not None else loaded.max_width
    char_tokenizer = None
    if loaded.architecture == "crnn_character":
        from checks.data.audit import project_paths
        from checks.data.char_tokenizer import CharacterCourtesyTokenizer

        char_tokenizer = CharacterCourtesyTokenizer.load(
            project_paths()["manifests"] / "courtesy_char_vocab.json"
        )
    dataset = CourtesyDataset(
        manifest,
        crops_dir=crops_dir,
        augment=False,
        preprocess=PreprocessConfig(image_height=image_height, max_width=max_width),
        char_tokenizer=char_tokenizer,
    )
    check_ids, refs, hyps = predict_dataset(
        checkpoint, dataset, batch_size=batch_size, device=device
    )
    metrics = compute_metrics(refs, hyps)

    report = {
        "checkpoint": str(checkpoint),
        "manifest": str(manifest),
        "crops_dir": str(crops_dir) if crops_dir else None,
        "metrics": metrics.to_dict(),
        "samples": [
            {"check_id": cid, "reference": ref, "hypothesis": hyp}
            for cid, ref, hyp in zip(check_ids, refs, hyps, strict=True)
        ],
    }
    json_path = out_dir / "eval_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("wrote %s", json_path)
    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output directory; defaults to the checkpoint's parent",
    )
    parser.add_argument(
        "--crops-dir",
        type=Path,
        default=None,
        help="if set, load courtesy crops from this directory instead of GT-cropping",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--image-height",
        type=int,
        default=None,
        help="override the architecture default (crnn=32, crnn_character=140)",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=None,
        help="override the architecture default (crnn=256, crnn_character=768)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    out_dir = args.out or args.checkpoint.parent
    report = evaluate_checkpoint(
        args.checkpoint,
        args.manifest,
        out_dir,
        crops_dir=args.crops_dir,
        batch_size=args.batch_size,
        device=args.device,
        image_height=args.image_height,
        max_width=args.max_width,
    )
    print(json.dumps(report["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
