"""Data validation for the cloud campaign gate.

Produces, in order:

1. A 30-panel grid of fully-labelled checks with bboxes overlaid and
   labels printed below (``reports/figures/data_validation_grid.png``).
2. Per-batch bbox statistics — mean/stddev of area, aspect ratio,
   centroid per class. Saved as a small-multiples figure
   (``reports/figures/per_batch_bbox_stats.png``) and a CSV
   (``data/manifests/per_batch_stats.csv``).
3. Per-batch sequence length statistics for both label streams
   (``reports/figures/per_batch_sequence_lengths.png``).
4. Ten spot-transcription folders for the operator to check by hand,
   under ``reports/figures/spot_transcription/<check_id>/``.

After the four passes the script enforces the abort criteria laid out
in the Session 6.5 prompt and prints a clear PROCEED / ABORT verdict
(non-zero exit on abort).

The batches we treat as one-annotator-per-batch come from
``NLP-Project/LegalAmounts_raw_text/`` because that folder has full
coverage and is easy to parse with the existing line parser.

Run from the repo root::

    uv run python scripts/validate_data.py
"""

from __future__ import annotations

import csv
import logging
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from checks.data.audit import load_all_records, project_paths  # noqa: E402
from checks.data.dataset import parse_bbox_file  # noqa: E402
from checks.data.tokenizers import (  # noqa: E402
    iter_label_file,
    parse_legal_raw_line,
)

LOGGER = logging.getLogger(__name__)

PATHS = project_paths()
LEGAL_RAW_DIR = PATHS["legal_raw"]
IMAGES_DIR = PATHS["images"]
BBOX_DIR = PATHS["bbox"]

OUT_FIG_DIR = REPO / "reports" / "figures"
OUT_SPOT_DIR = OUT_FIG_DIR / "spot_transcription"
OUT_GRID_PATH = OUT_FIG_DIR / "data_validation_grid.png"
OUT_BBOX_STATS_FIG = OUT_FIG_DIR / "per_batch_bbox_stats.png"
OUT_SEQLEN_FIG = OUT_FIG_DIR / "per_batch_sequence_lengths.png"
OUT_BATCH_CSV = REPO / "data" / "manifests" / "per_batch_stats.csv"

CLASS_NAMES = {0: "legal_amount", 1: "courtesy_amount"}
CLASS_COLORS = {0: "#2ca02c", 1: "#d62728"}  # green / red

GRID_SEED = 42
SPOT_SEED = 43
N_GRID = 30
N_SPOT = 10


# ---------------------------------------------------------------------------
# Per-batch index built from LegalAmounts_raw_text/
# ---------------------------------------------------------------------------


def build_batch_index() -> dict[str, str]:
    """``check_id → batch_name`` from the legal-raw batch files.

    Uses the file name (without ``.txt``) as the batch identifier, with
    surrounding spaces collapsed (the ``1010 - 1110.txt`` naming gets
    normalised to ``1010-1110``).
    """

    index: dict[str, str] = {}
    if not LEGAL_RAW_DIR.is_dir():
        raise SystemExit(f"missing {LEGAL_RAW_DIR}")
    for batch_path in sorted(LEGAL_RAW_DIR.iterdir()):
        if batch_path.suffix.lower() != ".txt":
            continue
        batch_name = batch_path.stem.replace(" ", "")
        for line in iter_label_file(batch_path):
            try:
                check_id, _ = parse_legal_raw_line(line)
            except ValueError:
                continue
            index[check_id] = batch_name
    return index


# ---------------------------------------------------------------------------
# Per-image bbox statistics
# ---------------------------------------------------------------------------


@dataclass
class BoxStats:
    """Per-(batch, class) accumulator."""

    batch: str
    class_id: int
    n: int = 0
    areas: list[float] = field(default_factory=list)
    aspects: list[float] = field(default_factory=list)
    xs: list[float] = field(default_factory=list)
    ys: list[float] = field(default_factory=list)


def collect_bbox_stats(
    batch_index: dict[str, str],
) -> dict[tuple[str, int], BoxStats]:
    """Walk every check, record area / aspect / centroid per (batch, class)."""

    out: dict[tuple[str, int], BoxStats] = {}
    for cid, batch in batch_index.items():
        bbox_path = BBOX_DIR / f"{cid}.txt"
        if not bbox_path.exists():
            continue
        for box in parse_bbox_file(bbox_path):
            key = (batch, box.class_id)
            stats = out.setdefault(key, BoxStats(batch=batch, class_id=box.class_id))
            stats.n += 1
            stats.areas.append(box.width * box.height)
            stats.aspects.append(box.width / max(box.height, 1e-6))
            stats.xs.append(box.x_center)
            stats.ys.append(box.y_center)
    return out


def write_batch_csv(stats: dict[tuple[str, int], BoxStats], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def _stat_row(s: BoxStats) -> dict[str, float | str]:
        return {
            "batch": s.batch,
            "class_id": s.class_id,
            "class_name": CLASS_NAMES[s.class_id],
            "n_boxes": s.n,
            "area_mean": float(np.mean(s.areas)) if s.areas else 0.0,
            "area_std": float(np.std(s.areas)) if s.areas else 0.0,
            "aspect_mean": float(np.mean(s.aspects)) if s.aspects else 0.0,
            "aspect_std": float(np.std(s.aspects)) if s.aspects else 0.0,
            "x_center_mean": float(np.mean(s.xs)) if s.xs else 0.0,
            "y_center_mean": float(np.mean(s.ys)) if s.ys else 0.0,
        }

    rows = sorted(stats.values(), key=lambda s: (s.batch, s.class_id))
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "batch",
                "class_id",
                "class_name",
                "n_boxes",
                "area_mean",
                "area_std",
                "aspect_mean",
                "aspect_std",
                "x_center_mean",
                "y_center_mean",
            ],
        )
        writer.writeheader()
        for s in rows:
            writer.writerow(_stat_row(s))


# ---------------------------------------------------------------------------
# Sequence-length statistics
# ---------------------------------------------------------------------------


def collect_sequence_lengths(
    batch_index: dict[str, str], records: dict[str, object]
) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """Returns ``(legal_lens_per_batch, courtesy_lens_per_batch)``."""

    legal: dict[str, list[int]] = defaultdict(list)
    courtesy: dict[str, list[int]] = defaultdict(list)
    for cid, batch in batch_index.items():
        rec = records.get(cid)
        if rec is None:
            continue
        legal_tokens = getattr(rec, "legal_tokens", None)
        courtesy_tokens = getattr(rec, "courtesy_tokens", None)
        if legal_tokens is not None:
            legal[batch].append(len(legal_tokens))
        if courtesy_tokens is not None:
            # The gold list is "[10, ...digits..., 10]"; report the
            # digit count = total − 2 to match the assignment metric N.
            courtesy[batch].append(max(0, len(courtesy_tokens) - 2))
    return legal, courtesy


# ---------------------------------------------------------------------------
# Visual grid of 30 fully-labelled checks
# ---------------------------------------------------------------------------


def _draw_check_panel(
    ax: plt.Axes,
    check_id: str,
    image_path: Path,
    bbox_path: Path,
    courtesy_raw: str | None,
    legal_raw: str | None,
) -> None:
    with Image.open(image_path) as im:
        im.load()
        rgb = im.convert("RGB")
    ax.imshow(rgb, cmap="gray")
    w, h = rgb.width, rgb.height
    for box in parse_bbox_file(bbox_path):
        x0, y0, x1, y1 = box.to_xyxy(w, h)
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor=CLASS_COLORS[box.class_id],
                lw=2,
            )
        )
    courtesy_label = courtesy_raw or "<no courtesy raw>"
    legal_label = (legal_raw or "<no legal raw>")[:80]
    ax.set_title(
        f"{check_id}\nC: {courtesy_label}    L: {legal_label}",
        fontsize=7,
    )
    ax.axis("off")


def render_grid(records: dict[str, object], n: int = N_GRID, seed: int = GRID_SEED) -> list[str]:
    rng = np.random.default_rng(seed)
    fully_labelled = sorted(
        cid
        for cid, rec in records.items()
        if all(
            getattr(rec, fld, None) is not None
            for fld in ("bbox_path", "courtesy_raw", "courtesy_tokens", "legal_raw", "legal_tokens")
        )
        and (IMAGES_DIR / f"{cid}.tif").exists()
    )
    if len(fully_labelled) < n:
        raise RuntimeError(f"only {len(fully_labelled)} fully-labelled checks; need ≥ {n}")

    chosen = rng.choice(np.array(fully_labelled), size=n, replace=False).tolist()

    cols = 5
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(22, 3.0 * rows))
    if rows == 1:
        axes = np.array([axes])

    for ax, cid in zip(axes.flat, chosen, strict=False):
        rec = records[cid]
        _draw_check_panel(
            ax,
            cid,
            IMAGES_DIR / f"{cid}.tif",
            rec.bbox_path,
            getattr(rec, "courtesy_raw", None),
            getattr(rec, "legal_raw", None),
        )
    # Hide any unused axes when the grid isn't a multiple of cols.
    for ax in list(axes.flat)[len(chosen) :]:
        ax.axis("off")

    fig.tight_layout()
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_GRID_PATH, dpi=110)
    plt.close(fig)
    LOGGER.info("wrote %s with %d panels", OUT_GRID_PATH, n)
    return chosen


# ---------------------------------------------------------------------------
# Per-batch bbox stats figure
# ---------------------------------------------------------------------------


def render_bbox_stats(stats: dict[tuple[str, int], BoxStats]) -> None:
    batches = sorted({b for (b, _) in stats})
    metrics = ("area_mean", "aspect_mean", "x_center_mean", "y_center_mean")
    fig, axes = plt.subplots(len(metrics), 1, figsize=(13, 12), sharex=True)

    for ax, metric in zip(axes, metrics, strict=True):
        for class_id, color in CLASS_COLORS.items():
            ys: list[float] = []
            for batch in batches:
                s = stats.get((batch, class_id))
                if s is None or not s.areas:
                    ys.append(np.nan)
                    continue
                if metric == "area_mean":
                    ys.append(float(np.mean(s.areas)))
                elif metric == "aspect_mean":
                    ys.append(float(np.mean(s.aspects)))
                elif metric == "x_center_mean":
                    ys.append(float(np.mean(s.xs)))
                else:
                    ys.append(float(np.mean(s.ys)))
            ax.plot(batches, ys, marker="o", color=color, label=CLASS_NAMES[class_id])
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("batch (annotator)")
    for label in axes[-1].get_xticklabels():
        label.set_rotation(60)
        label.set_ha("right")
    fig.tight_layout()
    fig.savefig(OUT_BBOX_STATS_FIG, dpi=110)
    plt.close(fig)
    LOGGER.info("wrote %s", OUT_BBOX_STATS_FIG)


# ---------------------------------------------------------------------------
# Sequence length figure
# ---------------------------------------------------------------------------


def render_sequence_lengths(
    legal: dict[str, list[int]], courtesy: dict[str, list[int]]
) -> tuple[set[str], set[str]]:
    batches = sorted(set(legal) | set(courtesy))
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)

    legal_means = np.array([np.mean(legal.get(b, [0])) for b in batches])
    courtesy_means = np.array([np.mean(courtesy.get(b, [0])) for b in batches])
    legal_global = float(np.nanmean(legal_means))
    courtesy_global = float(np.nanmean(courtesy_means))

    legal_flag = {
        b
        for b, m in zip(batches, legal_means, strict=True)
        if m > 0 and (m > 2 * legal_global or m < legal_global / 2)
    }
    courtesy_flag = {
        b
        for b, m in zip(batches, courtesy_means, strict=True)
        if m > 0 and (m > 2 * courtesy_global or m < courtesy_global / 2)
    }

    axes[0].bar(batches, legal_means, color="steelblue")
    axes[0].axhline(legal_global, color="black", linestyle="--", lw=1, label="global mean")
    axes[0].set_ylabel("legal subtoken length (mean)")
    axes[0].legend(fontsize=8)
    for b in legal_flag:
        idx = batches.index(b)
        axes[0].axvspan(idx - 0.4, idx + 0.4, color="red", alpha=0.18)

    axes[1].bar(batches, courtesy_means, color="seagreen")
    axes[1].axhline(courtesy_global, color="black", linestyle="--", lw=1, label="global mean")
    axes[1].set_ylabel("courtesy digit length (mean)")
    axes[1].legend(fontsize=8)
    for b in courtesy_flag:
        idx = batches.index(b)
        axes[1].axvspan(idx - 0.4, idx + 0.4, color="red", alpha=0.18)

    axes[1].set_xlabel("batch (annotator)")
    for label in axes[1].get_xticklabels():
        label.set_rotation(60)
        label.set_ha("right")
    fig.tight_layout()
    fig.savefig(OUT_SEQLEN_FIG, dpi=110)
    plt.close(fig)
    LOGGER.info("wrote %s", OUT_SEQLEN_FIG)
    return legal_flag, courtesy_flag


# ---------------------------------------------------------------------------
# Spot-transcription folders
# ---------------------------------------------------------------------------


def render_spot_transcription(
    records: dict[str, object],
    *,
    exclude: Iterable[str],
    n: int = N_SPOT,
    seed: int = SPOT_SEED,
) -> list[str]:
    rng = np.random.default_rng(seed)
    excl = set(exclude)
    fully_labelled = sorted(
        cid
        for cid, rec in records.items()
        if cid not in excl
        and all(
            getattr(rec, fld, None) is not None
            for fld in ("bbox_path", "courtesy_raw", "courtesy_tokens", "legal_raw", "legal_tokens")
        )
        and (IMAGES_DIR / f"{cid}.tif").exists()
    )
    chosen = rng.choice(np.array(fully_labelled), size=n, replace=False).tolist()

    OUT_SPOT_DIR.mkdir(parents=True, exist_ok=True)
    for cid in chosen:
        rec = records[cid]
        target = OUT_SPOT_DIR / cid
        target.mkdir(parents=True, exist_ok=True)
        with Image.open(IMAGES_DIR / f"{cid}.tif") as im:
            im.load()
            rgb = im.convert("RGB")
        rgb.save(target / "full.png")

        boxes = parse_bbox_file(rec.bbox_path)
        for box in boxes:
            x0, y0, x1, y1 = box.to_xyxy(rgb.width, rgb.height)
            crop = rgb.crop((x0, y0, x1, y1))
            crop.save(target / f"{CLASS_NAMES[box.class_id]}.png")

        labels_path = target / "labels.txt"
        labels_path.write_text(
            "\n".join(
                [
                    f"check_id: {cid}",
                    f"courtesy_raw: {getattr(rec, 'courtesy_raw', '')}",
                    f"legal_raw: {getattr(rec, 'legal_raw', '')}",
                    f"courtesy_tokens: {getattr(rec, 'courtesy_tokens', '')}",
                    f"legal_tokens: {getattr(rec, 'legal_tokens', '')}",
                    "",
                    "operator transcription:",
                    "  courtesy_observed: ____",
                    "  legal_observed:    ____",
                    "  agree_with_label:  yes / no / partial",
                    "  notes:             ____",
                ]
            ),
            encoding="utf-8",
        )

    LOGGER.info("populated spot-transcription folders: %s", chosen)
    return chosen


# ---------------------------------------------------------------------------
# Abort-criteria gate
# ---------------------------------------------------------------------------


@dataclass
class AbortReport:
    abort: bool = False
    reasons: list[str] = field(default_factory=list)
    yellow_flags: list[str] = field(default_factory=list)


def evaluate_gate(
    bbox_stats: dict[tuple[str, int], BoxStats],
    legal_lens: dict[str, list[int]],
    courtesy_lens: dict[str, list[int]],
) -> AbortReport:
    report = AbortReport()
    batches = sorted({b for (b, _) in bbox_stats})

    # Bbox area means per class.
    for class_id in (0, 1):
        means = []
        for batch in batches:
            s = bbox_stats.get((batch, class_id))
            if s is None or not s.areas:
                continue
            means.append((batch, float(np.mean(s.areas))))
        if not means:
            continue
        global_mean = float(np.mean([m for _, m in means]))
        for batch, m in means:
            if global_mean > 0 and (m > 3 * global_mean or m < global_mean / 3):
                report.abort = True
                report.reasons.append(
                    f"bbox area mean for class {CLASS_NAMES[class_id]!r} in batch "
                    f"{batch!r} is {m:.4f} vs global {global_mean:.4f} (>3× off)"
                )

    # Sequence length per stream.
    for label, per_batch in (("legal", legal_lens), ("courtesy", courtesy_lens)):
        means = [(b, float(np.mean(v))) for b, v in per_batch.items() if v]
        if not means:
            continue
        global_mean = float(np.mean([m for _, m in means]))
        for batch, m in means:
            if global_mean > 0 and (m > 2 * global_mean or m < global_mean / 2):
                report.abort = True
                report.reasons.append(
                    f"{label} sequence length mean in batch {batch!r} is {m:.2f} "
                    f"vs global {global_mean:.2f} (>2× off)"
                )

    # Class swap: legal centroid further right than courtesy centroid.
    for batch in batches:
        legal_s = bbox_stats.get((batch, 0))
        courtesy_s = bbox_stats.get((batch, 1))
        if legal_s is None or courtesy_s is None or not legal_s.xs or not courtesy_s.xs:
            continue
        if float(np.mean(legal_s.xs)) > float(np.mean(courtesy_s.xs)):
            report.abort = True
            report.reasons.append(
                f"batch {batch!r}: legal centroid x={np.mean(legal_s.xs):.3f} > "
                f"courtesy centroid x={np.mean(courtesy_s.xs):.3f} – class swap?"
            )

    # Yellow flags: anything within [1.5×, 2×] off global mean for sequence lengths.
    for label, per_batch in (("legal", legal_lens), ("courtesy", courtesy_lens)):
        means = [(b, float(np.mean(v))) for b, v in per_batch.items() if v]
        if not means:
            continue
        global_mean = float(np.mean([m for _, m in means]))
        for batch, m in means:
            ratio = m / global_mean if global_mean else 1.0
            if 0.5 < ratio < 2.0 and (ratio > 1.5 or ratio < 1 / 1.5):
                report.yellow_flags.append(
                    f"{label} length in {batch!r} = {m:.2f} (global {global_mean:.2f}, "
                    f"ratio {ratio:.2f})"
                )

    return report


# ---------------------------------------------------------------------------
# DATA_VALIDATION.md
# ---------------------------------------------------------------------------


def write_validation_doc(
    grid_ids: list[str],
    spot_ids: list[str],
    abort_report: AbortReport,
    bbox_stats: dict[tuple[str, int], BoxStats],
    legal_flag: set[str],
    courtesy_flag: set[str],
    records: dict[str, object],
) -> None:
    doc = REPO / "docs" / "DATA_VALIDATION.md"
    lines: list[str] = []
    lines.append("# Data Validation – Session 6.5 Phase 1\n")
    lines.append(
        "Generated by `scripts/validate_data.py`. Re-run any time to "
        "refresh the figures and stats.\n"
    )

    lines.append("## Methodology\n")
    lines.append(
        "* **Visual grid:** 30 random fully-labelled checks (seed=42) "
        "rendered with bboxes overlaid (green = legal, red = courtesy) "
        "and the courtesy/legal raw labels printed below."
    )
    lines.append(
        "* **Per-batch bbox stats:** each gold batch file in "
        "`NLP-Project/LegalAmounts_raw_text/` is treated as one "
        "annotator's output. We compute mean/stddev of bbox area, "
        "aspect ratio, and centroid per (batch, class)."
    )
    lines.append(
        "* **Per-batch sequence lengths:** mean legal sub-token length "
        "and courtesy digit length per batch, with anomalies (mean off "
        "by ≥2× from the global mean) shaded red."
    )
    lines.append(
        "* **Spot transcription:** 10 additional checks (seed=43, no "
        "overlap with the grid) saved to "
        "`reports/figures/spot_transcription/<id>/` for the operator to "
        "transcribe by hand."
    )
    lines.append("")

    lines.append("## Findings from automated stats\n")
    if abort_report.abort:
        lines.append("**Abort criteria fired.**\n")
    elif abort_report.yellow_flags:
        lines.append("**No hard abort criteria fired.** Yellow flags are listed below.\n")
    else:
        lines.append(
            "**No hard abort criteria fired and no yellow flags.** Data looks "
            "uniform across batches.\n"
        )
    if abort_report.reasons:
        lines.append("Hard reasons:")
        for r in abort_report.reasons:
            lines.append(f"- {r}")
        lines.append("")
    if abort_report.yellow_flags:
        lines.append("Yellow flags (>1.5× off global mean, < hard threshold):")
        for r in abort_report.yellow_flags:
            lines.append(f"- {r}")
        lines.append("")
    if legal_flag or courtesy_flag:
        lines.append("Sequence-length outlier batches surfaced in the bar chart:")
        if legal_flag:
            lines.append(f"- legal: {sorted(legal_flag)}")
        if courtesy_flag:
            lines.append(f"- courtesy: {sorted(courtesy_flag)}")
        lines.append("")

    # Quick global summary numbers.
    lines.append("## Global box statistics\n")
    for class_id in (0, 1):
        all_areas = []
        all_xs = []
        for s in bbox_stats.values():
            if s.class_id == class_id:
                all_areas.extend(s.areas)
                all_xs.extend(s.xs)
        if not all_areas:
            continue
        lines.append(
            f"- **{CLASS_NAMES[class_id]}**: n={len(all_areas)}, "
            f"area mean={float(np.mean(all_areas)):.4f}, "
            f"area std={float(np.std(all_areas)):.4f}, "
            f"x-centroid mean={float(np.mean(all_xs)):.3f}"
        )
    lines.append("")

    lines.append("## Spot transcription results\n")
    lines.append(
        "Operator: open each folder under "
        "`reports/figures/spot_transcription/<check_id>/`, look at "
        "`full.png` plus the per-class crops, then compare against "
        "`labels.txt`. Mark each row below."
    )
    lines.append("")
    lines.append("| check_id | courtesy_raw (gold) | legal_raw (gold) | agree? |")
    lines.append("| --- | --- | --- | --- |")
    for cid in spot_ids:
        rec = records[cid]
        c = (getattr(rec, "courtesy_raw", "") or "").replace("|", "\\|")
        legal_text = (getattr(rec, "legal_raw", "") or "").replace("|", "\\|")[:48]
        lines.append(f"| {cid} | {c} | {legal_text} | _yes / no / partial_ |")
    lines.append("")

    lines.append("## Decision\n")
    if abort_report.abort:
        lines.append(
            "**ABORT.** The hard abort criteria above fired – do not "
            "proceed to Phase 2 until the operator decides how to "
            "handle the flagged batches."
        )
    else:
        lines.append(
            "**PROCEED.** No hard abort criteria fired. Yellow flags "
            "are documented for awareness; the cloud campaign can run "
            "as-is, but any post-cloud surprises in the listed batches "
            "should be cross-referenced against this document."
        )
    lines.append("")

    lines.append("## Files\n")
    lines.append(f"- {OUT_GRID_PATH.relative_to(REPO)}")
    lines.append(f"- {OUT_BBOX_STATS_FIG.relative_to(REPO)}")
    lines.append(f"- {OUT_SEQLEN_FIG.relative_to(REPO)}")
    lines.append(f"- {OUT_BATCH_CSV.relative_to(REPO)}")
    lines.append(f"- {OUT_SPOT_DIR.relative_to(REPO)}/<{N_SPOT}-folders, IDs above>")
    lines.append("\nGrid IDs: " + ", ".join(grid_ids) + "\n")

    doc.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("wrote %s", doc)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    LOGGER.info("loading records …")
    records = load_all_records(PATHS)
    LOGGER.info("discovered %d records", len(records))

    LOGGER.info("building per-batch index from LegalAmounts_raw_text/")
    batch_index = build_batch_index()
    LOGGER.info(
        "indexed %d checks across %d batches", len(batch_index), len(set(batch_index.values()))
    )

    LOGGER.info("collecting per-batch bbox statistics")
    bbox_stats = collect_bbox_stats(batch_index)
    write_batch_csv(bbox_stats, OUT_BATCH_CSV)
    render_bbox_stats(bbox_stats)

    LOGGER.info("collecting per-batch sequence lengths")
    legal_lens, courtesy_lens = collect_sequence_lengths(batch_index, records)
    legal_flag, courtesy_flag = render_sequence_lengths(legal_lens, courtesy_lens)

    LOGGER.info("rendering 30-panel grid")
    grid_ids = render_grid(records, n=N_GRID, seed=GRID_SEED)

    LOGGER.info("rendering spot-transcription folders")
    spot_ids = render_spot_transcription(records, exclude=grid_ids, n=N_SPOT, seed=SPOT_SEED)

    abort_report = evaluate_gate(bbox_stats, legal_lens, courtesy_lens)
    write_validation_doc(
        grid_ids, spot_ids, abort_report, bbox_stats, legal_flag, courtesy_flag, records
    )

    if abort_report.abort:
        print("\nABORT", file=sys.stderr)
        for r in abort_report.reasons:
            print(f"  - {r}", file=sys.stderr)
        return 1

    print("\nPROCEED")
    if abort_report.yellow_flags:
        print(f"  yellow flags ({len(abort_report.yellow_flags)}):")
        for r in abort_report.yellow_flags:
            print(f"    - {r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
