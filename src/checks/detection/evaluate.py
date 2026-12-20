"""Evaluate a trained detector against the Part-A grading metrics.

The course defines two metrics:

* ``Accuracy@t`` – the fraction of ground-truth boxes whose best-matching
  prediction has IoU at least ``t`` (computed at ``t ∈ {0.50, 0.75, 0.90}``).
* ``Mean IoU``    – the average IoU across all ground-truth boxes.

Both are reported per class (``legal_amount``, ``courtesy_amount``) and
overall. The match is one-sided (each GT picks its best prediction) so a
GT with no overlapping prediction contributes IoU 0.0.

IoU formula
-----------

For two axis-aligned rectangles ``a`` and ``b`` in ``(x0, y0, x1, y1)``
absolute pixel coordinates::

    inter_w = max(0, min(a.x1, b.x1) − max(a.x0, b.x0))
    inter_h = max(0, min(a.y1, b.y1) − max(a.y0, b.y0))
    inter   = inter_w * inter_h
    union   = area(a) + area(b) − inter
    IoU     = inter / union if union > 0 else 0

We implement this from scratch (no Ultralytics evaluator) so the metric is
auditable and unit-testable.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from checks.data.audit import project_paths  # noqa: E402
from checks.data.dataset import BBox, parse_bbox_file, read_manifest  # noqa: E402

LOGGER = logging.getLogger(__name__)

CLASS_ID_TO_NAME = {0: "legal_amount", 1: "courtesy_amount"}
DEFAULT_THRESHOLDS = (0.50, 0.75, 0.90)


# ---------------------------------------------------------------------------
# IoU primitives
# ---------------------------------------------------------------------------


def iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """IoU of two axis-aligned rectangles in ``(x0, y0, x1, y1)`` form."""

    x_left = max(a[0], b[0])
    y_top = max(a[1], b[1])
    x_right = min(a[2], b[2])
    y_bottom = min(a[3], b[3])
    inter_w = max(0.0, x_right - x_left)
    inter_h = max(0.0, y_bottom - y_top)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def iou_matrix(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Pairwise IoU matrix (``len(gt)`` x ``len(pred)``).

    Both arrays must be ``(N, 4)`` with ``(x0, y0, x1, y1)`` rows. Empty
    inputs return a zero-shaped float array so callers can keep their
    code branch-free.
    """

    if gt.size == 0 or pred.size == 0:
        return np.zeros((gt.shape[0], pred.shape[0]), dtype=np.float64)

    gt_x0 = gt[:, 0:1]
    gt_y0 = gt[:, 1:2]
    gt_x1 = gt[:, 2:3]
    gt_y1 = gt[:, 3:4]
    pr_x0 = pred[:, 0:1].T
    pr_y0 = pred[:, 1:2].T
    pr_x1 = pred[:, 2:3].T
    pr_y1 = pred[:, 3:4].T

    inter_w = np.clip(np.minimum(gt_x1, pr_x1) - np.maximum(gt_x0, pr_x0), 0.0, None)
    inter_h = np.clip(np.minimum(gt_y1, pr_y1) - np.maximum(gt_y0, pr_y0), 0.0, None)
    inter = inter_w * inter_h

    gt_area = np.clip(gt_x1 - gt_x0, 0.0, None) * np.clip(gt_y1 - gt_y0, 0.0, None)
    pr_area = np.clip(pr_x1 - pr_x0, 0.0, None) * np.clip(pr_y1 - pr_y0, 0.0, None)
    union = gt_area + pr_area - inter

    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0.0, inter / union, 0.0)
    return iou.astype(np.float64)


# ---------------------------------------------------------------------------
# Metric aggregation
# ---------------------------------------------------------------------------


@dataclass
class PerImageRow:
    check_id: str
    class_id: int
    class_name: str
    iou: float
    matched: bool


def best_match_iou(gt_boxes: np.ndarray, pred_boxes: np.ndarray) -> list[float]:
    """For each GT box, the IoU of its best-matching prediction.

    No NMS-style exclusivity: two GT boxes can pick the same prediction.
    The course metric only cares about per-GT recall, not whether the
    prediction was already "consumed" by another GT.
    """

    if gt_boxes.size == 0:
        return []
    if pred_boxes.size == 0:
        return [0.0] * len(gt_boxes)
    iou = iou_matrix(gt_boxes, pred_boxes)
    return [float(x) for x in iou.max(axis=1)]


def aggregate_metrics(
    rows: list[PerImageRow],
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
) -> dict[str, dict[str, float]]:
    """Compute per-class and overall metrics from per-image IoU rows."""

    out: dict[str, dict[str, float]] = {}
    classes = sorted({r.class_id for r in rows})

    def _summarise(label: str, subset: list[PerImageRow]) -> None:
        if not subset:
            return
        ious = np.array([r.iou for r in subset], dtype=np.float64)
        per_class: dict[str, float] = {
            "n_gt": float(len(subset)),
            "mean_iou": float(ious.mean()),
        }
        for t in thresholds:
            per_class[f"acc@{t:.2f}"] = float((ious >= t).sum() / len(ious))
        out[label] = per_class

    for class_id in classes:
        label = CLASS_ID_TO_NAME.get(class_id, f"class_{class_id}")
        _summarise(label, [r for r in rows if r.class_id == class_id])
    _summarise("overall", rows)
    return out


# ---------------------------------------------------------------------------
# Inference + glue
# ---------------------------------------------------------------------------


def boxes_to_xyxy(boxes: list[BBox], image_w: int, image_h: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert a list of YOLO-format boxes to ``(class_ids, xyxy)`` arrays."""

    if not boxes:
        return np.empty((0,), dtype=np.int64), np.empty((0, 4), dtype=np.float64)
    class_ids = np.array([b.class_id for b in boxes], dtype=np.int64)
    xyxy = np.array([b.to_xyxy(image_w, image_h) for b in boxes], dtype=np.float64)
    return class_ids, xyxy


def _load_rgb(path: Path) -> np.ndarray:
    """Load an image as ``HWC uint8 RGB`` regardless of source channel count.

    The check images on disk are 1-channel TIFFs. Ultralytics' default
    ``cv2.imread`` pipeline can return the array as 1-channel and break
    the model's first conv layer, so we always load via Pillow and force
    a three-channel view here.
    """

    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def _run_predictions(
    checkpoint: Path, image_paths: list[Path], imgsz: int, device: str
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Run Ultralytics inference and return ``check_id → (class_ids, xyxy)``."""

    from ultralytics import YOLO  # heavy dep, imported lazily

    model = YOLO(str(checkpoint))
    sources = [_load_rgb(p) for p in image_paths]
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    results = model.predict(
        source=sources,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )
    for path, result in zip(image_paths, results, strict=True):
        check_id = path.stem
        if result.boxes is None or len(result.boxes) == 0:
            out[check_id] = (
                np.empty((0,), dtype=np.int64),
                np.empty((0, 4), dtype=np.float64),
            )
            continue
        cls = result.boxes.cls.cpu().numpy().astype(np.int64)
        xyxy = result.boxes.xyxy.cpu().numpy().astype(np.float64)
        out[check_id] = (cls, xyxy)
    return out


def evaluate_checkpoint(
    checkpoint: Path,
    manifest: Path,
    out_dir: Path,
    *,
    imgsz: int = 1280,
    device: str = "cpu",
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Run the detector on a manifest and write the eval artefacts."""

    paths = project_paths(project_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    check_ids = read_manifest(manifest)
    image_paths: list[Path] = []
    for cid in check_ids:
        p = paths["images"] / f"{cid}.tif"
        if not p.exists():
            LOGGER.warning("missing image for %s, skipping", cid)
            continue
        image_paths.append(p)

    LOGGER.info("running inference on %d images", len(image_paths))
    predictions = _run_predictions(checkpoint, image_paths, imgsz, device)

    rows: list[PerImageRow] = []
    for path in image_paths:
        check_id = path.stem
        bbox_path = paths["bbox"] / f"{check_id}.txt"
        if not bbox_path.exists():
            LOGGER.warning("missing bbox for %s, skipping", check_id)
            continue

        from PIL import Image

        with Image.open(path) as im:
            w, h = im.width, im.height

        gt_class, gt_xyxy = boxes_to_xyxy(parse_bbox_file(bbox_path), w, h)
        pred_class, pred_xyxy = predictions.get(
            check_id,
            (np.empty((0,), dtype=np.int64), np.empty((0, 4), dtype=np.float64)),
        )

        for class_id in (0, 1):
            gt_mask = gt_class == class_id
            pred_mask = pred_class == class_id
            ious = best_match_iou(gt_xyxy[gt_mask], pred_xyxy[pred_mask])
            for iou in ious:
                rows.append(
                    PerImageRow(
                        check_id=check_id,
                        class_id=class_id,
                        class_name=CLASS_ID_TO_NAME[class_id],
                        iou=iou,
                        matched=iou > 0.0,
                    )
                )

    metrics = aggregate_metrics(rows)
    report = {
        "checkpoint": str(checkpoint),
        "manifest": str(manifest),
        "n_images": len(image_paths),
        "metrics": metrics,
        "thresholds": list(DEFAULT_THRESHOLDS),
    }

    json_path = out_dir / "eval_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    csv_path = out_dir / "eval_per_image.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["check_id", "class_id", "class_name", "iou", "matched"])
        for row in rows:
            writer.writerow(
                [row.check_id, row.class_id, row.class_name, f"{row.iou:.6f}", int(row.matched)]
            )

    LOGGER.info("wrote %s and %s", json_path, csv_path)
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
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    out_dir = args.out or args.checkpoint.parent.parent
    report = evaluate_checkpoint(
        args.checkpoint,
        args.manifest,
        out_dir,
        imgsz=args.imgsz,
        device=args.device,
    )
    print(json.dumps(report["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
