"""Crop legal and courtesy patches from check images using detection output.

Two callers:

* :func:`extract_crops` – pure function that takes an in-memory image and a
  list of predictions (class id + xyxy box) and returns a dict of crops as
  uint8 ``HWC`` numpy arrays.
* :func:`crop_to_files` – glue used by the CLI: walks a manifest, runs the
  detector, and writes ``data/crops/<split>/{legal,courtesy}/<id>.png`` plus
  a ``metadata.json`` recording the predicted boxes.

Picking which prediction to crop when the detector emits multiples of the
same class is a small but real decision. We keep the highest-confidence
box per class. If no prediction of a class is present, that class's crop
is omitted (not zero-filled) – the recognition stage can decide how to
handle missing patches.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from checks.data.audit import project_paths  # noqa: E402
from checks.data.dataset import read_manifest  # noqa: E402

LOGGER = logging.getLogger(__name__)

CLASS_ID_TO_NAME = {0: "legal_amount", 1: "courtesy_amount"}


@dataclass(frozen=True)
class Prediction:
    """Detector output: class id, xyxy pixel box, confidence."""

    class_id: int
    xyxy: tuple[float, float, float, float]
    confidence: float = 1.0


def _clamp_xyxy(
    box: tuple[float, float, float, float], width: int, height: int
) -> tuple[int, int, int, int]:
    x0 = int(round(max(0.0, min(box[0], width - 1))))
    y0 = int(round(max(0.0, min(box[1], height - 1))))
    x1 = int(round(max(0.0, min(box[2], width))))
    y1 = int(round(max(0.0, min(box[3], height))))
    x1 = max(x0 + 1, x1)
    y1 = max(y0 + 1, y1)
    return x0, y0, x1, y1


def _best_per_class(predictions: list[Prediction]) -> dict[int, Prediction]:
    best: dict[int, Prediction] = {}
    for pred in predictions:
        prev = best.get(pred.class_id)
        if prev is None or pred.confidence > prev.confidence:
            best[pred.class_id] = pred
    return best


def extract_crops(image: np.ndarray, predictions: list[Prediction]) -> dict[str, np.ndarray]:
    """Return ``{class_name: HWC uint8 crop}`` for the best box of each class.

    ``image`` is expected as ``HWC`` ``uint8`` (any channel count). Boxes
    outside the image bounds are clamped, never raised.
    """

    if image.ndim < 2:
        raise ValueError(f"image must have at least 2 dims, got shape {image.shape}")
    height, width = image.shape[:2]

    crops: dict[str, np.ndarray] = {}
    for class_id, pred in _best_per_class(predictions).items():
        if class_id not in CLASS_ID_TO_NAME:
            LOGGER.warning("ignoring unknown class id %d", class_id)
            continue
        x0, y0, x1, y1 = _clamp_xyxy(pred.xyxy, width, height)
        crops[CLASS_ID_TO_NAME[class_id]] = image[y0:y1, x0:x1].copy()
    return crops


# ---------------------------------------------------------------------------
# CLI glue
# ---------------------------------------------------------------------------


def _load_rgb(path: Path) -> np.ndarray:
    """Force any source TIFF to ``HWC uint8 RGB`` for the predictor."""

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def _run_predictions(
    checkpoint: Path,
    image_paths: list[Path],
    imgsz: int,
    device: str,
) -> dict[str, list[Prediction]]:
    from ultralytics import YOLO  # heavy dep, imported lazily

    model = YOLO(str(checkpoint))
    sources = [_load_rgb(p) for p in image_paths]
    out: dict[str, list[Prediction]] = {}
    results = model.predict(
        source=sources,
        imgsz=imgsz,
        device=device,
        verbose=False,
    )
    for path, result in zip(image_paths, results, strict=True):
        check_id = path.stem
        preds: list[Prediction] = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy = result.boxes.xyxy.cpu().numpy()
            cls = result.boxes.cls.cpu().numpy().astype(np.int64)
            conf = result.boxes.conf.cpu().numpy()
            for i in range(len(cls)):
                preds.append(
                    Prediction(
                        class_id=int(cls[i]),
                        xyxy=(
                            float(xyxy[i, 0]),
                            float(xyxy[i, 1]),
                            float(xyxy[i, 2]),
                            float(xyxy[i, 3]),
                        ),
                        confidence=float(conf[i]),
                    )
                )
        out[check_id] = preds
    return out


def _resolve_image(check_id: str, paths: dict[str, Path]) -> Path | None:
    for key in ("images", "test_images"):
        candidate = paths[key] / f"{check_id}.tif"
        if candidate.exists():
            return candidate
    return None


def crop_to_files(
    checkpoint: Path,
    manifest: Path,
    out_dir: Path,
    *,
    imgsz: int = 1280,
    device: str = "cpu",
    project_root: Path | None = None,
) -> dict[str, Any]:
    paths = project_paths(project_root)
    legal_dir = out_dir / "legal"
    courtesy_dir = out_dir / "courtesy"
    legal_dir.mkdir(parents=True, exist_ok=True)
    courtesy_dir.mkdir(parents=True, exist_ok=True)

    image_paths = [
        p
        for p in (_resolve_image(cid, paths) for cid in read_manifest(manifest))
        if p is not None
    ]
    LOGGER.info("running detection on %d images", len(image_paths))
    predictions = _run_predictions(checkpoint, image_paths, imgsz, device)

    metadata: dict[str, dict[str, Any]] = {}
    for path in image_paths:
        check_id = path.stem
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB"))
        crops = extract_crops(arr, predictions.get(check_id, []))

        per_check: dict[str, Any] = {"predictions": []}
        for class_id, pred in _best_per_class(predictions.get(check_id, [])).items():
            per_check["predictions"].append(
                {
                    "class_id": class_id,
                    "class_name": CLASS_ID_TO_NAME.get(class_id, str(class_id)),
                    "xyxy": list(pred.xyxy),
                    "confidence": pred.confidence,
                }
            )
        for class_name, crop in crops.items():
            target = legal_dir if class_name == "legal_amount" else courtesy_dir
            crop_path = target / f"{check_id}.png"
            Image.fromarray(crop).save(crop_path)
            per_check[f"{class_name}_path"] = str(crop_path.relative_to(out_dir))
        metadata[check_id] = per_check

    metadata_path = out_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {
        "n_images": len(image_paths),
        "n_legal": len(list(legal_dir.glob("*.png"))),
        "n_courtesy": len(list(courtesy_dir.glob("*.png"))),
        "metadata_path": str(metadata_path),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    summary = crop_to_files(
        args.checkpoint,
        args.manifest,
        args.out,
        imgsz=args.imgsz,
        device=args.device,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
