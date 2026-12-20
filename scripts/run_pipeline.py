"""End-to-end pipeline driver: detection → courtesy → legal → verification.

Reads check ids from a manifest, calls :func:`checks.pipeline.run.process_check`
on each, and writes:

* ``<out>/predictions.json``   – list of every check's full result.
* ``<out>/viz/<id>.png``       – a per-check visualisation showing the
  predicted bounding boxes overlaid on the original cheque, with the
  predicted courtesy / legal text annotated.

Usage::

    uv run python scripts/run_pipeline.py \\
        --manifest data/manifests/smoke.txt \\
        --checkpoint-detection runs/detection/smoke/weights/best.pt \\
        --checkpoint-courtesy  runs/courtesy/smoke/best.pt \\
        --checkpoint-legal     runs/legal/smoke/best.pt \\
        --out runs/pipeline/smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from checks.data.audit import project_paths  # noqa: E402
from checks.data.dataset import read_manifest  # noqa: E402
from checks.detection.crop import CLASS_ID_TO_NAME, _clamp_xyxy  # noqa: E402
from checks.pipeline.run import CheckResult, LoadedModels, load_models, process_check  # noqa: E402

LOGGER = logging.getLogger(__name__)


def _save_visualisation(result: CheckResult, image_path: Path, out_path: Path) -> None:
    """Write a per-check PNG overlaying detected bboxes and predicted text.

    Uses matplotlib so we don't pull in a heavyweight dependency just for
    drawing, and so the output is human-readable when opened in a viewer.
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from PIL import Image

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        im.load()
        rgb = im.convert("RGB")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(rgb, cmap="gray")
    for box in result.detection.bboxes:
        x0, y0, x1, y1 = _clamp_xyxy(box.xyxy, rgb.width, rgb.height)
        color = "tab:orange" if box.class_id == 1 else "tab:cyan"
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, lw=2))
        label = CLASS_ID_TO_NAME.get(box.class_id, str(box.class_id))
        ax.text(x0, max(y0 - 4, 0), f"{label} ({box.confidence:.2f})", color=color, fontsize=7)

    # Annotate predictions in the title.
    title = (
        f"{result.check_id}\n"
        f"courtesy='{result.courtesy.text}'    "
        f"legal='{result.legal.reconstructed_string[:48]}'"
    )
    if result.verification is not None:
        verdict = "MATCH" if result.verification.match else "MISMATCH"
        title += f"    verify={verdict}"
    ax.set_title(title, fontsize=8)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def _process_manifest(
    manifest: Path,
    models: LoadedModels,
    out_dir: Path,
    *,
    write_viz: bool = True,
    enable_mutual_improvement: bool = False,
) -> dict[str, Any]:
    paths = project_paths()
    images_dir = paths["images"]
    test_images_dir = paths["test_images"]

    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "viz"
    if write_viz:
        viz_dir.mkdir(parents=True, exist_ok=True)

    predictions: list[dict[str, Any]] = []
    for check_id in read_manifest(manifest):
        image_path = images_dir / f"{check_id}.tif"
        if not image_path.exists():
            image_path = test_images_dir / f"{check_id}.tif"
        if not image_path.exists():
            LOGGER.warning("%s: no image found, skipping", check_id)
            continue

        result = process_check(
            image_path, models, enable_mutual_improvement=enable_mutual_improvement
        )
        predictions.append(result.to_dict())
        if write_viz:
            try:
                _save_visualisation(result, image_path, viz_dir / f"{check_id}.png")
            except Exception as exc:
                LOGGER.warning("%s: viz failed (%s)", check_id, exc)

    summary = {
        "n_checks": len(predictions),
        "n_match": sum(
            1 for p in predictions if p["verification"] is not None and p["verification"]["match"]
        ),
    }
    payload = {
        "manifest": str(manifest),
        "summary": summary,
        "predictions": predictions,
    }
    json_path = out_dir / "predictions.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("wrote %s (%d entries)", json_path, len(predictions))
    return payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint-detection", type=Path, required=True)
    parser.add_argument("--checkpoint-courtesy", type=Path, required=True)
    parser.add_argument("--checkpoint-legal", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--detection-imgsz", type=int, default=1280)
    parser.add_argument("--no-viz", action="store_true", help="skip per-check PNGs")
    parser.add_argument(
        "--enable-mutual-improvement",
        action="store_true",
        help=(
            "when verification disagrees, retry the courtesy decode with the "
            "legal-parsed digit string as a CTC constraint and use it if the "
            "constrained alignment is at least as plausible as greedy"
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    paths = project_paths()
    models = load_models(
        args.checkpoint_detection,
        args.checkpoint_courtesy,
        args.checkpoint_legal,
        legal_vocab_path=paths["manifests"] / "legal_vocab.json",
        char_vocab_path=paths["manifests"] / "legal_char_vocab.json",
        device=args.device,
        detection_imgsz=args.detection_imgsz,
    )
    _process_manifest(
        args.manifest,
        models,
        args.out,
        write_viz=not args.no_viz,
        enable_mutual_improvement=args.enable_mutual_improvement,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
