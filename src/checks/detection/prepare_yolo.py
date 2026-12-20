"""Prepare a Ultralytics-YOLO training directory from one or two manifests.

Layout written to ``data/yolo/<name>/``::

    <name>/
        images/
            train/<id>.png        # 3-channel RGB conversion of CheckImages/<id>.tif
            val/<id>.png
        labels/
            train/<id>.txt        # copy of NLP-Project/BoundingBoxes/<id>.txt
            val/<id>.txt
        checks.yaml               # the YAML Ultralytics consumes

The source ``.tif`` files are 1-channel grayscale. Ultralytics' default
data pipeline expects 3-channel input, so we convert each TIFF to PNG
once at prep time. PNG keeps the conversion lossless and idempotent.

Rerunning over an existing directory wipes the images/ and labels/
splits and rewrites them; nothing else under the project tree is
touched.

CLI usage::

    uv run python -m checks.detection.prepare_yolo \\
        --train-manifest data/manifests/smoke.txt \\
        --val-manifest data/manifests/smoke.txt \\
        --name smoke
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import yaml
from PIL import Image

from checks.data.audit import PROJECT_ROOT, project_paths
from checks.data.dataset import read_manifest

LOGGER = logging.getLogger(__name__)

CLASS_NAMES = {0: "legal_amount", 1: "courtesy_amount"}


def _wipe_split(split_dir: Path) -> None:
    if split_dir.exists():
        shutil.rmtree(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)


def _convert_to_rgb_png(src: Path, dst: Path) -> None:
    """Open ``src`` (any TIFF flavour), convert to RGB and save as PNG."""

    if dst.exists() or dst.is_symlink():
        dst.unlink()
    with Image.open(src) as im:
        im.load()
        rgb = im.convert("RGB")
        rgb.save(dst, format="PNG", compress_level=3)


def _copy_label(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    shutil.copy2(src, dst)


def _materialise_split(
    ids: list[str],
    split: str,
    out_root: Path,
    images_dir: Path,
    bbox_dir: Path,
) -> int:
    img_split = out_root / "images" / split
    lbl_split = out_root / "labels" / split
    _wipe_split(img_split)
    _wipe_split(lbl_split)

    written = 0
    for check_id in ids:
        image = images_dir / f"{check_id}.tif"
        label = bbox_dir / f"{check_id}.txt"
        if not image.exists():
            LOGGER.warning("%s skipped – missing image %s", check_id, image)
            continue
        if not label.exists():
            LOGGER.warning("%s skipped – missing label %s", check_id, label)
            continue
        _convert_to_rgb_png(image, img_split / f"{check_id}.png")
        _copy_label(label, lbl_split / label.name)
        written += 1
    return written


def _write_yaml(out_root: Path, train_count: int, val_count: int) -> Path:
    yaml_path = out_root / "checks.yaml"
    payload = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
        # Stored for our own diagnostics; Ultralytics ignores extra keys.
        "stats": {"train_images": train_count, "val_images": val_count},
    }
    yaml_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return yaml_path


def prepare_yolo(
    train_manifest: Path,
    val_manifest: Path,
    name: str,
    *,
    project_root: Path | None = None,
) -> Path:
    """Materialise the YOLO directory and return the YAML path."""

    paths = project_paths(project_root)
    out_root = (project_root or PROJECT_ROOT) / "data" / "yolo" / name
    out_root.mkdir(parents=True, exist_ok=True)

    train_ids = read_manifest(train_manifest)
    val_ids = read_manifest(val_manifest)

    train_count = _materialise_split(train_ids, "train", out_root, paths["images"], paths["bbox"])
    val_count = _materialise_split(val_ids, "val", out_root, paths["images"], paths["bbox"])

    yaml_path = _write_yaml(out_root, train_count, val_count)
    LOGGER.info("wrote %s (train=%d, val=%d)", yaml_path, train_count, val_count)
    return yaml_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument(
        "--name",
        type=str,
        required=True,
        help="output directory under data/yolo/<name>/",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="override the repo root (mainly for tests)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    prepare_yolo(
        args.train_manifest,
        args.val_manifest,
        args.name,
        project_root=args.project_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
