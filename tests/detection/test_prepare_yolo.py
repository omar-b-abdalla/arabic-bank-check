"""Unit test for :func:`checks.detection.prepare_yolo.prepare_yolo`.

Builds a synthetic project tree with three fake check ids and asserts the
resulting YOLO directory has the expected layout, that label files were
copied byte-for-byte, and that the YAML lists the right relative paths.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from checks.detection.prepare_yolo import prepare_yolo


def _seed_project(root: Path, check_ids: list[str]) -> None:
    from PIL import Image

    (root / "CheckImages").mkdir(parents=True, exist_ok=True)
    (root / "CheckImages-Test").mkdir(parents=True, exist_ok=True)
    (root / "NLP-Project" / "BoundingBoxes").mkdir(parents=True, exist_ok=True)
    (root / "data" / "manifests").mkdir(parents=True, exist_ok=True)
    for cid in check_ids:
        # Real source images are 1-channel TIFFs; emulate that here so the
        # prep step's RGB conversion is exercised end-to-end.
        Image.new("L", (40, 20), color=128).save(root / "CheckImages" / f"{cid}.tif", format="TIFF")
        (root / "NLP-Project" / "BoundingBoxes" / f"{cid}.txt").write_text(
            "0 0.5 0.5 0.4 0.4\n1 0.7 0.7 0.2 0.2\n", encoding="utf-8"
        )


def test_prepare_yolo_writes_expected_layout(tmp_path: Path) -> None:
    ids = ["ac00001", "ac00002", "ac00003"]
    _seed_project(tmp_path, ids)

    train_manifest = tmp_path / "data" / "manifests" / "train.txt"
    val_manifest = tmp_path / "data" / "manifests" / "val.txt"
    train_manifest.write_text("\n".join(ids[:2]) + "\n", encoding="utf-8")
    val_manifest.write_text(ids[2] + "\n", encoding="utf-8")

    yaml_path = prepare_yolo(train_manifest, val_manifest, "smoke", project_root=tmp_path)

    out_root = tmp_path / "data" / "yolo" / "smoke"
    assert yaml_path == out_root / "checks.yaml"

    train_imgs = sorted((out_root / "images" / "train").iterdir())
    val_imgs = sorted((out_root / "images" / "val").iterdir())
    assert [p.name for p in train_imgs] == ["ac00001.png", "ac00002.png"]
    assert [p.name for p in val_imgs] == ["ac00003.png"]
    # Each PNG must round-trip to a real RGB image.
    from PIL import Image as _Image

    for p in [*train_imgs, *val_imgs]:
        assert not p.is_symlink()
        with _Image.open(p) as im:
            assert im.mode == "RGB"
            assert im.size == (40, 20)

    train_lbls = sorted((out_root / "labels" / "train").iterdir())
    val_lbls = sorted((out_root / "labels" / "val").iterdir())
    assert [p.name for p in train_lbls] == ["ac00001.txt", "ac00002.txt"]
    assert [p.name for p in val_lbls] == ["ac00003.txt"]
    expected = (tmp_path / "NLP-Project" / "BoundingBoxes" / "ac00001.txt").read_text()
    assert (out_root / "labels" / "train" / "ac00001.txt").read_text() == expected

    parsed = yaml.safe_load(yaml_path.read_text())
    assert parsed["train"] == "images/train"
    assert parsed["val"] == "images/val"
    assert parsed["nc"] == 2
    assert parsed["names"] == {0: "legal_amount", 1: "courtesy_amount"}
    assert parsed["stats"] == {"train_images": 2, "val_images": 1}


def test_prepare_yolo_is_idempotent(tmp_path: Path) -> None:
    ids = ["ac00001"]
    _seed_project(tmp_path, ids)
    manifest = tmp_path / "data" / "manifests" / "smoke.txt"
    manifest.write_text(ids[0] + "\n", encoding="utf-8")

    prepare_yolo(manifest, manifest, "smoke", project_root=tmp_path)
    prepare_yolo(manifest, manifest, "smoke", project_root=tmp_path)

    out_root = tmp_path / "data" / "yolo" / "smoke"
    assert sorted(p.name for p in (out_root / "images" / "train").iterdir()) == ["ac00001.png"]
    assert sorted(p.name for p in (out_root / "labels" / "train").iterdir()) == ["ac00001.txt"]
