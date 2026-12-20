"""Unified ``CheckDataset`` for detection and recognition tasks.

The dataset reads a manifest file (one canonical check id per line) and
produces task-specific samples on demand:

* ``"detection"``  – full image + YOLO bbox annotation (legal + courtesy).
* ``"courtesy"``   – cropped courtesy patch + integer-id label sequence.
* ``"legal"``      – cropped legal patch + integer-id sub-token sequence.
* ``"full"``       – everything above in one dict (used by the EDA notebook
  and the verification stage in Part D).

Image loading goes through Pillow because the source files are ``.tif`` and
``opencv-python-headless`` does not always handle multi-strip TIFF cleanly.
The image is returned as a ``float32`` ``CHW`` tensor in ``[0, 1]``.

Run ``python -m checks.data.dataset`` to execute the bottom-of-file smoke
test; it walks the smoke manifest and asserts every item is well-formed.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .audit import PROJECT_ROOT, load_all_records, project_paths
from .tokenizers import CourtesyTokenizer, LegalTokenizer

LOGGER = logging.getLogger(__name__)

Task = Literal["detection", "courtesy", "legal", "full"]
VALID_TASKS: tuple[Task, ...] = ("detection", "courtesy", "legal", "full")


@dataclass(frozen=True)
class BBox:
    """YOLO-style normalised bounding box."""

    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float

    @classmethod
    def parse_line(cls, line: str) -> BBox:
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"expected 5 fields in YOLO line, got {len(parts)}: {line!r}")
        return cls(
            class_id=int(parts[0]),
            x_center=float(parts[1]),
            y_center=float(parts[2]),
            width=float(parts[3]),
            height=float(parts[4]),
        )

    def to_xyxy(self, image_w: int, image_h: int) -> tuple[int, int, int, int]:
        """Convert to absolute pixel ``(x0, y0, x1, y1)`` coordinates, clamped."""

        x0 = int(round((self.x_center - self.width / 2) * image_w))
        y0 = int(round((self.y_center - self.height / 2) * image_h))
        x1 = int(round((self.x_center + self.width / 2) * image_w))
        y1 = int(round((self.y_center + self.height / 2) * image_h))
        x0 = max(0, min(x0, image_w - 1))
        y0 = max(0, min(y0, image_h - 1))
        x1 = max(x0 + 1, min(x1, image_w))
        y1 = max(y0 + 1, min(y1, image_h))
        return x0, y0, x1, y1


def parse_bbox_file(path: Path) -> list[BBox]:
    boxes: list[BBox] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            boxes.append(BBox.parse_line(line))
    return boxes


def load_image(path: Path) -> tuple[Image.Image, np.ndarray]:
    """Return a PIL RGB image plus a ``CHW float32`` array in ``[0, 1]``."""

    pil = Image.open(path)
    pil.load()
    pil = pil.convert("RGB")
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return pil, chw


def crop_box(pil: Image.Image, bbox: BBox) -> Image.Image:
    x0, y0, x1, y1 = bbox.to_xyxy(pil.width, pil.height)
    return pil.crop((x0, y0, x1, y1))


def read_manifest(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class CheckDataset(Dataset[dict[str, Any]]):  # type: ignore[misc]  # torch stubs are Any here
    """Unified dataset over the four task views.

    The manifest is the only data-selection input; images and labels are
    pulled from disk on demand. Tokenisers are constructed lazily so that
    the detection task does not pay the legal-vocab load cost.
    """

    def __init__(
        self,
        manifest: Path,
        task: Task = "full",
        *,
        root: Path | None = None,
        legal_vocab_path: Path | None = None,
    ) -> None:
        if task not in VALID_TASKS:
            raise ValueError(f"task must be one of {VALID_TASKS}, got {task!r}")

        self.task: Task = task
        self.paths = project_paths(root)
        self.records = load_all_records(self.paths)
        self.ids: list[str] = [cid for cid in read_manifest(manifest) if cid in self.records]
        if not self.ids:
            raise RuntimeError(
                f"manifest {manifest} contained no ids that exist in the audit; "
                f"did you regenerate it?"
            )

        self._courtesy_tok: CourtesyTokenizer | None = None
        self._legal_tok: LegalTokenizer | None = None
        self._legal_vocab_path = legal_vocab_path or (self.paths["manifests"] / "legal_vocab.json")

    # -- helpers -------------------------------------------------------------

    @property
    def courtesy_tokenizer(self) -> CourtesyTokenizer:
        if self._courtesy_tok is None:
            self._courtesy_tok = CourtesyTokenizer()
        return self._courtesy_tok

    @property
    def legal_tokenizer(self) -> LegalTokenizer:
        if self._legal_tok is None:
            if not self._legal_vocab_path.exists():
                raise FileNotFoundError(
                    f"legal vocab not found at {self._legal_vocab_path}; "
                    "run scripts/build_manifests.py first"
                )
            self._legal_tok = LegalTokenizer.load(self._legal_vocab_path)
        return self._legal_tok

    def _image_path(self, check_id: str) -> Path:
        return self.paths["images"] / f"{check_id}.tif"

    # -- Dataset API ---------------------------------------------------------

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        check_id = self.ids[index]
        record = self.records[check_id]
        sample: dict[str, Any] = {"check_id": check_id}

        image_path = self._image_path(check_id)
        if not image_path.exists():
            raise FileNotFoundError(f"missing image for {check_id}: {image_path}")

        if self.task in ("detection", "full"):
            pil, chw = load_image(image_path)
            sample["image"] = torch.from_numpy(chw)
            sample["image_size"] = (pil.width, pil.height)
            if record.bbox_path is None:
                raise RuntimeError(f"{check_id} has no bbox label")
            sample["bboxes"] = parse_bbox_file(record.bbox_path)
        else:
            pil = Image.open(image_path)
            pil.load()
            pil = pil.convert("RGB")

        if self.task in ("courtesy", "full"):
            if record.courtesy_tokens is None:
                raise RuntimeError(f"{check_id} has no courtesy tokenised label")
            if record.bbox_path is None:
                raise RuntimeError(f"{check_id} has no bbox label (needed for crop)")
            courtesy_box = _find_box(parse_bbox_file(record.bbox_path), class_id=1)
            patch = crop_box(pil, courtesy_box)
            sample["courtesy_image"] = _pil_to_tensor(patch)
            sample["courtesy_label_ids"] = CourtesyTokenizer.from_course_tokens(
                record.courtesy_tokens
            )
            if record.courtesy_raw is not None:
                sample["courtesy_raw"] = record.courtesy_raw

        if self.task in ("legal", "full"):
            if record.legal_tokens is None:
                raise RuntimeError(f"{check_id} has no legal tokenised label")
            if record.bbox_path is None:
                raise RuntimeError(f"{check_id} has no bbox label (needed for crop)")
            legal_box = _find_box(parse_bbox_file(record.bbox_path), class_id=0)
            patch = crop_box(pil, legal_box)
            sample["legal_image"] = _pil_to_tensor(patch)
            sample["legal_subtokens"] = list(record.legal_tokens)
            sample["legal_label_ids"] = self.legal_tokenizer.encode_subtokens(record.legal_tokens)
            if record.legal_raw is not None:
                sample["legal_raw"] = record.legal_raw

        return sample


def _find_box(boxes: Sequence[BBox], *, class_id: int) -> BBox:
    for box in boxes:
        if box.class_id == class_id:
            return box
    raise RuntimeError(f"no bbox with class_id={class_id} in {boxes}")


def _pil_to_tensor(pil: Image.Image) -> torch.Tensor:
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    return torch.from_numpy(np.transpose(arr, (2, 0, 1)))


# ---------------------------------------------------------------------------
# Smoke entry point
# ---------------------------------------------------------------------------


def _smoke() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    manifest = PROJECT_ROOT / "data" / "manifests" / "smoke.txt"
    if not manifest.exists():
        raise SystemExit(
            f"smoke manifest missing at {manifest}; run scripts/build_manifests.py first"
        )

    ds = CheckDataset(manifest, task="full")
    LOGGER.info("CheckDataset(task='full') has %d items", len(ds))

    for i in range(len(ds)):
        item = ds[i]
        cid = item["check_id"]
        image = item["image"]
        assert image.dtype == torch.float32, f"{cid}: image dtype {image.dtype}"
        assert image.shape[0] == 3, f"{cid}: expected 3 channels, got {image.shape}"
        assert (
            image.min().item() >= 0.0 and image.max().item() <= 1.0
        ), f"{cid}: image not in [0, 1]"
        assert isinstance(item["bboxes"], list) and item["bboxes"], f"{cid}: empty bboxes"
        assert item["courtesy_label_ids"][0] == CourtesyTokenizer.PAD_ID
        assert item["courtesy_label_ids"][-1] == CourtesyTokenizer.PAD_ID
        assert item["legal_label_ids"], f"{cid}: empty legal label"
        LOGGER.info(
            "%s OK: image=%s, courtesy_len=%d, legal_len=%d",
            cid,
            tuple(image.shape),
            len(item["courtesy_label_ids"]),
            len(item["legal_label_ids"]),
        )

    LOGGER.info("smoke test passed for %d items", len(ds))


if __name__ == "__main__":
    _smoke()
