"""Dataset for Part B – courtesy amount (digit-sequence) recognition.

The class supports two modes:

* **GT-crop mode** (default): cropping happens on the fly using the
  ground-truth bounding box for class 1 (``courtesy_amount``). This is
  what we use for smoke tests and for any training/eval that does not
  depend on Session 2's detector. Image quality is bounded only by the
  annotator's box tightness.

* **Crops-dir mode** (``crops_dir`` constructor arg): images are loaded
  from a flat directory of pre-cropped PNGs (e.g.
  ``data/crops/full/courtesy/<id>.png``). Use this once the Part A
  detector is trained and we want to evaluate Part B end-to-end on
  predicted crops.

Each sample is normalised to a fixed height (default 32 px), preserves
aspect ratio, and is right-padded to a fixed maximum width so PyTorch can
stack samples into a batch tensor. The label sequence is the integer
``CTCVocab`` id list (digits / ``.`` / ``/``); the start/end PAD tokens
from :class:`CourtesyTokenizer` are stripped before training because CTC
handles alignment.

Augmentations (training-only) are kept conservative: a tiny affine, a
Gaussian noise term, and a brightness/contrast jitter. Stronger spatial
distortions risk merging digits or breaking the decimal point.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset

from checks.data.audit import load_all_records, project_paths
from checks.data.char_tokenizer import CharacterCourtesyTokenizer
from checks.data.dataset import BBox, parse_bbox_file, read_manifest
from checks.data.tokenizers import COURTESY_VOCAB
from checks.recognition.courtesy.model import CTCVocab

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreprocessConfig:
    """Image preprocessing parameters shared by training and eval."""

    image_height: int = 32
    max_width: int = 256
    pad_value: float = 1.0  # white padding (after grayscale → [0, 1])


def _crop_courtesy_from_image(image_path: Path, bbox_path: Path) -> Image.Image:
    boxes = parse_bbox_file(bbox_path)
    courtesy_box = next((b for b in boxes if b.class_id == 1), None)
    if courtesy_box is None:
        raise RuntimeError(f"no courtesy_amount bbox in {bbox_path}")
    with Image.open(image_path) as im:
        im.load()
        rgb = im.convert("L")
        x0, y0, x1, y1 = courtesy_box.to_xyxy(rgb.width, rgb.height)
        return rgb.crop((x0, y0, x1, y1))


def _open_crop(path: Path) -> Image.Image:
    with Image.open(path) as im:
        im.load()
        return im.convert("L")


def courtesy_tokens_to_amount_string(tokens: Sequence[int | str]) -> str:
    """Render the gold mixed-type courtesy token list as a digit string.

    Drops PAD; passes ``"."`` / ``"/"`` through; converts integer ids
    via :class:`COURTESY_VOCAB`. The result is the canonical amount
    string suitable for character-level tokenisation.
    """

    chars: list[str] = []
    for tok in tokens:
        if isinstance(tok, str):
            chars.append(tok)
        else:
            tid = int(tok)
            if tid == COURTESY_VOCAB.PAD_ID:
                continue
            if tid == COURTESY_VOCAB.DOT_ID:
                chars.append(".")
            elif tid == COURTESY_VOCAB.SLASH_ID:
                chars.append("/")
            elif 0 <= tid <= 9:
                chars.append(str(tid))
            else:
                raise ValueError(f"unexpected courtesy token id {tid}")
    return "".join(chars)


def _augment_pil(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    # Affine: small rotation + small translation. Avoid shear (it is the
    # one transform that actually rearranges digit order at extremes).
    angle = float(rng.uniform(-2.0, 2.0))
    tx = float(rng.uniform(-2.0, 2.0))
    ty = float(rng.uniform(-1.0, 1.0))
    im = im.rotate(angle, resample=Image.BILINEAR, fillcolor=255, translate=(tx, ty))

    # Brightness and contrast.
    im = ImageEnhance.Brightness(im).enhance(float(rng.uniform(0.85, 1.15)))
    im = ImageEnhance.Contrast(im).enhance(float(rng.uniform(0.85, 1.15)))

    # Gaussian blur with low probability — emulates camera defocus.
    if rng.random() < 0.20:
        im = im.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.2, 0.6))))

    return im


def _resize_keep_aspect(im: Image.Image, target_h: int) -> Image.Image:
    if im.height == target_h:
        return im
    scale = target_h / im.height
    new_w = max(1, int(round(im.width * scale)))
    return im.resize((new_w, target_h), resample=Image.BILINEAR)


def _to_tensor_with_padding(
    im: Image.Image, target_h: int, max_width: int, pad_value: float
) -> tuple[torch.Tensor, int]:
    arr = np.asarray(im, dtype=np.float32) / 255.0
    h, w = arr.shape
    if h != target_h:
        # safety net – callers should already have resized.
        raise ValueError(f"expected height {target_h}, got {h}")
    if w > max_width:
        # Down-scale only the width to fit; keeps the full sequence visible.
        im = im.resize((max_width, h), resample=Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        w = max_width
    if w < max_width:
        pad = np.full((target_h, max_width - w), pad_value, dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=1)
    tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)
    return tensor, w


class CourtesyDataset(Dataset[dict[str, Any]]):  # type: ignore[misc]
    """Dataset of (greyscale courtesy patch, integer label sequence) pairs."""

    def __init__(
        self,
        manifest: Path,
        *,
        crops_dir: Path | None = None,
        augment: bool = False,
        preprocess: PreprocessConfig | None = None,
        seed: int = 0,
        project_root: Path | None = None,
        char_tokenizer: CharacterCourtesyTokenizer | None = None,
    ) -> None:
        self.manifest = manifest
        self.crops_dir = crops_dir
        self.augment = augment
        self.preprocess = preprocess or PreprocessConfig()
        self._rng = np.random.default_rng(seed)
        self.paths = project_paths(project_root)
        self.records = load_all_records(self.paths)
        self.char_tokenizer = char_tokenizer

        self.ids: list[str] = []
        for cid in read_manifest(manifest):
            rec = self.records.get(cid)
            if rec is None or rec.courtesy_tokens is None:
                continue
            if crops_dir is not None:
                crop_path = crops_dir / f"{cid}.png"
                if not crop_path.exists():
                    LOGGER.warning("%s missing predicted crop at %s", cid, crop_path)
                    continue
            else:
                if rec.bbox_path is None:
                    LOGGER.warning("%s skipped – no bbox label for GT-crop mode", cid)
                    continue
                if not (self.paths["images"] / f"{cid}.tif").exists():
                    LOGGER.warning("%s skipped – missing image", cid)
                    continue
            self.ids.append(cid)

        if not self.ids:
            raise RuntimeError(
                f"manifest {manifest} produced 0 usable courtesy samples; "
                f"check crops_dir={crops_dir!s}"
            )

    # -- helpers -------------------------------------------------------------

    @property
    def num_classes(self) -> int:
        return CTCVocab.SIZE

    def _load_crop(self, check_id: str) -> Image.Image:
        if self.crops_dir is not None:
            return _open_crop(self.crops_dir / f"{check_id}.png")
        rec = self.records[check_id]
        assert rec.bbox_path is not None
        return _crop_courtesy_from_image(self.paths["images"] / f"{check_id}.tif", rec.bbox_path)

    # -- Dataset API ---------------------------------------------------------

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        check_id = self.ids[index]
        rec = self.records[check_id]
        assert rec.courtesy_tokens is not None

        im = self._load_crop(check_id)
        if self.augment:
            im = _augment_pil(im, self._rng)
        im = _resize_keep_aspect(im, self.preprocess.image_height)
        tensor, real_width = _to_tensor_with_padding(
            im,
            self.preprocess.image_height,
            self.preprocess.max_width,
            self.preprocess.pad_value,
        )

        if self.char_tokenizer is not None:
            amount_str = courtesy_tokens_to_amount_string(rec.courtesy_tokens)
            label_ids = self.char_tokenizer.encode(amount_str)
        else:
            label_ids = CTCVocab.from_tokenizer_token_list(rec.courtesy_tokens)
        return {
            "check_id": check_id,
            "image": tensor,
            "label": torch.tensor(label_ids, dtype=torch.long),
            "label_len": torch.tensor(len(label_ids), dtype=torch.long),
            "image_width": torch.tensor(real_width, dtype=torch.long),
        }


def collate_batch(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Stack samples into a CTC-friendly batch.

    Images stack directly (all are already padded to ``max_width``).
    Labels concatenate flat, with separate ``label_lengths`` per sample.
    """

    images = torch.stack([s["image"] for s in samples], dim=0)
    label_lengths = torch.stack([s["label_len"] for s in samples])
    image_widths = torch.stack([s["image_width"] for s in samples])
    labels = torch.cat([s["label"] for s in samples], dim=0)
    return {
        "check_ids": [s["check_id"] for s in samples],
        "images": images,
        "labels": labels,
        "label_lengths": label_lengths,
        "image_widths": image_widths,
    }


# Re-export so callers don't have to import from two modules.
__all__ = [
    "BBox",
    "CourtesyDataset",
    "PreprocessConfig",
    "collate_batch",
]
