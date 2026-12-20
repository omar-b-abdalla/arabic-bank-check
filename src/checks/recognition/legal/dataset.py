"""Dataset for Part C – Arabic legal amount recognition.

Sequence labels come from the **gold tokenised files** in
``NLP-Project/LegalAmounts_tokenized/`` (parsed once at audit time and
cached on each ``CheckRecord`` as ``legal_tokens``). The dataset only
performs a **vocab lookup** (``LegalTokenizer.encode_subtokens``) – it
never re-runs the rule-based ``legal_subtokenize`` because:

* training labels must align with the gold conventions (see
  ``docs/DATA_AUDIT.md`` – 5.5% of gold lists deviate from our rules);
* re-tokenising at training time would silently drift the loss target;
* gold sub-tokens have 100% vocab coverage by construction (vocab is
  built from this same union).

BiDi handling
-------------
The gold tokenised lines on disk are wrapped in BiDi control characters
that exist purely to render right-to-left bracketed lists correctly.
:func:`checks.data.tokenizers.parse_legal_tokenized_line` strips them
once at parse time, so by the time we touch ``record.legal_tokens`` they
are gone. The exact codepoints stripped are:

* ``U+202B`` RLE  – Right-to-Left Embedding (opens the bracketed list)
* ``U+202C`` PDF  – Pop Directional Formatting (closes the embedding)
* ``U+200F`` RLM  – Right-to-Left Mark
* ``U+200E`` LRM  – Left-to-Right Mark
* ``U+FEFF`` BOM  – Byte-Order Mark (only at start-of-file)

If we ever read tokenised data from a different source, this same set
must be stripped before encoding. The model has *no* token id reserved
for BiDi controls; injecting them into the vocab silently wastes
capacity on non-content.

Dual-mode crops
---------------
* GT-bbox mode (default): cropping is on the fly using the
  ``legal_amount`` (class 0) bbox. Used for smoke and any train/eval
  that does not depend on Session 2's detector.
* ``crops_dir`` mode: pre-cropped PNGs at
  ``data/crops/<split>/legal/<id>.png``.

Image preprocessing
-------------------
Grayscale, fixed height 64 px (Arabic glyphs need more vertical room
than digits because of dots and diacritic-stems), aspect-preserving
resize, right-pad to ``max_width`` (default 512). Augmentations are
**conservative**: small affine, brightness/contrast, blur. **Shear is
disabled** – Arabic ligatures rearrange under shear in ways that change
which glyph is produced.

Each sample yields a dict with shapes::

    image     : (1, 64, max_width)         float32 in [0, 1]
    label     : (L,)                        int64 (sub-token ids)
    label_len : ()                          int64
    image_width: ()                         int64 (real width before pad)
    check_id  : str
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch.utils.data import Dataset

from checks.data.audit import load_all_records, project_paths
from checks.data.char_tokenizer import CharacterLegalTokenizer
from checks.data.dataset import parse_bbox_file, read_manifest
from checks.data.tokenizers import LegalTokenizer

LabelFormat = Literal["subword", "character"]

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class LegalPreprocessConfig:
    """Image preprocessing parameters shared by training and eval.

    ``flip_horizontal`` mirrors each crop left-to-right before resize /
    pad. The reference paper does this so the visual order of Arabic
    glyphs (RTL) matches the LTR order of CTC label emission. Our
    transformer + sub-token path leaves the flag at ``False`` because
    the autoregressive decoder doesn't depend on visual / label order
    being co-aligned; the character-level CRNN path turns it on to
    replicate the paper's setup.
    """

    image_height: int = 64
    max_width: int = 512
    pad_value: float = 1.0
    flip_horizontal: bool = False


def _crop_legal_from_image(image_path: Path, bbox_path: Path) -> Image.Image:
    boxes = parse_bbox_file(bbox_path)
    legal_box = next((b for b in boxes if b.class_id == 0), None)
    if legal_box is None:
        raise RuntimeError(f"no legal_amount bbox in {bbox_path}")
    with Image.open(image_path) as im:
        im.load()
        gray = im.convert("L")
        x0, y0, x1, y1 = legal_box.to_xyxy(gray.width, gray.height)
        return gray.crop((x0, y0, x1, y1))


def _open_crop(path: Path) -> Image.Image:
    with Image.open(path) as im:
        im.load()
        return im.convert("L")


def _augment_pil(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    angle = float(rng.uniform(-1.5, 1.5))
    tx = float(rng.uniform(-3.0, 3.0))
    ty = float(rng.uniform(-1.5, 1.5))
    im = im.rotate(angle, resample=Image.BILINEAR, fillcolor=255, translate=(tx, ty))

    im = ImageEnhance.Brightness(im).enhance(float(rng.uniform(0.85, 1.15)))
    im = ImageEnhance.Contrast(im).enhance(float(rng.uniform(0.85, 1.15)))

    if rng.random() < 0.20:
        im = im.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(0.2, 0.7))))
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
        raise ValueError(f"expected height {target_h}, got {h}")
    if w > max_width:
        im = im.resize((max_width, h), resample=Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
        w = max_width
    if w < max_width:
        pad = np.full((target_h, max_width - w), pad_value, dtype=np.float32)
        arr = np.concatenate([arr, pad], axis=1)
    tensor = torch.from_numpy(arr).unsqueeze(0)  # (1, H, W)
    return tensor, w


class LegalDataset(Dataset[dict[str, Any]]):  # type: ignore[misc]
    """Dataset of (greyscale legal patch, label id list) pairs.

    ``label_format`` selects between two label streams:

    * ``"subword"`` (default): integer ids from the gold sub-token
      vocab (:class:`LegalTokenizer`). Used by the transformer encoder-
      decoder and the CRNN sub-word ablation.
    * ``"character"``: integer ids from the per-character vocab
      (:class:`CharacterLegalTokenizer`) over the **reconstructed**
      Arabic string ``reconstruct_arabic(rec.legal_tokens)``. Used by
      the paper-aligned CRNN-character model.

    When ``label_format == "character"``, the constructor's
    ``tokenizer`` argument may be either a :class:`LegalTokenizer`
    (whose vocab is then ignored) or a :class:`CharacterLegalTokenizer`;
    we accept the former for backwards-compatibility with the existing
    training loops that always pass a sub-word tokenizer.
    """

    def __init__(
        self,
        manifest: Path,
        tokenizer: LegalTokenizer | CharacterLegalTokenizer,
        *,
        crops_dir: Path | None = None,
        augment: bool = False,
        preprocess: LegalPreprocessConfig | None = None,
        seed: int = 0,
        project_root: Path | None = None,
        label_format: LabelFormat = "subword",
        char_tokenizer: CharacterLegalTokenizer | None = None,
    ) -> None:
        self.manifest = manifest
        self.tokenizer = tokenizer
        self.crops_dir = crops_dir
        self.augment = augment
        self.preprocess = preprocess or LegalPreprocessConfig()
        self._rng = np.random.default_rng(seed)
        self.paths = project_paths(project_root)
        self.records = load_all_records(self.paths)
        self.label_format: LabelFormat = label_format
        self.char_tokenizer: CharacterLegalTokenizer | None
        if label_format == "character":
            if isinstance(tokenizer, CharacterLegalTokenizer):
                self.char_tokenizer = tokenizer
            elif char_tokenizer is not None:
                self.char_tokenizer = char_tokenizer
            else:
                # Fall back to loading the persisted vocab. Callers that
                # forgot to pass a CharacterLegalTokenizer get a clean
                # error rather than a hidden mis-encoding.
                vocab_path = self.paths["manifests"] / "legal_char_vocab.json"
                if not vocab_path.exists():
                    raise RuntimeError(
                        f"label_format='character' but no char_tokenizer was "
                        f"passed and no vocab found at {vocab_path}. Run "
                        "scripts/build_char_vocab.py first."
                    )
                self.char_tokenizer = CharacterLegalTokenizer.load(vocab_path)
        else:
            self.char_tokenizer = None

        self.ids: list[str] = []
        for cid in read_manifest(manifest):
            rec = self.records.get(cid)
            if rec is None or rec.legal_tokens is None:
                continue
            if crops_dir is not None:
                if not (crops_dir / f"{cid}.png").exists():
                    LOGGER.warning("%s missing predicted crop", cid)
                    continue
            else:
                if rec.bbox_path is None:
                    continue
                if not (self.paths["images"] / f"{cid}.tif").exists():
                    continue
            self.ids.append(cid)

        if not self.ids:
            raise RuntimeError(
                f"manifest {manifest} produced 0 usable legal samples; "
                f"check crops_dir={crops_dir!s}"
            )

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    # -- Dataset API ---------------------------------------------------------

    def __len__(self) -> int:
        return len(self.ids)

    def _load_crop(self, check_id: str) -> Image.Image:
        if self.crops_dir is not None:
            return _open_crop(self.crops_dir / f"{check_id}.png")
        rec = self.records[check_id]
        assert rec.bbox_path is not None
        return _crop_legal_from_image(self.paths["images"] / f"{check_id}.tif", rec.bbox_path)

    def __getitem__(self, index: int) -> dict[str, Any]:
        check_id = self.ids[index]
        rec = self.records[check_id]
        assert rec.legal_tokens is not None

        im = self._load_crop(check_id)
        if self.preprocess.flip_horizontal:
            im = ImageOps.mirror(im)
        if self.augment:
            im = _augment_pil(im, self._rng)
        im = _resize_keep_aspect(im, self.preprocess.image_height)
        tensor, real_width = _to_tensor_with_padding(
            im,
            self.preprocess.image_height,
            self.preprocess.max_width,
            self.preprocess.pad_value,
        )

        if self.label_format == "character":
            assert self.char_tokenizer is not None
            # Lazy import to break the dataset ↔ evaluate cycle.
            from checks.recognition.legal.evaluate import reconstruct_arabic

            arabic_string = reconstruct_arabic(rec.legal_tokens)
            ids = self.char_tokenizer.encode(arabic_string)
            return {
                "check_id": check_id,
                "image": tensor,
                "label": torch.tensor(ids, dtype=torch.long),
                "label_len": torch.tensor(len(ids), dtype=torch.long),
                "image_width": torch.tensor(real_width, dtype=torch.long),
            }

        # ``encode_subtokens`` is a pure vocab lookup (no rule-based
        # re-tokenisation), so the gold conventions reach the loss
        # target unchanged.
        assert isinstance(
            self.tokenizer, LegalTokenizer
        ), "subword label_format requires a LegalTokenizer"
        ids = self.tokenizer.encode_subtokens(rec.legal_tokens)
        return {
            "check_id": check_id,
            "image": tensor,
            "label": torch.tensor(ids, dtype=torch.long),
            "label_len": torch.tensor(len(ids), dtype=torch.long),
            "image_width": torch.tensor(real_width, dtype=torch.long),
        }


def collate_legal_batch(samples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Stack samples for the transformer encoder-decoder.

    Labels are right-padded to a common length using ``PAD_ID``. The
    transformer needs an attention mask to ignore PAD positions during
    cross-attention; we expose ``label_lengths`` so the model can build
    that mask itself (avoiding two paths to the same information).
    """

    images = torch.stack([s["image"] for s in samples])
    image_widths = torch.stack([s["image_width"] for s in samples])
    label_lengths = torch.stack([s["label_len"] for s in samples])
    max_len = int(label_lengths.max().item())

    padded = torch.full((len(samples), max_len), LegalTokenizer.PAD_ID, dtype=torch.long)
    for i, s in enumerate(samples):
        ids = s["label"]
        padded[i, : ids.shape[0]] = ids

    return {
        "check_ids": [s["check_id"] for s in samples],
        "images": images,
        "image_widths": image_widths,
        "labels": padded,
        "label_lengths": label_lengths,
    }


__all__ = [
    "LegalDataset",
    "LegalPreprocessConfig",
    "collate_legal_batch",
]
