"""End-to-end pipeline: detection → recognition → verification.

Wires the three model checkpoints from Sessions 2-4 into a single
``process_check(image_path, models)`` call that returns a structured
:class:`CheckResult` covering every intermediate. The cloud-time
campaign script just iterates over a manifest calling this.

Robustness contract
-------------------
The pipeline is designed to **never raise** on a single check. If any
sub-stage fails (no detections, no crop possible, decoder explodes), the
corresponding fields on :class:`CheckResult` come back as ``None`` /
empty strings and the failure is recorded in ``warnings``. Callers can
then decide whether to drop or re-run the check; we don't want a single
malformed cheque to kill a 600-image batch.

Input shapes
------------
* ``image_path``: filesystem path to a ``.tif`` or ``.png``. Loaded
  via Pillow → RGB so the same model that ate the smoke checkpoints
  during training sees the same channel count.
* ``models``: a :class:`LoadedModels` carrying the three torch modules
  and the legal tokenizer / vocab. Build with :func:`load_models` once
  per process.

Output JSON shape
-----------------
``CheckResult.to_dict()`` produces::

    {
      "check_id":          "ac01234",
      "detection": {
        "bboxes": [{class_id, class_name, xyxy, confidence}, ...],
        "warnings": [...]
      },
      "courtesy": {
        "text":       "1500",
        "ctc_ids":    [...],
        "warnings":   [...]
      },
      "legal": {
        "subtokens":            [...],
        "reconstructed_string": "ألف و خمسمائة ريال",
        "warnings":             [...]
      },
      "verification": VerificationResult.to_dict()
    }

This is the structural contract the report's evaluation harness will
read. Adding fields is fine; renaming them needs a deliberate version
bump.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from checks.detection.crop import (
    CLASS_ID_TO_NAME,
    Prediction,
    _best_per_class,
    _clamp_xyxy,
)
from checks.recognition.courtesy.dataset import (
    PreprocessConfig as CourtesyPrep,
)
from checks.recognition.courtesy.dataset import (
    _resize_keep_aspect as _resize_courtesy,
)
from checks.recognition.courtesy.dataset import (
    _to_tensor_with_padding as _pad_courtesy,
)
from checks.recognition.courtesy.loader import LoadedCourtesy, load_courtesy_model
from checks.recognition.legal.dataset import (
    LegalPreprocessConfig as LegalPrep,
)
from checks.recognition.legal.dataset import (
    _resize_keep_aspect as _resize_legal,
)
from checks.recognition.legal.dataset import (
    _to_tensor_with_padding as _pad_legal,
)
from checks.recognition.legal.loader import LoadedLegal, load_legal_model
from checks.verification.mutual_improvement import (
    apply_courtesy_constraint,
)
from checks.verification.verify import VerificationResult, verify
from checks.verification.words_to_int import parse_amount

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Loaded state
# ---------------------------------------------------------------------------


@dataclass
class LoadedModels:
    detection: Any  # ultralytics.YOLO – no public type stub.
    courtesy: LoadedCourtesy
    legal: LoadedLegal
    device: str = "cpu"
    courtesy_prep: CourtesyPrep = field(default_factory=CourtesyPrep)
    legal_prep: LegalPrep = field(default_factory=LegalPrep)
    detection_imgsz: int = 1280


def load_models(
    detection_ckpt: Path,
    courtesy_ckpt: Path,
    legal_ckpt: Path,
    *,
    legal_vocab_path: Path,
    char_vocab_path: Path,
    device: str = "cpu",
    detection_imgsz: int = 1280,
) -> LoadedModels:
    """Load the three checkpoints once.

    Courtesy and legal checkpoints carry an ``architecture`` field
    that drives the loader dispatch; pipeline code below stays
    architecture-agnostic. See ``loader.py`` in each recognition
    module for the mapping.
    """

    from ultralytics import YOLO

    LOGGER.info("loading detection checkpoint %s", detection_ckpt)
    detector = YOLO(str(detection_ckpt))

    LOGGER.info("loading courtesy checkpoint %s", courtesy_ckpt)
    courtesy = load_courtesy_model(courtesy_ckpt, map_location=device)
    courtesy.model.to(device).eval()
    LOGGER.info("  ↳ courtesy architecture=%s", courtesy.architecture)

    LOGGER.info("loading legal checkpoint %s", legal_ckpt)
    legal = load_legal_model(
        legal_ckpt,
        legal_vocab_path=legal_vocab_path,
        char_vocab_path=char_vocab_path,
        map_location=device,
    )
    legal.model.to(device).eval()
    LOGGER.info("  ↳ legal architecture=%s", legal.architecture)

    # Default preprocessing geometries to whatever each loader reported
    # (driven by the training-time hyperparameters baked in the loader).
    courtesy_prep = CourtesyPrep(image_height=courtesy.image_height, max_width=courtesy.max_width)
    legal_prep = LegalPrep(
        image_height=legal.image_height,
        max_width=legal.max_width,
        flip_horizontal=legal.flip_horizontal,
    )

    return LoadedModels(
        detection=detector,
        courtesy=courtesy,
        legal=legal,
        device=device,
        detection_imgsz=detection_imgsz,
        courtesy_prep=courtesy_prep,
        legal_prep=legal_prep,
    )


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class DetectionPart:
    bboxes: list[Prediction] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bboxes": [
                {
                    "class_id": b.class_id,
                    "class_name": CLASS_ID_TO_NAME.get(b.class_id, str(b.class_id)),
                    "xyxy": list(b.xyxy),
                    "confidence": b.confidence,
                }
                for b in self.bboxes
            ],
            "warnings": list(self.warnings),
        }


@dataclass
class CourtesyPart:
    text: str = ""
    ctc_ids: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "ctc_ids": list(self.ctc_ids),
            "warnings": list(self.warnings),
        }


@dataclass
class LegalPart:
    subtokens: list[str] = field(default_factory=list)
    reconstructed_string: str = ""
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subtokens": list(self.subtokens),
            "reconstructed_string": self.reconstructed_string,
            "warnings": list(self.warnings),
        }


@dataclass
class CheckResult:
    check_id: str
    detection: DetectionPart
    courtesy: CourtesyPart
    legal: LegalPart
    verification: VerificationResult | None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "detection": self.detection.to_dict(),
            "courtesy": self.courtesy.to_dict(),
            "legal": self.legal.to_dict(),
            "verification": self.verification.to_dict() if self.verification else None,
            "warnings": list(self.warnings),
        }


# ---------------------------------------------------------------------------
# Stage helpers
# ---------------------------------------------------------------------------


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        im.load()
        return im.convert("RGB")


def _detect(image: Image.Image, models: LoadedModels) -> DetectionPart:
    arr = np.asarray(image)
    results = models.detection.predict(
        source=arr,
        imgsz=models.detection_imgsz,
        device=models.device,
        verbose=False,
    )
    out = DetectionPart()
    if not results:
        out.warnings.append("detector returned no results")
        return out
    result = results[0]
    if result.boxes is None or len(result.boxes) == 0:
        out.warnings.append("no bounding boxes detected")
        return out
    xyxy = result.boxes.xyxy.cpu().numpy()
    cls = result.boxes.cls.cpu().numpy().astype(np.int64)
    conf = result.boxes.conf.cpu().numpy()
    for i in range(len(cls)):
        out.bboxes.append(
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
    return out


def _crop_for_class(
    image: Image.Image, predictions: list[Prediction], class_id: int
) -> Image.Image | None:
    best = _best_per_class(predictions).get(class_id)
    if best is None:
        return None
    x0, y0, x1, y1 = _clamp_xyxy(best.xyxy, image.width, image.height)
    return image.convert("L").crop((x0, y0, x1, y1))


def _decode_courtesy(
    crop: Image.Image, models: LoadedModels, *, return_logits: bool = False
) -> tuple[CourtesyPart, np.ndarray | None]:
    cfg = models.courtesy_prep
    resized = _resize_courtesy(crop, cfg.image_height)
    tensor, _ = _pad_courtesy(resized, cfg.image_height, cfg.max_width, cfg.pad_value)
    batch = tensor.unsqueeze(0).to(models.device)
    with torch.no_grad():
        logits = models.courtesy.model(batch)
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    decoded = models.courtesy.model.greedy_decode(logits)[0]
    text = models.courtesy.decode(decoded)
    part = CourtesyPart(text=text, ctc_ids=list(decoded))
    if return_logits:
        # Single-batch slice: (T, B, C) → (T, C).
        return part, log_probs[:, 0, :].cpu().numpy()
    return part, None


def _decode_legal(crop: Image.Image, models: LoadedModels) -> LegalPart:
    cfg = models.legal_prep
    resized = _resize_legal(crop, cfg.image_height)
    tensor, _ = _pad_legal(resized, cfg.image_height, cfg.max_width, cfg.pad_value)
    batch = tensor.unsqueeze(0).to(models.device)
    reconstructed = models.legal.recognize(batch)
    # ``subtokens`` is the transformer-era audit field; for the
    # character path it stays empty (the recognise step skips
    # sub-tokenisation entirely).
    return LegalPart(subtokens=[], reconstructed_string=reconstructed)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def process_check(
    image_path: Path,
    models: LoadedModels,
    *,
    enable_mutual_improvement: bool = False,
) -> CheckResult:
    """Run the full pipeline on one cheque image.

    When ``enable_mutual_improvement`` is set and the initial verification
    disagrees, the pipeline scores the legal-parsed digit string under
    the courtesy CTC log-probs and replaces the courtesy text if that
    constrained alignment is at least as plausible as the greedy decode.
    The original courtesy text is preserved in ``courtesy.warnings``.
    """

    check_id = image_path.stem
    image = _load_rgb(image_path)

    detection = _detect(image, models)

    courtesy = CourtesyPart()
    legal = LegalPart()
    verification: VerificationResult | None = None
    pipeline_warnings: list[str] = []
    courtesy_log_probs: np.ndarray | None = None

    courtesy_crop = _crop_for_class(image, detection.bboxes, class_id=1)
    legal_crop = _crop_for_class(image, detection.bboxes, class_id=0)

    if courtesy_crop is None:
        courtesy.warnings.append("no courtesy bbox – skipping recognition")
    else:
        try:
            courtesy, courtesy_log_probs = _decode_courtesy(
                courtesy_crop, models, return_logits=enable_mutual_improvement
            )
        except Exception as exc:
            courtesy.warnings.append(f"courtesy decode failed: {exc!r}")

    if legal_crop is None:
        legal.warnings.append("no legal bbox – skipping recognition")
    else:
        try:
            legal = _decode_legal(legal_crop, models)
        except Exception as exc:
            legal.warnings.append(f"legal decode failed: {exc!r}")

    if courtesy.text or legal.reconstructed_string:
        try:
            verification = verify(courtesy.text, legal.reconstructed_string)
        except Exception as exc:
            pipeline_warnings.append(f"verification failed: {exc!r}")
    else:
        pipeline_warnings.append("verification skipped – both predictions empty")

    if (
        enable_mutual_improvement
        and verification is not None
        and not verification.match
        and courtesy_log_probs is not None
        and legal.reconstructed_string
    ):
        try:
            new_courtesy, new_verification, note = _mutual_improve(
                courtesy=courtesy,
                courtesy_log_probs=courtesy_log_probs,
                legal=legal,
                blank_id=models.courtesy.blank_id,
            )
            pipeline_warnings.append(note)
            if new_verification is not None:
                courtesy = new_courtesy
                verification = new_verification
        except Exception as exc:
            pipeline_warnings.append(f"mutual_improvement failed: {exc!r}")

    return CheckResult(
        check_id=check_id,
        detection=detection,
        courtesy=courtesy,
        legal=legal,
        verification=verification,
        warnings=pipeline_warnings,
    )


def _mutual_improve(
    *,
    courtesy: CourtesyPart,
    courtesy_log_probs: np.ndarray,
    legal: LegalPart,
    blank_id: int,
) -> tuple[CourtesyPart, VerificationResult | None, str]:
    """Try to fix a verification mismatch by aligning courtesy to the legal value.

    Score the legal-suggested digit string under the courtesy CTC head;
    if that score is within ~5 nats of the greedy decode (or the greedy
    is itself unreachable), swap the courtesy text and re-verify.
    Returns ``(new_courtesy, new_verification, explanation)``;
    ``new_verification`` is ``None`` when no swap happened so the caller
    can keep the original.
    """

    parsed_legal = parse_amount(legal.reconstructed_string)
    if parsed_legal.value <= 0:
        return courtesy, None, "mutual_improvement skipped: legal parse value is 0"

    legal_digit_str = str(parsed_legal.value)
    suggestion = apply_courtesy_constraint(courtesy_log_probs, legal_digit_str, blank_id=blank_id)
    if not suggestion.matches_target:
        return (
            courtesy,
            None,
            (
                f"mutual_improvement skipped: legal {legal_digit_str!r} "
                "is not realisable under the courtesy emissions"
            ),
        )

    greedy_score = apply_courtesy_constraint(
        courtesy_log_probs, courtesy.text or "0", blank_id=blank_id
    )
    if greedy_score.matches_target and suggestion.log_prob < greedy_score.log_prob - 5.0:
        return (
            courtesy,
            None,
            (
                f"mutual_improvement: keeping courtesy ({courtesy.text!r}, "
                f"log_prob={greedy_score.log_prob:.2f}) over legal-suggested "
                f"({legal_digit_str!r}, log_prob={suggestion.log_prob:.2f})"
            ),
        )

    new_text = legal_digit_str
    new_courtesy = CourtesyPart(
        text=new_text,
        ctc_ids=list(suggestion.target_ids),
        warnings=[*courtesy.warnings, f"original_courtesy_text={courtesy.text!r}"],
    )
    new_verification = verify(new_text, legal.reconstructed_string)
    note = (
        f"mutual_improvement: courtesy {courtesy.text!r} → {new_text!r} "
        f"(legal log_prob={suggestion.log_prob:.2f})"
    )
    return new_courtesy, new_verification, note
