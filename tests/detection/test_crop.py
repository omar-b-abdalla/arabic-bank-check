"""Round-trip tests for :func:`checks.detection.crop.extract_crops`.

We synthesise a 100×100 image with two coloured rectangles and check that
the cropped patches contain only those colours, that boxes outside the
image bounds are clamped, and that competing predictions of the same
class collapse to the highest-confidence one.
"""

from __future__ import annotations

import numpy as np

from checks.detection.crop import Prediction, extract_crops


def _make_image() -> np.ndarray:
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    # legal rectangle (red), x in [10, 60), y in [70, 90)
    img[70:90, 10:60] = (255, 0, 0)
    # courtesy rectangle (blue), x in [70, 95), y in [40, 55)
    img[40:55, 70:95] = (0, 0, 255)
    return img


def test_extract_crops_returns_correct_regions() -> None:
    img = _make_image()
    preds = [
        Prediction(class_id=0, xyxy=(10.0, 70.0, 60.0, 90.0), confidence=0.9),
        Prediction(class_id=1, xyxy=(70.0, 40.0, 95.0, 55.0), confidence=0.8),
    ]
    crops = extract_crops(img, preds)

    assert set(crops) == {"legal_amount", "courtesy_amount"}
    legal = crops["legal_amount"]
    courtesy = crops["courtesy_amount"]

    assert legal.shape == (20, 50, 3)
    assert courtesy.shape == (15, 25, 3)
    # The legal crop should be uniformly red, the courtesy uniformly blue.
    assert (legal == np.array([255, 0, 0])).all()
    assert (courtesy == np.array([0, 0, 255])).all()


def test_extract_crops_picks_highest_confidence_per_class() -> None:
    img = _make_image()
    preds = [
        Prediction(class_id=0, xyxy=(0.0, 0.0, 100.0, 100.0), confidence=0.2),
        Prediction(class_id=0, xyxy=(10.0, 70.0, 60.0, 90.0), confidence=0.9),
    ]
    crops = extract_crops(img, preds)
    # The high-confidence box wins → 20×50 red region, not a 100×100 patch.
    assert crops["legal_amount"].shape == (20, 50, 3)


def test_extract_crops_clamps_out_of_bounds_box() -> None:
    img = _make_image()
    preds = [
        Prediction(class_id=0, xyxy=(-50.0, -50.0, 200.0, 200.0), confidence=1.0),
    ]
    crops = extract_crops(img, preds)
    assert crops["legal_amount"].shape == (100, 100, 3)


def test_extract_crops_skips_unknown_class_id() -> None:
    img = _make_image()
    preds = [
        Prediction(class_id=42, xyxy=(0.0, 0.0, 10.0, 10.0), confidence=1.0),
    ]
    assert extract_crops(img, preds) == {}


def test_extract_crops_returns_empty_dict_when_no_predictions() -> None:
    assert extract_crops(_make_image(), []) == {}
