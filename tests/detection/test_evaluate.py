"""IoU + metric aggregation tests with hand-computed reference values.

Each case below carries the algebra in the docstring so the assertions
remain auditable when read in isolation. The metric module is the only
place we will rely on for grading-style numbers, so we keep this file
load-bearing.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from checks.detection.evaluate import (
    PerImageRow,
    aggregate_metrics,
    best_match_iou,
    iou_matrix,
    iou_xyxy,
)

# ---------------------------------------------------------------------------
# IoU primitives
# ---------------------------------------------------------------------------


def test_iou_xyxy_identical_boxes_is_one() -> None:
    box = (10.0, 10.0, 30.0, 30.0)
    assert iou_xyxy(box, box) == pytest.approx(1.0)


def test_iou_xyxy_disjoint_is_zero() -> None:
    a = (0.0, 0.0, 10.0, 10.0)
    b = (20.0, 20.0, 30.0, 30.0)
    assert iou_xyxy(a, b) == 0.0


def test_iou_xyxy_half_overlap() -> None:
    """A 10×10 box and a 10×10 box shifted +5 in x.

    inter = 5 * 10 = 50
    union = 100 + 100 - 50 = 150
    IoU   = 50 / 150 = 1/3
    """

    a = (0.0, 0.0, 10.0, 10.0)
    b = (5.0, 0.0, 15.0, 10.0)
    assert iou_xyxy(a, b) == pytest.approx(1.0 / 3.0)


def test_iou_xyxy_one_inside_the_other() -> None:
    """A 10×10 outer and a 4×4 inner.

    inter = 4 * 4 = 16
    union = 100 + 16 - 16 = 100
    IoU   = 16 / 100 = 0.16
    """

    outer = (0.0, 0.0, 10.0, 10.0)
    inner = (3.0, 3.0, 7.0, 7.0)
    assert iou_xyxy(outer, inner) == pytest.approx(0.16)


def test_iou_xyxy_touching_edge_is_zero() -> None:
    a = (0.0, 0.0, 10.0, 10.0)
    b = (10.0, 0.0, 20.0, 10.0)
    assert iou_xyxy(a, b) == 0.0


def test_iou_matrix_matches_pairwise_iou_xyxy() -> None:
    gt = np.array(
        [
            [0.0, 0.0, 10.0, 10.0],
            [20.0, 20.0, 40.0, 40.0],
        ]
    )
    pred = np.array(
        [
            [5.0, 0.0, 15.0, 10.0],  # half overlap with GT0
            [22.0, 22.0, 38.0, 38.0],  # inside GT1
            [100.0, 100.0, 110.0, 110.0],  # disjoint from both
        ]
    )
    matrix = iou_matrix(gt, pred)
    for i in range(2):
        for j in range(3):
            assert matrix[i, j] == pytest.approx(iou_xyxy(tuple(gt[i]), tuple(pred[j])))


def test_iou_matrix_handles_empty_inputs() -> None:
    empty = np.empty((0, 4))
    one = np.array([[0.0, 0.0, 10.0, 10.0]])
    assert iou_matrix(empty, one).shape == (0, 1)
    assert iou_matrix(one, empty).shape == (1, 0)
    assert iou_matrix(empty, empty).shape == (0, 0)


# ---------------------------------------------------------------------------
# best_match_iou
# ---------------------------------------------------------------------------


def test_best_match_iou_picks_max_per_gt() -> None:
    gt = np.array([[0.0, 0.0, 10.0, 10.0]])
    pred = np.array(
        [
            [5.0, 0.0, 15.0, 10.0],  # IoU 1/3
            [0.0, 0.0, 10.0, 10.0],  # IoU 1.0  ← winner
            [3.0, 3.0, 7.0, 7.0],  # IoU 0.16
        ]
    )
    assert best_match_iou(gt, pred) == [pytest.approx(1.0)]


def test_best_match_iou_no_predictions_yields_zero() -> None:
    gt = np.array([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    pred = np.empty((0, 4))
    assert best_match_iou(gt, pred) == [0.0, 0.0]


def test_best_match_iou_no_gt_yields_empty() -> None:
    assert best_match_iou(np.empty((0, 4)), np.array([[0.0, 0.0, 10.0, 10.0]])) == []


# ---------------------------------------------------------------------------
# Metric aggregation
# ---------------------------------------------------------------------------


def test_aggregate_metrics_per_class_and_overall() -> None:
    """Construct three rows with known IoUs:

      - class 0:  0.95, 0.40
      - class 1:  0.80

    Mean IoU class 0 = 0.675; class 1 = 0.80; overall = (0.95 + 0.40 + 0.80)/3 ≈ 0.7167.
    Acc@0.50 class 0 = 1/2;   class 1 = 1/1;   overall = 2/3.
    Acc@0.75 class 0 = 1/2;   class 1 = 1/1;   overall = 2/3.
    Acc@0.90 class 0 = 1/2;   class 1 = 0/1;   overall = 1/3.
    """

    rows = [
        PerImageRow("ac00001", 0, "legal_amount", 0.95, True),
        PerImageRow("ac00002", 0, "legal_amount", 0.40, True),
        PerImageRow("ac00003", 1, "courtesy_amount", 0.80, True),
    ]
    metrics = aggregate_metrics(rows)
    assert set(metrics) == {"legal_amount", "courtesy_amount", "overall"}
    assert metrics["legal_amount"]["n_gt"] == 2.0
    assert metrics["courtesy_amount"]["n_gt"] == 1.0
    assert metrics["overall"]["n_gt"] == 3.0
    assert metrics["legal_amount"]["mean_iou"] == pytest.approx(0.675)
    assert metrics["courtesy_amount"]["mean_iou"] == pytest.approx(0.80)
    assert metrics["overall"]["mean_iou"] == pytest.approx((0.95 + 0.40 + 0.80) / 3.0)
    assert metrics["legal_amount"]["acc@0.50"] == pytest.approx(0.5)
    assert metrics["courtesy_amount"]["acc@0.50"] == pytest.approx(1.0)
    assert metrics["overall"]["acc@0.50"] == pytest.approx(2.0 / 3.0)
    assert metrics["overall"]["acc@0.75"] == pytest.approx(2.0 / 3.0)
    assert metrics["overall"]["acc@0.90"] == pytest.approx(1.0 / 3.0)


def test_aggregate_metrics_no_predictions_means_zero_iou() -> None:
    rows = [
        PerImageRow("ac00001", 0, "legal_amount", 0.0, False),
        PerImageRow("ac00002", 1, "courtesy_amount", 0.0, False),
    ]
    metrics = aggregate_metrics(rows)
    assert metrics["overall"]["mean_iou"] == 0.0
    assert metrics["overall"]["acc@0.50"] == 0.0
    assert metrics["overall"]["acc@0.75"] == 0.0
    assert metrics["overall"]["acc@0.90"] == 0.0


def test_iou_matrix_dtype_is_float64() -> None:
    gt = np.array([[0.0, 0.0, 1.0, 1.0]])
    pred = np.array([[0.0, 0.0, 1.0, 1.0]])
    out = iou_matrix(gt, pred)
    assert out.dtype == np.float64
    assert math.isclose(out[0, 0], 1.0)
