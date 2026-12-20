"""Tests for the mutual-improvement helpers on synthetic CTC inputs."""

from __future__ import annotations

import math

import numpy as np

from checks.recognition.courtesy.model import CTCVocab
from checks.verification.mutual_improvement import (
    apply_courtesy_constraint,
)


def _peaked_log_probs(sequence: list[int], blank_id: int, vocab_size: int) -> np.ndarray:
    """Build a log-prob matrix whose argmax sequence is ``sequence``.

    Each timestep concentrates almost all mass on one class. The output
    has shape ``(T, C)`` and is in log-space.
    """

    T = len(sequence)
    log_probs = np.full((T, vocab_size), math.log(1e-6), dtype=np.float64)
    for t, idx in enumerate(sequence):
        log_probs[t, idx] = math.log(1.0 - 1e-5 * (vocab_size - 1))
    # Re-normalise rows so they're proper log-probabilities.
    for t in range(T):
        log_probs[t] -= np.log(np.exp(log_probs[t]).sum())
    return log_probs


def test_apply_courtesy_constraint_matches_target_when_aligned() -> None:
    """Logits peaked on [1, 5, 0, 0] (i.e. "1500") should yield finite
    log-prob for the target "1500" and a near-zero (≈ 1.0) probability
    of alignment up to numerical precision.
    """

    blank = CTCVocab.BLANK
    sequence = [1, 5, 0, 0]
    # Inject blanks between digits so the CTC alignment is unambiguous.
    extended = [1, blank, 5, blank, 0, blank, 0]
    log_probs = _peaked_log_probs(extended, blank_id=blank, vocab_size=CTCVocab.SIZE)
    constraint = apply_courtesy_constraint(log_probs, "1500", blank_id=blank)
    assert constraint.target_ids == sequence
    assert constraint.matches_target is True
    # The peaked alignment should produce a log-prob very close to 0.
    assert constraint.log_prob > -1.0


def test_apply_courtesy_constraint_low_prob_when_target_disagrees() -> None:
    """Logits peaked on [9, 9, 9, 9] should give a negligible CTC
    log-prob for the constrained target "1500".
    """

    blank = CTCVocab.BLANK
    log_probs = _peaked_log_probs([9, 9, 9, 9, 9, 9, 9], blank_id=blank, vocab_size=CTCVocab.SIZE)
    constraint = apply_courtesy_constraint(log_probs, "1500", blank_id=blank)
    assert constraint.target_ids == [1, 5, 0, 0]
    assert math.isfinite(constraint.log_prob)
    assert constraint.log_prob < -10.0


def test_apply_courtesy_constraint_returns_minus_inf_for_too_short_input() -> None:
    """When ``T`` is shorter than ``2 * len(target) - 1`` (the number of
    extended states needed for a CTC alignment with blanks between
    duplicates), the forward DP returns ``-inf``.
    """

    blank = CTCVocab.BLANK
    # Only 2 timesteps for a 5-digit target → impossible.
    log_probs = _peaked_log_probs([1, blank], blank_id=blank, vocab_size=CTCVocab.SIZE)
    constraint = apply_courtesy_constraint(log_probs, "12345", blank_id=blank)
    assert constraint.matches_target is False
    assert math.isinf(constraint.log_prob)


def test_apply_courtesy_constraint_handles_decimal_and_slash() -> None:
    """The DOT and SLASH ids must be reachable in the constrained target."""

    blank = CTCVocab.BLANK
    constraint = apply_courtesy_constraint(
        _peaked_log_probs(
            [1, blank, 0, blank, CTCVocab.DOT, blank, 5],
            blank_id=blank,
            vocab_size=CTCVocab.SIZE,
        ),
        "10.5",
        blank_id=blank,
    )
    assert constraint.target_ids == [1, 0, CTCVocab.DOT, 5]
    assert constraint.matches_target


def test_apply_courtesy_constraint_rejects_invalid_blank_id() -> None:
    import pytest

    log_probs = np.zeros((4, CTCVocab.SIZE), dtype=np.float64)
    with pytest.raises(ValueError):
        apply_courtesy_constraint(log_probs, "12", blank_id=999)


def test_apply_courtesy_constraint_rejects_wrong_shape() -> None:
    import pytest

    log_probs = np.zeros((CTCVocab.SIZE,), dtype=np.float64)
    with pytest.raises(ValueError):
        apply_courtesy_constraint(log_probs, "12", blank_id=CTCVocab.BLANK)
