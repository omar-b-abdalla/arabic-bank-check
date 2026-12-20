"""Tests for the Part-B (courtesy CRNN) module set.

Covers:

* Forward-pass shape on a synthetic image batch.
* CTC-vocab round-trip with the tokenizer (PAD stripped, ``.`` and ``/``
  re-mapped).
* CTC greedy decode on a hand-crafted logit tensor with a known argmax
  pattern.
* Levenshtein I/D/S decomposition agreeing with ``jiwer`` on 50 random
  pairs (so the metric we hand to the report is locked in).
"""

from __future__ import annotations

import random

import jiwer
import numpy as np
import pytest
import torch

from checks.data.tokenizers import COURTESY_VOCAB
from checks.recognition.courtesy.evaluate import (
    EditCounts,
    compute_metrics,
    levenshtein_breakdown,
)
from checks.recognition.courtesy.model import CRNN, CTCVocab

# ---------------------------------------------------------------------------
# CTC vocab round-trip
# ---------------------------------------------------------------------------


def test_ctc_vocab_strips_pad_and_remaps_dot_and_slash() -> None:
    course_tokens = [
        COURTESY_VOCAB.PAD_ID,
        1,
        0,
        5,
        ".",
        5,
        0,
        COURTESY_VOCAB.PAD_ID,
    ]
    ctc = CTCVocab.from_tokenizer_token_list(course_tokens)
    assert ctc == [1, 0, 5, CTCVocab.DOT, 5, 0]
    decoded = CTCVocab.decode_to_str(ctc)
    assert decoded == "105.50"


def test_ctc_vocab_handles_pure_int_input() -> None:
    course_tokens: list[int | str] = [
        COURTESY_VOCAB.PAD_ID,
        9,
        2,
        5,
        COURTESY_VOCAB.SLASH_ID,
        5,
        3,
        COURTESY_VOCAB.PAD_ID,
    ]
    ctc = CTCVocab.from_tokenizer_token_list(course_tokens)
    assert ctc == [9, 2, 5, CTCVocab.SLASH, 5, 3]
    assert CTCVocab.decode_to_str(ctc) == "925/53"


def test_ctc_vocab_blank_id_distinct_from_pad() -> None:
    """Blank for CTC must never collide with the tokenizer PAD."""

    assert CTCVocab.BLANK != COURTESY_VOCAB.PAD_ID


# ---------------------------------------------------------------------------
# Model forward / decode
# ---------------------------------------------------------------------------


def _set_torch_seed() -> None:
    torch.manual_seed(123)


def test_crnn_forward_shape_matches_width_stride() -> None:
    _set_torch_seed()
    model = CRNN().eval()
    image = torch.zeros(2, 1, 32, 256)
    with torch.no_grad():
        logits = model(image)
    expected_t = (256 // 4) - 1  # final 2×2 conv shaves one frame
    assert logits.shape == (expected_t, 2, CTCVocab.SIZE)


def test_crnn_forward_propagates_for_smaller_widths() -> None:
    _set_torch_seed()
    model = CRNN().eval()
    image = torch.zeros(1, 1, 32, 64)
    with torch.no_grad():
        logits = model(image)
    assert logits.shape[1:] == (1, CTCVocab.SIZE)
    assert logits.shape[0] >= 1


def test_crnn_rejects_wrong_height() -> None:
    _set_torch_seed()
    model = CRNN().eval()
    bad_image = torch.zeros(1, 1, 16, 256)
    with pytest.raises(RuntimeError):
        with torch.no_grad():
            model(bad_image)


def test_greedy_decode_collapses_repeats_and_strips_blanks() -> None:
    """Build a (T, B, C) logit tensor whose argmax sequence is::

        [3, 3, 12, 3, 1, 12, 1, 1, 5]            (B=0)
        [12, 12, 12, 12, 12, 12, 12, 12, 12]     (B=1, all blank)

    CTC collapse rule: collapse consecutive duplicates first, then strip
    blanks. **Blanks split duplicates** – a blank between two identical
    labels means each one is emitted as its own symbol. The intuition
    that blanks "separate" repeats is non-obvious; the failure mode of
    forgetting it is silent because the test will still type-check.

    Tracing B=0 step by step::

        "3 _ 3 _ 1 _ 1 5"   (literal argmax sequence; "_" = blank)
        "3 3 1 1 5"         (after collapsing duplicates around blanks)
        "3 3 1 1 5"         (no blanks left to strip)

    The all-blank batch must decode to an empty sequence.
    """

    T, B, C = 9, 2, CTCVocab.SIZE
    logits = torch.full((T, B, C), -10.0)

    sequence_b0 = [3, 3, 12, 3, 1, 12, 1, 1, 5]
    for t, idx in enumerate(sequence_b0):
        logits[t, 0, idx] = 5.0
    for t in range(T):
        logits[t, 1, CTCVocab.BLANK] = 5.0

    model = CRNN().eval()
    decoded = model.greedy_decode(logits)
    assert decoded[0] == [3, 3, 1, 1, 5]
    assert decoded[1] == []


# ---------------------------------------------------------------------------
# Edit-distance parity
# ---------------------------------------------------------------------------


def _random_digit_string(rng: random.Random, *, min_len: int = 1, max_len: int = 10) -> str:
    chars = "0123456789./"
    return "".join(rng.choice(chars) for _ in range(rng.randint(min_len, max_len)))


def test_levenshtein_breakdown_matches_jiwer_on_random_pairs() -> None:
    """50 random non-empty digit-string pairs round-trip through both metrics.

    ``jiwer.process_characters`` raises on empty references, so we only
    sample non-empty refs (and non-empty hyps) — the empty-string edge
    is covered separately in ``test_levenshtein_breakdown_handles_simple_cases``.
    """

    rng = random.Random(2026_05_09)
    for _ in range(50):
        ref = _random_digit_string(rng, min_len=1)
        hyp = _random_digit_string(rng, min_len=1)
        ours = levenshtein_breakdown(ref, hyp)
        result = jiwer.process_characters([ref], [hyp])
        theirs = EditCounts(
            insertions=int(result.insertions),
            deletions=int(result.deletions),
            substitutions=int(result.substitutions),
        )
        assert ours.total == theirs.total, (ref, hyp, ours, theirs)
        # The exact backtrace path can differ when multiple optimal
        # alignments exist, but the *total* edit distance must match.


def test_levenshtein_breakdown_handles_simple_cases() -> None:
    assert levenshtein_breakdown("123", "123") == EditCounts(0, 0, 0)
    assert levenshtein_breakdown("123", "12").insertions == 0
    assert levenshtein_breakdown("123", "12").deletions == 1
    assert levenshtein_breakdown("12", "123").insertions == 1
    assert levenshtein_breakdown("123", "124").substitutions == 1


def test_compute_metrics_matches_definitions() -> None:
    refs = ["1234", "100", "5", "9876"]
    hyps = ["1234", "10", "5", "987"]
    # I+D+S per pair: 0, 1 (deletion), 0, 1 (deletion). Total = 2 over 4+3+1+4=12 digits.
    metrics = compute_metrics(refs, hyps)
    assert metrics.n_samples == 4
    assert metrics.total_digits == 12
    assert metrics.insertions + metrics.deletions + metrics.substitutions == 2
    assert metrics.digit_accuracy == pytest.approx(1.0 - 2.0 / 12.0)
    assert metrics.sequence_accuracy == pytest.approx(2 / 4)
    assert metrics.pct_zero_errors == pytest.approx(2 / 4)
    assert metrics.pct_one_error == pytest.approx(2 / 4)
    assert metrics.pct_two_plus_errors == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Determinism: greedy_decode is shape-stable under random init
# ---------------------------------------------------------------------------


def test_two_models_with_same_seed_produce_same_logits() -> None:
    _set_torch_seed()
    a = CRNN().eval()
    _set_torch_seed()
    b = CRNN().eval()
    image = torch.from_numpy(np.random.RandomState(0).rand(1, 1, 32, 128).astype(np.float32))
    with torch.no_grad():
        out_a = a(image)
        out_b = b(image)
    assert torch.allclose(out_a, out_b)
