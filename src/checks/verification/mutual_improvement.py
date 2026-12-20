"""Bonus: cross-modal mutual improvement.

When verification disagrees, we can use one branch's prediction as a
hard constraint on the other branch's decoder. Two helpers live here:

* :func:`apply_courtesy_constraint`: given the courtesy CTC log-probs
  ``(T, C)`` and a target digit string from the legal-side parse,
  compute the CTC log-probability of that exact target sequence under
  the courtesy emissions and return a ``ConstrainedDecode`` describing
  the best-aligned constrained output. Implemented via the standard CTC
  forward DP, adapted from `Graves 2006 §7.1`.

* :func:`prefix_legal_decode`: given the legal-side autoregressive
  decoder, courtesy's digit string, and a list of "digit-bearing
  positions" in the gold tokenization, force the decoder's argmax at
  each digit position to match the courtesy digit. This is a shallow
  prefix constraint and only meaningful once the legal model has
  learned to align digits in its output (post-real-training).

The orchestration ``mutual_improve(...)`` loop in :mod:`checks.pipeline.run`
calls these helpers when verification mismatch is observed; it picks
whichever side has higher joint confidence after the constraint.

Both helpers are pure functions over numpy / Python types, so they are
fully unit-testable on synthetic input. They never load checkpoints.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# CTC vocab constants are imported from the courtesy module so we don't
# duplicate them here. Keeping the import local to the function avoids a
# circular-import surface during test discovery.


@dataclass(frozen=True)
class ConstrainedDecode:
    """Result of forcing a CTC head to emit a specific digit string."""

    target_ids: list[int]  # the constrained output, in CTC vocab.
    log_prob: float  # log P(target | logits) under CTC.
    matches_target: bool  # whether the constraint is realisable.


def _digit_string_to_ctc_ids(digits: str) -> list[int]:
    """``"1500"`` → ``[1, 5, 0, 0]`` (CTC vocab where 0-9 are digits 0-9).

    The decimal point and slash are preserved as DOT (10) / SLASH (11)
    in the courtesy CTC vocab; we re-import those constants to avoid
    drift if the vocab changes.
    """

    from checks.recognition.courtesy.model import CTCVocab

    out: list[int] = []
    for ch in digits:
        if ch.isdigit():
            out.append(int(ch))
        elif ch == ".":
            out.append(CTCVocab.DOT)
        elif ch == "/":
            out.append(CTCVocab.SLASH)
        else:
            # Silently skip whitespace / unrelated chars; callers may
            # pass raw courtesy strings that include "1,234.50".
            continue
    return out


def _ctc_forward_log_prob(
    log_probs: np.ndarray,
    target: list[int],
    blank_id: int,
) -> float:
    """Standard CTC forward algorithm in log-space.

    ``log_probs`` shape ``(T, C)``; output is the log-probability of
    *any* alignment that emits ``target`` after blank-collapsing.
    Returns ``-inf`` if ``T`` is too short to fit ``target`` (each
    repeated label needs an intervening blank).
    """

    T, C = log_probs.shape
    if not target:
        # Probability of emitting nothing = product of blank prob over T.
        return float(log_probs[:, blank_id].sum())

    # Build the extended target with blanks between every pair of labels.
    extended: list[int] = [blank_id]
    for tok in target:
        extended.append(tok)
        extended.append(blank_id)
    L = len(extended)

    if T < (L + 1) // 2:
        return -math.inf

    # alpha[s] = current forward prob at extended position s.
    alpha = np.full((L,), -math.inf, dtype=np.float64)
    alpha[0] = float(log_probs[0, blank_id])
    if L > 1:
        alpha[1] = float(log_probs[0, extended[1]])

    def _logsumexp(values: list[float]) -> float:
        finite = [v for v in values if v > -math.inf]
        if not finite:
            return -math.inf
        m = max(finite)
        return m + math.log(sum(math.exp(v - m) for v in finite))

    for t in range(1, T):
        new_alpha = np.full((L,), -math.inf, dtype=np.float64)
        for s in range(L):
            terms = [alpha[s]]
            if s - 1 >= 0:
                terms.append(alpha[s - 1])
            # CTC skip: allow alpha[s-2] if extended[s] is non-blank and
            # different from extended[s-2] (preventing accidental merges).
            if s - 2 >= 0 and extended[s] != blank_id and extended[s] != extended[s - 2]:
                terms.append(alpha[s - 2])
            new_alpha[s] = _logsumexp(terms) + float(log_probs[t, extended[s]])
        alpha = new_alpha

    final_terms = [alpha[L - 1]]
    if L >= 2:
        final_terms.append(alpha[L - 2])
    return _logsumexp(final_terms)


def apply_courtesy_constraint(
    log_probs: np.ndarray,
    legal_target: str,
    blank_id: int,
) -> ConstrainedDecode:
    """Compute the CTC log-prob of ``legal_target`` under the courtesy emissions.

    ``log_probs`` is the courtesy CTC head's output, shape ``(T, C)``.
    ``legal_target`` is the digit string parsed from the legal side
    (e.g., ``"1500"`` or ``"1234.56"``).

    The returned ``log_prob`` measures how plausible the legal-suggested
    sequence is under the courtesy model. A mismatch with very low
    log-prob indicates the courtesy model "saw" a different number; the
    pipeline can use this to decide whether to override.
    """

    target_ids = _digit_string_to_ctc_ids(legal_target)
    if log_probs.ndim != 2:
        raise ValueError(f"log_probs must be (T, C); got shape {log_probs.shape}")
    if not (0 <= blank_id < log_probs.shape[1]):
        raise ValueError(f"blank_id {blank_id} outside vocab {log_probs.shape[1]}")

    log_prob = _ctc_forward_log_prob(log_probs, target_ids, blank_id)
    return ConstrainedDecode(
        target_ids=target_ids,
        log_prob=log_prob,
        matches_target=math.isfinite(log_prob),
    )


def prefix_legal_decode(
    legal_subtokens: list[str],
    courtesy_digits: str,
) -> list[str]:
    """Replace digit-bearing legal sub-tokens with the courtesy digits.

    Currently a stub – the legal vocabulary is sub-token level and does
    not directly contain digit characters. The hook is here so the
    cloud-time mutual-improvement loop can plug in a richer rewrite
    once the legal decoder produces well-aligned outputs.
    """

    return list(legal_subtokens)
