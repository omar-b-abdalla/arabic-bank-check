"""Token-level fuzzy phrase reconstruction for the character-level legal CRNN.

The CRNN-character legal recogniser emits a free-form character stream which
``words_to_int`` cannot parse directly: it expects whitespace-separated tokens
drawn from the canonical Arabic numeral vocabulary. ``reconstruct_from_characters``
snaps each whitespace-delimited token in the recogniser output to its closest
canonical-vocab entry under a Levenshtein-ratio threshold, dropping tokens with
no close match. The result is a sanitised string suitable for the verifier.

The vocabulary is sourced from ``configs/verification/arabic_numerals.yaml`` so
this stays the single source of truth shared with ``words_to_int``.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import yaml

from checks.data.tokenizers import FIXED_PHRASES

LOGGER = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[4]
DEFAULT_VOCAB_PATH = REPO / "configs" / "verification" / "arabic_numerals.yaml"

_MIN_TOKEN_LEN = 2
_VOCAB_VALUE_KEYS = (
    "units",
    "tens",
    "hundreds",
    "thousands_singular",
    "thousands_dual",
    "thousands_plural",
    "millions_singular",
    "millions_dual",
    "millions_plural",
)


@lru_cache(maxsize=4)
def load_canonical_vocab(yaml_path: Path | None = None) -> tuple[str, ...]:
    path = yaml_path or DEFAULT_VOCAB_PATH
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} did not parse to a dict")

    vocab: set[str] = set()
    for key in _VOCAB_VALUE_KEYS:
        vocab.update(payload.get(key, {}).keys())
    vocab.update(payload.get("framing_words", []))
    vocab.update(payload.get("conjunctions", []))
    vocab.update(FIXED_PHRASES)

    return tuple(sorted(v for v in vocab if len(v) >= _MIN_TOKEN_LEN))


def _levenshtein(a: str, a_len: int, b: str, b_len: int, cutoff: int) -> int:
    """Levenshtein distance with an early-exit cutoff.

    Returns ``cutoff + 1`` as soon as every cell in the current row exceeds
    ``cutoff`` — the caller treats this as "no acceptable match".
    """

    if a_len == 0:
        return b_len
    if b_len == 0:
        return a_len

    prev = list(range(b_len + 1))
    curr = [0] * (b_len + 1)
    for i in range(1, a_len + 1):
        curr[0] = i
        row_min = curr[0]
        ca = a[i - 1]
        for j in range(1, b_len + 1):
            cost = 0 if ca == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            if curr[j] < row_min:
                row_min = curr[j]
        if row_min > cutoff:
            return cutoff + 1
        prev, curr = curr, prev
    return prev[b_len]


def reconstruct_from_characters(
    raw: str,
    vocab: tuple[str, ...] | list[str] | None = None,
    max_edit_ratio: float = 0.34,
) -> str:
    """Snap whitespace-delimited tokens in ``raw`` to canonical vocab entries.

    Tokens whose best match exceeds ``max_edit_ratio`` are dropped. Tokens
    shorter than ``_MIN_TOKEN_LEN`` (2) are dropped without attempting a
    match — a 1-char input is too noisy to safely guess from.
    """

    if vocab is None:
        vocab = load_canonical_vocab()

    survivors: list[str] = []
    for token in raw.split():
        if not token:
            continue
        if len(token) < _MIN_TOKEN_LEN:
            LOGGER.debug("dropping short token: %r", token)
            continue

        t_len = len(token)
        best: str | None = None
        best_score = max_edit_ratio + 1.0

        for entry in vocab:
            e_len = len(entry)
            if min(t_len, e_len) < _MIN_TOKEN_LEN:
                continue
            max_len = e_len if e_len > t_len else t_len
            cutoff = int(max_edit_ratio * max_len)
            if abs(t_len - e_len) > cutoff:
                continue
            dist = _levenshtein(token, t_len, entry, e_len, cutoff)
            if dist > cutoff:
                continue
            score = dist / max_len
            if score < best_score:
                best_score = score
                best = entry
                if dist == 0:
                    break

        if best is None:
            LOGGER.debug("dropping unmatched token: %r", token)
            continue
        survivors.append(best)

    return " ".join(survivors)
