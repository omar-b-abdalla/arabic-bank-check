"""Character-level tokeniser for the paper-aligned legal recogniser.

The reference paper's headline CRNN+CTC model decodes Arabic legal
amounts at the **character level** with a 24-class vocab (23 Arabic
letters + space). At our train-set size of ~1,341 fully-labelled
samples, character-level tokenisation gives much better data
efficiency than the 238-class sub-token vocab we use elsewhere
(≈ 56 examples / class vs ≈ 5.6).

This module builds an equivalent vocab from our gold sub-tokens by
re-joining them with the existing rule-based reconstructor and
collecting the unique character set across the train split.

Vocab structure
---------------

* id 0 → ``<pad>``
* id 1 → ``<unk>``
* id 2..N → unique characters from
  ``reconstruct_arabic(gold_subtokens)`` over every check in
  ``data/manifests/train.txt``, sorted for determinism.

The persisted JSON at ``data/manifests/legal_char_vocab.json`` is the
authoritative copy; training and eval load from there. ``encode`` /
``decode`` are pure character lookups – no rule-based re-tokenisation.

The CTC blank is **not** stored in this vocab; the model adds it as
``vocab_size`` (one extra class on the output head) per the standard
CTC convention used elsewhere in this repo.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import ClassVar

LOGGER = logging.getLogger(__name__)


class CharacterLegalTokenizer:
    """Character-level vocab + encode / decode pair for Arabic legal strings."""

    PAD: ClassVar[str] = "<pad>"
    UNK: ClassVar[str] = "<unk>"
    PAD_ID: ClassVar[int] = 0
    UNK_ID: ClassVar[int] = 1

    def __init__(self, vocab: Sequence[str]) -> None:
        if list(vocab[:2]) != [self.PAD, self.UNK]:
            raise ValueError("vocab must start with <pad> and <unk>")
        self._vocab: list[str] = list(vocab)
        self._stoi: dict[str, int] = {tok: i for i, tok in enumerate(self._vocab)}

    @property
    def vocab(self) -> list[str]:
        return list(self._vocab)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @classmethod
    def fit(cls, strings: Iterable[str]) -> CharacterLegalTokenizer:
        """Build a vocab from the union of characters in ``strings``.

        Each string is consumed character-by-character; whatever
        Unicode codepoints survived the reconstructor are added. The
        order is ``<pad>``, ``<unk>``, then characters sorted by
        codepoint for determinism.
        """

        seen: set[str] = set()
        for s in strings:
            seen.update(s)
        ordered = [cls.PAD, cls.UNK, *sorted(seen)]
        return cls(ordered)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self._vocab, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> CharacterLegalTokenizer:
        vocab = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(vocab, list):
            raise ValueError(f"vocab file {path} is not a JSON list")
        return cls(vocab)

    # ------------------------------------------------------------------
    # Encode / decode
    # ------------------------------------------------------------------

    def encode(self, arabic_string: str) -> list[int]:
        """Per-character lookup. Unknown characters → ``UNK_ID``."""

        ids: list[int] = []
        for ch in arabic_string:
            tid = self._stoi.get(ch)
            if tid is None:
                LOGGER.debug("UNK character %r in encode", ch)
                tid = self.UNK_ID
            ids.append(tid)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        """Per-id lookup. ``PAD`` and ``UNK`` decode to empty string."""

        chars: list[str] = []
        for tid in ids:
            if tid == self.PAD_ID or tid == self.UNK_ID:
                continue
            if tid < 0 or tid >= len(self._vocab):
                raise ValueError(f"id {tid} outside vocab [0, {len(self._vocab)})")
            chars.append(self._vocab[tid])
        return "".join(chars)


class CharacterCourtesyTokenizer:
    """Character-level vocab + encode / decode pair for courtesy amounts.

    The courtesy amount alphabet is closed: digits ``0-9``, decimal
    point and fraction slash. We carry ``<pad>`` and ``<unk>`` for
    parity with :class:`CharacterLegalTokenizer` (so the same training
    loop can drop both during CTC target packing and decode), but in
    practice ``<unk>`` should never fire on any in-distribution input.

    The CTC blank is **not** stored in this vocab; the model adds it
    as ``vocab_size`` (one extra class on the output head).
    """

    PAD: ClassVar[str] = "<pad>"
    UNK: ClassVar[str] = "<unk>"
    PAD_ID: ClassVar[int] = 0
    UNK_ID: ClassVar[int] = 1

    DEFAULT_CHARS: ClassVar[tuple[str, ...]] = (
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
        ".",
        "/",
    )

    def __init__(self, vocab: Sequence[str] | None = None) -> None:
        if vocab is None:
            vocab = [self.PAD, self.UNK, *self.DEFAULT_CHARS]
        if list(vocab[:2]) != [self.PAD, self.UNK]:
            raise ValueError("vocab must start with <pad> and <unk>")
        self._vocab: list[str] = list(vocab)
        self._stoi: dict[str, int] = {tok: i for i, tok in enumerate(self._vocab)}

    @property
    def vocab(self) -> list[str]:
        return list(self._vocab)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @classmethod
    def fit(cls, strings: Iterable[str]) -> CharacterCourtesyTokenizer:
        """Build a vocab from the union of characters in ``strings``."""

        seen: set[str] = set()
        for s in strings:
            seen.update(s)
        ordered = [cls.PAD, cls.UNK, *sorted(seen)]
        return cls(ordered)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self._vocab, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> CharacterCourtesyTokenizer:
        vocab = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(vocab, list):
            raise ValueError(f"vocab file {path} is not a JSON list")
        return cls(vocab)

    def encode(self, amount: str) -> list[int]:
        """Per-character lookup. Unknown characters → ``UNK_ID``."""

        ids: list[int] = []
        for ch in amount:
            tid = self._stoi.get(ch)
            if tid is None:
                LOGGER.debug("UNK character %r in encode", ch)
                tid = self.UNK_ID
            ids.append(tid)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        """Per-id lookup. ``PAD`` and ``UNK`` decode to empty string."""

        chars: list[str] = []
        for tid in ids:
            if tid == self.PAD_ID or tid == self.UNK_ID:
                continue
            if tid < 0 or tid >= len(self._vocab):
                raise ValueError(f"id {tid} outside vocab [0, {len(self._vocab)})")
            chars.append(self._vocab[tid])
        return "".join(chars)


__all__ = ["CharacterCourtesyTokenizer", "CharacterLegalTokenizer"]
