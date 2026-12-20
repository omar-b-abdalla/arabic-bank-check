"""Tokenisers and label-file parsers for the bank-check dataset.

Two public classes:

* :class:`CourtesyTokenizer` – encodes the digit string written on the
  courtesy patch into integer IDs and back. Round-trip is exact.
* :class:`LegalTokenizer` – ports the rule-based Arabic sub-tokeniser from
  ``utilities/legal_amount.py`` into a class with a fixed integer vocab.
  Vocab is built from the union of gold sub-tokens in
  ``NLP-Project/LegalAmounts_tokenized/``.

The module also owns parsers for the four kinds of label files we ship,
because each format has its own quirks (BiDi controls, BOM, mixed
separators, optional prefixes). Keeping the parsers here lets the
tokenisers and the data-set loader share one source of truth.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

# Unicode controls that appear in the gold tokenised files -----------------
BOM = "﻿"
RLE = "‫"  # right-to-left embedding
PDF = "‬"  # pop directional formatting
RLM = "‏"
LRM = "‎"

# 5-digit zero-padded canonical ID. Filenames seen in the wild include
# Cac00000.tif, Lac00000.tif, ac00000.tif, Cac1311.tiff, ﻿Cac01324.tif.
_CHECK_ID_RE = re.compile(r"(?:[CL]?ac)0*(\d+)")


def canonical_id(name: str) -> str:
    """Normalise any filename or stem to ``ac<5-digit>``.

    Strips a possible UTF-8 BOM, tolerates ``Cac`` / ``Lac`` / ``ac``
    prefixes, ``.tif`` and ``.tiff`` extensions, and unpadded numeric ids.
    Raises ``ValueError`` if the name does not contain a check id.
    """

    cleaned = name.strip().lstrip(BOM)
    match = _CHECK_ID_RE.search(cleaned)
    if match is None:
        raise ValueError(f"could not extract check id from {name!r}")
    return f"ac{int(match.group(1)):05d}"


# ---------------------------------------------------------------------------
# Low-level line parsers
# ---------------------------------------------------------------------------


def _split_filename_payload(line: str) -> tuple[str, str]:
    """Split ``<filename><sep><payload>`` where the separator may be tab,
    multiple spaces, or a single space. Strips BOM and a few BiDi controls.
    """

    cleaned = line.lstrip(BOM).strip()
    if not cleaned:
        raise ValueError("blank line")
    # Tab first; fall back to whitespace if no tab is present.
    if "\t" in cleaned:
        head, _, tail = cleaned.partition("\t")
    else:
        head, _, tail = cleaned.partition(" ")
    head = head.strip()
    tail = tail.strip().lstrip(BOM)
    if not head or not tail:
        raise ValueError(f"could not split filename / payload in {line!r}")
    return head, tail


def parse_courtesy_raw_line(line: str) -> tuple[str, str]:
    """``Cac00000.tif\\t48626`` → ``("ac00000", "48626")``.

    The amount is returned verbatim (with any decimal point and stray
    whitespace already trimmed). Currency symbols and commas were not
    observed in the wild, but the tokeniser strips them defensively.
    """

    name, amount = _split_filename_payload(line)
    return canonical_id(name), amount.strip()


def parse_courtesy_tokenized_line(line: str) -> tuple[str, list[int | str]]:
    """``Cac00000.tif\\t[10, 4, 8, 6, 2, 6, 10]`` → ``("ac00000", [...])``.

    The literal Python list is parsed with :func:`ast.literal_eval`, so it
    safely accepts mixed ``int`` and ``str`` elements (the gold data uses
    ``'.'`` for decimal point and, in two checks, ``'/'`` for a fraction).
    """

    name, payload = _split_filename_payload(line)
    tokens = ast.literal_eval(payload)
    if not isinstance(tokens, list):
        raise ValueError(f"expected a list payload, got {type(tokens).__name__}")
    return canonical_id(name), list(tokens)


def parse_legal_raw_line(line: str) -> tuple[str, str]:
    """``Lac00000.tif\\t<arabic>`` → ``("ac00000", "<arabic>")``."""

    name, text = _split_filename_payload(line)
    return canonical_id(name), text.strip()


def _strip_bidi_wrapper(payload: str) -> str:
    payload = payload.strip()
    # 85% of legal-tokenised lines are wrapped in U+202B...U+202C.
    # 15% are unwrapped, and a handful have only one of the two markers.
    payload = payload.lstrip(RLE).rstrip(PDF).strip()
    payload = payload.replace(RLM, "").replace(LRM, "")
    return payload


def parse_legal_tokenized_line(line: str) -> tuple[str, list[str]]:
    """``Lac00000.tif\\t‫['ثمانيه', ...]‬`` → ``("ac00000", [...])``."""

    name, payload = _split_filename_payload(line)
    payload = _strip_bidi_wrapper(payload)
    tokens = ast.literal_eval(payload)
    if not isinstance(tokens, list):
        raise ValueError(f"expected a list payload, got {type(tokens).__name__}")
    return canonical_id(name), [str(t) for t in tokens]


def iter_label_file(path: Path) -> Iterator[str]:
    """Yield non-blank lines from a label batch file."""

    with path.open(encoding="utf-8") as fh:
        for raw_line in fh:
            stripped = raw_line.lstrip(BOM).strip()
            if stripped:
                yield raw_line


# ---------------------------------------------------------------------------
# Courtesy tokeniser
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CourtesyVocab:
    """Static integer vocabulary for digit-level recognition.

    Per the annotation guidelines, ``10`` is the padding token placed at the
    very start and end of every sequence. Digits ``0-9`` keep their face
    value as IDs. ``11`` is reserved for the literal ``.`` (decimal point)
    and ``12`` for the literal ``/`` (fraction marker, observed in two
    checks). Both extras keep round-trip exact even on amounts with
    decimals or fractions.
    """

    PAD_ID: int = 10
    DOT_ID: int = 11
    SLASH_ID: int = 12
    SIZE: int = 13


COURTESY_VOCAB = CourtesyVocab()


class CourtesyTokenizer:
    """Encode a numeric amount string into integer IDs (with PAD at both ends).

    >>> tok = CourtesyTokenizer()
    >>> tok.encode("48626")
    [10, 4, 8, 6, 2, 6, 10]
    >>> tok.decode([10, 1, 0, 5, 11, 5, 0, 10])
    '105.50'
    """

    PAD_ID = COURTESY_VOCAB.PAD_ID
    DOT_ID = COURTESY_VOCAB.DOT_ID
    SLASH_ID = COURTESY_VOCAB.SLASH_ID
    VOCAB_SIZE = COURTESY_VOCAB.SIZE

    _ID_TO_CHAR: ClassVar[dict[int, str]] = {DOT_ID: ".", SLASH_ID: "/"}

    def encode(self, amount: str) -> list[int]:
        """Drop any character that isn't a digit, ``.`` or ``/`` and wrap with PAD."""

        ids: list[int] = [self.PAD_ID]
        for ch in amount.strip():
            if ch.isdigit():
                ids.append(int(ch))
            elif ch == ".":
                ids.append(self.DOT_ID)
            elif ch == "/":
                ids.append(self.SLASH_ID)
            # Any other character (commas, currency symbols, whitespace) is
            # ignored, matching the annotation guideline's cleaning step.
        ids.append(self.PAD_ID)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        """Inverse of :meth:`encode`. PAD tokens are dropped."""

        out: list[str] = []
        for i in ids:
            if i == self.PAD_ID:
                continue
            if 0 <= i <= 9:
                out.append(str(i))
            elif i in self._ID_TO_CHAR:
                out.append(self._ID_TO_CHAR[i])
            else:
                raise ValueError(f"unknown courtesy token id {i}")
        return "".join(out)

    @staticmethod
    def from_course_tokens(tokens: Sequence[int | str]) -> list[int]:
        """Convert the gold mixed-type token list into our int-only vocab.

        The course's tokenised files store ``'.'`` / ``'/'`` as one-char
        strings while we use integer IDs. This helper makes the two
        representations comparable.
        """

        out: list[int] = []
        for tok in tokens:
            if isinstance(tok, int):
                out.append(tok)
            elif tok == ".":
                out.append(COURTESY_VOCAB.DOT_ID)
            elif tok == "/":
                out.append(COURTESY_VOCAB.SLASH_ID)
            else:
                raise ValueError(f"unknown courtesy token {tok!r}")
        return out


# ---------------------------------------------------------------------------
# Legal tokeniser (Arabic subtoken-level)
# ---------------------------------------------------------------------------

# Diacritics, kashida and Arabic-Indic ↔ ASCII digit table — copied verbatim
# from utilities/legal_amount.py so the rule set stays bug-compatible with
# the cohort's gold tokenised files.
_AR_DIACRITICS = re.compile(r"[ًٌٍَُِّْـ]")
_EN_TO_AR_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
_FRACTION_SLASH = "⁄"

_TOKEN_RE = re.compile(r"[ء-يأآإ]+|[٠-٩]+(?:⁄[٠-٩]+)?")
_DIGIT_TOKEN_RE = re.compile(r"[٠-٩]+(?:⁄[٠-٩]+)?")

# ``ألف`` / ``الف`` / ``ريال`` ... map to fixed sub-token sequences.
SPECIAL_UNITS: dict[str, list[str]] = {
    "ريال": ["ر", "يا", "ل"],
    "ريالا": ["ر", "يا", "ل"],
    "ألف": ["أ", "لف"],
    "الف": ["أ", "لف"],
    "الفين": ["أ", "لف", "ي", "ن"],
    "الاف": ["آ", "لا", "ف"],
    "آلاف": ["آ", "لا", "ف"],
}

# Phrases preserved as a single token even when they would otherwise be
# decomposed by the leading-و or suffix rules.
FIXED_PHRASES: frozenset[str] = frozenset({"فقط", "لا", "غير", "وقدره"})

SUFFIX_RULES: dict[str, list[str]] = {
    "ون": ["و", "ن"],
    "ين": ["ي", "ن"],
    "ان": ["ا", "ن"],
    "ة": ["ة"],
}


def _normalise_legal(text: str) -> str:
    text = _AR_DIACRITICS.sub("", text)
    text = text.replace("\\", "/")

    def _repl_fraction(match: re.Match[str]) -> str:
        left = match.group(1).translate(_EN_TO_AR_DIGITS)
        right = match.group(2).translate(_EN_TO_AR_DIGITS)
        return f"{left}{_FRACTION_SLASH}{right}"

    text = re.sub(r"(\d+)\s*/\s*(\d+)", _repl_fraction, text)
    text = text.translate(_EN_TO_AR_DIGITS)
    text = text.replace("إ", "ا").replace("آ", "ا")
    return text.strip()


def legal_subtokenize(text: str) -> list[str]:
    """Return the rule-based sub-token list for an Arabic legal amount.

    Behaviour is intentionally identical to ``utilities/legal_amount.py``
    so that we can later compare our output to the cohort's gold files.
    """

    text = _normalise_legal(text)
    raw_tokens = _TOKEN_RE.findall(text)

    final: list[str] = []
    for tok in raw_tokens:
        if _DIGIT_TOKEN_RE.fullmatch(tok):
            final.append(tok)
            continue

        word = tok
        if word in FIXED_PHRASES:
            final.append(word)
            continue

        if word.startswith("و") and len(word) > 1:
            final.append("و")
            word = word[1:]

        if word in SPECIAL_UNITS:
            final.extend(SPECIAL_UNITS[word])
            continue

        split_done = False
        for suffix in sorted(SUFFIX_RULES.keys(), key=len, reverse=True):
            if word.endswith(suffix) and len(word) > len(suffix):
                stem = word[: -len(suffix)]
                final.append(stem)
                final.extend(SUFFIX_RULES[suffix])
                split_done = True
                break

        if not split_done:
            final.append(word)

    return final


class LegalTokenizer:
    """Sub-token vocabulary + integer encoder/decoder for Arabic legal amounts.

    The vocabulary is built once from the union of sub-tokens observed in
    ``NLP-Project/LegalAmounts_tokenized/`` (see :meth:`fit`) and then
    persisted to disk via :meth:`save` / :meth:`load`. ``<pad>`` is reserved
    at id ``0`` and ``<unk>`` at id ``1``; the remaining ids are assigned in
    sorted order so a fresh fit on the same data yields the same vocab.
    """

    PAD = "<pad>"
    UNK = "<unk>"
    PAD_ID = 0
    UNK_ID = 1

    def __init__(self, vocab: Sequence[str]) -> None:
        if list(vocab[:2]) != [self.PAD, self.UNK]:
            raise ValueError("vocab must start with <pad> and <unk>")
        self._vocab: list[str] = list(vocab)
        self._stoi: dict[str, int] = {tok: i for i, tok in enumerate(self._vocab)}

    # -- vocab management ----------------------------------------------------

    @property
    def vocab(self) -> list[str]:
        return list(self._vocab)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @classmethod
    def fit(cls, subtoken_lists: Iterable[Sequence[str]]) -> LegalTokenizer:
        seen: set[str] = set()
        for subtokens in subtoken_lists:
            seen.update(subtokens)
        # Deterministic ordering: PAD, UNK, then sorted unique sub-tokens.
        ordered = [cls.PAD, cls.UNK, *sorted(seen)]
        return cls(ordered)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self._vocab, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> LegalTokenizer:
        vocab = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(vocab, list):
            raise ValueError(f"vocab file {path} is not a JSON list")
        return cls(vocab)

    # -- subtoken / id conversion --------------------------------------------

    def tokenize(self, text: str) -> list[str]:
        """Sub-tokenise ``text`` (rule-based, no vocab lookup)."""
        return legal_subtokenize(text)

    def encode(self, text: str) -> list[int]:
        """Sub-tokenise ``text`` and map each sub-token to its integer id.

        Out-of-vocab sub-tokens map to ``UNK_ID``.
        """

        return [self._stoi.get(t, self.UNK_ID) for t in legal_subtokenize(text)]

    def decode(self, ids: Sequence[int]) -> list[str]:
        """Inverse of :meth:`encode`. Pad ids are dropped."""

        out: list[str] = []
        for i in ids:
            if i == self.PAD_ID:
                continue
            if i < 0 or i >= len(self._vocab):
                raise ValueError(f"id {i} outside vocab range [0, {len(self._vocab)})")
            out.append(self._vocab[i])
        return out

    def encode_subtokens(self, subtokens: Sequence[str]) -> list[int]:
        """Map an already-tokenised sub-token list to ids (no re-tokenisation)."""
        return [self._stoi.get(t, self.UNK_ID) for t in subtokens]
