"""Pure-Python rule-based parser for Arabic-word amounts.

Converts the reconstructed Arabic legal string (output of
:func:`checks.recognition.legal.evaluate.reconstruct_arabic`) into an
integer riyal amount plus an optional fractional part.

Algorithm
---------
1. Normalise hamza variants (``أ/إ/آ`` → ``ا``) so morphological variants
   collide in the lookup table.
2. Strip BiDi controls and split on whitespace.
3. Sweep through tokens, accumulating a running ``segment`` with units /
   tens / hundreds. When a thousands or millions multiplier is hit, the
   current segment is multiplied and added to the total.
4. Framing words (``ريال``, ``فقط``, ``لا``, ``غير``, ``وقدره``,
   ``هلله``…) and sub-token leftovers are silently skipped – this lets a
   partially-reconstructed decode still parse without surprising failures.
5. A bare ``X/Y`` fraction is detected and returned as
   :attr:`ParsedAmount.fractional`. Arabic-Indic digits are translated
   to ASCII first.

Determinism
-----------
The parser depends on the YAML lookup tables in
``configs/verification/arabic_numerals.yaml`` and the (frozen)
normalisation pipeline. There is no model inference, no randomness, and
no I/O after the YAML is loaded.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LOGGER = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[3]
DEFAULT_LOOKUP_PATH = REPO / "configs" / "verification" / "arabic_numerals.yaml"

# Unicode bits we strip / fold before lookup.
_BIDI_CONTROLS = "‫‬‪‭‮‎‏﻿"
_AR_TO_EN_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_HAMZA_NORMALISE = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا"})

_FRACTION_RE = re.compile(r"(\d+)\s*[/⁄]\s*(\d+)")


# ---------------------------------------------------------------------------
# Output type
# ---------------------------------------------------------------------------


@dataclass
class ParsedAmount:
    """Result of parsing a reconstructed Arabic legal string.

    ``value`` is the integer riyal amount (e.g. ``1500`` for "ألف و
    خمسمائة"). ``fractional`` is either ``None`` (no fraction in the
    text) or a ``(numerator, denominator)`` tuple in halalas-equivalent
    form (e.g. ``(64, 100)`` for "أربعة 64/100").
    """

    value: int
    fractional: tuple[int, int] | None = None
    confidence: float = 1.0
    warnings: list[str] = field(default_factory=list)
    consumed_tokens: list[str] = field(default_factory=list)
    skipped_tokens: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "fractional": list(self.fractional) if self.fractional else None,
            "confidence": self.confidence,
            "warnings": list(self.warnings),
            "consumed_tokens": list(self.consumed_tokens),
            "skipped_tokens": list(self.skipped_tokens),
        }


# ---------------------------------------------------------------------------
# Lookup tables
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _NumeralTables:
    units: Mapping[str, int]
    tens: Mapping[str, int]
    hundreds: Mapping[str, int]
    thousands_singular: Mapping[str, int]
    thousands_dual: Mapping[str, int]
    thousands_plural: Mapping[str, int]
    millions_singular: Mapping[str, int]
    millions_dual: Mapping[str, int]
    millions_plural: Mapping[str, int]
    framing: frozenset[str]
    conjunctions: frozenset[str]


def _normalise_key(s: str) -> str:
    return s.translate(_HAMZA_NORMALISE)


def _normalise_map(m: dict[str, int]) -> dict[str, int]:
    return {_normalise_key(k): v for k, v in m.items()}


def load_tables(path: Path | None = None) -> _NumeralTables:
    yaml_path = path or DEFAULT_LOOKUP_PATH
    payload = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{yaml_path} did not parse to a dict")

    framing = frozenset(_normalise_key(w) for w in payload.get("framing_words", []))
    conjunctions = frozenset(_normalise_key(w) for w in payload.get("conjunctions", []))
    return _NumeralTables(
        units=_normalise_map(payload.get("units", {})),
        tens=_normalise_map(payload.get("tens", {})),
        hundreds=_normalise_map(payload.get("hundreds", {})),
        thousands_singular=_normalise_map(payload.get("thousands_singular", {})),
        thousands_dual=_normalise_map(payload.get("thousands_dual", {})),
        thousands_plural=_normalise_map(payload.get("thousands_plural", {})),
        millions_singular=_normalise_map(payload.get("millions_singular", {})),
        millions_dual=_normalise_map(payload.get("millions_dual", {})),
        millions_plural=_normalise_map(payload.get("millions_plural", {})),
        framing=framing,
        conjunctions=conjunctions,
    )


_TABLES_CACHE: _NumeralTables | None = None


def _tables() -> _NumeralTables:
    global _TABLES_CACHE
    if _TABLES_CACHE is None:
        _TABLES_CACHE = load_tables()
    return _TABLES_CACHE


# ---------------------------------------------------------------------------
# Tokenisation + normalisation
# ---------------------------------------------------------------------------


def _strip_controls(text: str) -> str:
    for ch in _BIDI_CONTROLS:
        text = text.replace(ch, "")
    return text


def _tokenise(text: str) -> list[str]:
    text = _strip_controls(text).strip()
    text = text.translate(_AR_TO_EN_DIGITS)
    text = text.replace("⁄", "/")
    text = re.sub(r"\s+", " ", text)
    return [tok for tok in text.split(" ") if tok]


def _split_fraction(tokens: list[str]) -> tuple[list[str], tuple[int, int] | None]:
    """Pull the first ``X/Y`` token out of the stream, if any."""

    for idx, tok in enumerate(tokens):
        match = _FRACTION_RE.fullmatch(tok)
        if match:
            num = int(match.group(1))
            denom = int(match.group(2))
            return tokens[:idx] + tokens[idx + 1 :], (num, denom)
    return tokens, None


# ---------------------------------------------------------------------------
# Core parsing
# ---------------------------------------------------------------------------


def parse_amount(text: str, *, tables: _NumeralTables | None = None) -> ParsedAmount:
    """Parse a reconstructed Arabic legal string into a :class:`ParsedAmount`."""

    if tables is None:
        tables = _tables()

    raw_tokens = _tokenise(text)
    tokens, fractional = _split_fraction(raw_tokens)
    tokens = [_normalise_key(tok) for tok in tokens]

    consumed: list[str] = []
    skipped: list[str] = []
    warnings: list[str] = []

    total = 0
    segment = 0
    confidence = 1.0

    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]

        # Skip framing and conjunctions silently. Conjunctions also reset
        # the "last was unit" flag because "ألف و واحد" should not pick
        # up the trailing "واحد" as a multiplier of the previous segment.
        if tok in tables.framing:
            skipped.append(tok)
            i += 1
            continue
        if tok in tables.conjunctions:
            skipped.append(tok)
            i += 1
            continue

        # Bare integer (rare; some checks have digit fragments inline).
        if tok.isdigit():
            segment += int(tok)
            consumed.append(tok)
            i += 1
            continue

        # Hundreds, then tens, then units — order matters because some
        # tokens are valid in multiple tables (none currently, but the
        # ordering is defensive).
        if tok in tables.hundreds:
            segment += tables.hundreds[tok]
            consumed.append(tok)
            i += 1
            continue
        if tok in tables.tens:
            segment += tables.tens[tok]
            consumed.append(tok)
            i += 1
            continue
        if tok in tables.units:
            segment += tables.units[tok]
            consumed.append(tok)
            i += 1
            continue

        # Multipliers. ``ألف`` (singular) and ``ألفين`` (dual) carry their
        # own value (1000 / 2000) and don't multiply the running segment.
        # ``آلاف`` is a multiplier word and consumes the running segment
        # if there is one (``X آلاف`` for X ∈ 3..9), defaulting to 1.
        if tok in tables.thousands_dual:
            total += segment
            segment = 0
            total += tables.thousands_dual[tok]
            consumed.append(tok)
            i += 1
            continue
        if tok in tables.thousands_singular:
            # ``ألف`` multiplies any non-zero accumulated segment –
            # Arabic forms like "خمسون ألف" (50_000), "مائة ألف"
            # (100_000), "ثمانية و اربعون ألف" (48_000) all rely on
            # this. With no segment, ``ألف`` adds 1000 standalone.
            mult = tables.thousands_singular[tok]
            total += (segment * mult) if segment > 0 else mult
            segment = 0
            consumed.append(tok)
            i += 1
            continue
        if tok in tables.thousands_plural:
            mult = tables.thousands_plural[tok]
            multiplier = segment if segment > 0 else 1
            total += multiplier * mult
            segment = 0
            consumed.append(tok)
            i += 1
            continue

        if tok in tables.millions_dual:
            total += segment
            segment = 0
            total += tables.millions_dual[tok]
            consumed.append(tok)
            i += 1
            continue
        if tok in tables.millions_singular:
            mult = tables.millions_singular[tok]
            total += (segment * mult) if segment > 0 else mult
            segment = 0
            consumed.append(tok)
            i += 1
            continue
        if tok in tables.millions_plural:
            mult = tables.millions_plural[tok]
            multiplier = segment if segment > 0 else 1
            total += multiplier * mult
            segment = 0
            consumed.append(tok)
            i += 1
            continue

        # Unknown token — record as a warning and skip. Confidence drops
        # by a small amount per unknown token so callers can see how
        # noisy the input was.
        warnings.append(f"unknown token: {tok!r}")
        skipped.append(tok)
        confidence = max(0.0, confidence - 0.05)
        i += 1

    total += segment

    return ParsedAmount(
        value=total,
        fractional=fractional,
        confidence=confidence,
        warnings=warnings,
        consumed_tokens=consumed,
        skipped_tokens=skipped,
    )
