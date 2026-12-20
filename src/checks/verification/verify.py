"""Cross-check the courtesy and legal predictions for Part D.

The verifier compares the integer riyal amount parsed from the legal
string against the digit string emitted by the courtesy recogniser. Both
are converted to **halalas** (1/100 of a riyal) so a fractional legal
amount and a decimal courtesy amount can be compared by a single integer
equality.

Examples:

* legal "ألف و خمسمائة" → 1500 riyals; courtesy "1500" → 1500 → both
  150_000 halalas → match.
* legal "ألف و خمسمائة" + "50/100" → 1500.50; courtesy "1500.50" →
  150_050 halalas → match.
* legal "ألف" (1000); courtesy "1500" → mismatch with delta = -50_000.

The verifier surfaces the underlying values, the integer delta in
halalas, and a list of explanatory strings the report (and the
mutual-improvement loop) can use to decide what to do next.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from checks.verification.words_to_int import ParsedAmount, parse_amount

_DECIMAL_RE = re.compile(r"^\s*(\d+)(?:\.(\d+))?\s*$")


@dataclass
class VerificationResult:
    match: bool
    delta_halalas: int | None
    legal_value: int
    legal_fractional: tuple[int, int] | None
    courtesy_value: int
    courtesy_halalas: int
    legal_halalas: int
    legal_warnings: list[str]
    explanations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["legal_fractional"] = list(self.legal_fractional) if self.legal_fractional else None
        return d


def _courtesy_to_halalas(courtesy_pred: str) -> tuple[int, int]:
    """Return ``(integer_riyal, total_halalas)`` for a digit-string prediction.

    ``"1500"``    →  ``(1500, 150_000)``.
    ``"1500.50"`` →  ``(1500, 150_050)``.
    Empty / unparseable strings → ``(0, 0)``.
    """

    if not courtesy_pred:
        return 0, 0
    match = _DECIMAL_RE.match(courtesy_pred)
    if not match:
        return 0, 0
    int_part = int(match.group(1))
    frac_str = match.group(2) or ""
    # Pad / truncate to two halala digits.
    if len(frac_str) > 2:
        frac_str = frac_str[:2]
    elif len(frac_str) == 1:
        frac_str = frac_str + "0"
    halalas = int(frac_str) if frac_str else 0
    total = int_part * 100 + halalas
    return int_part, total


def _legal_to_halalas(parsed: ParsedAmount) -> int:
    riyals = parsed.value
    if parsed.fractional is None:
        return riyals * 100
    num, denom = parsed.fractional
    if denom <= 0:
        return riyals * 100
    # Common case is ``X / 100``; round to the nearest halalla otherwise.
    halalas = int(round(num * 100 / denom))
    return riyals * 100 + halalas


def verify(courtesy_pred: str, legal_pred: str) -> VerificationResult:
    """Return a :class:`VerificationResult` for one cheque's predictions."""

    parsed = parse_amount(legal_pred)
    courtesy_int, courtesy_halalas = _courtesy_to_halalas(courtesy_pred)
    legal_halalas = _legal_to_halalas(parsed)

    explanations: list[str] = []
    explanations.append(f"legal parsed value: {parsed.value} riyals")
    if parsed.fractional is not None:
        explanations.append(f"legal fractional: {parsed.fractional[0]}/{parsed.fractional[1]}")
    explanations.append(f"courtesy parsed value: {courtesy_int} (raw={courtesy_pred!r})")
    explanations.append(f"halalas: legal={legal_halalas} vs courtesy={courtesy_halalas}")
    if parsed.warnings:
        explanations.extend(f"parser warning: {w}" for w in parsed.warnings)

    match = legal_halalas == courtesy_halalas and legal_halalas > 0
    delta = (legal_halalas - courtesy_halalas) if not match else 0
    if not match:
        explanations.append(
            "verification FAILED: legal and courtesy disagree"
            if legal_halalas > 0 and courtesy_halalas > 0
            else "verification UNDETERMINED: empty side"
        )
    else:
        explanations.append("verification OK")

    return VerificationResult(
        match=match,
        delta_halalas=delta if not match else 0,
        legal_value=parsed.value,
        legal_fractional=parsed.fractional,
        courtesy_value=courtesy_int,
        courtesy_halalas=courtesy_halalas,
        legal_halalas=legal_halalas,
        legal_warnings=list(parsed.warnings),
        explanations=explanations,
    )
