"""30 hand-crafted Arabic-string → integer test cases for the parser.

Coverage targets per the Session-5 prompt:

* leading ``و`` (conjunction at sentence start)
* ``FIXED_PHRASES`` interactions (``فقط``, ``وقدره``, ``لا غير``)
* fractions (``X/100`` and Arabic-Indic-digit form ``٦٤⁄١٠٠``)
* missing units (``ألف`` standalone vs ``ثلاثة آلاف``)
* mixed digit / word forms in the same string
* hamza-variant insensitivity (``ألف`` vs ``الف`` vs ``ألفاً``)
"""

from __future__ import annotations

import pytest

from checks.verification.words_to_int import parse_amount

# ---------------------------------------------------------------------------
# 30 (text → expected integer) cases. The (fractional) is None unless
# the test case includes a fraction.
# ---------------------------------------------------------------------------


CASES: list[tuple[str, int, tuple[int, int] | None]] = [
    # 1-5  basic units / tens / hundreds
    ("مائة", 100, None),
    ("خمسمائة", 500, None),
    ("ثمانون", 80, None),
    ("ثلاثة و ثلاثون", 33, None),
    ("ستة و خمسون", 56, None),
    # 6-10  thousands singular / dual / plural
    ("ألف", 1000, None),
    ("ألفين", 2000, None),
    ("ألفان و خمسمائة", 2500, None),
    ("اربعة آلاف و خمسمائة", 4500, None),
    ("ثلاثة آلاف و سبعمائه و خمسة", 3705, None),
    # 11-15  full sentences with the canonical "ريال" suffix
    ("ألف و ثلاثمائة و خمسون ريال", 1350, None),
    (
        "ثمانية و اربعون ألف و ستمائة و ستة و عشرون ريال",
        48626,
        None,
    ),
    ("اربعمائة و خمسة و عشرون ريال", 425, None),
    ("خمس و سبعون ريال", 75, None),
    ("سبعمائة و خمسة و سبعون", 775, None),
    # 16-20  framing words: فقط, لا غير, وقدره
    ("فقط ألف و خمسمائة ريال لا غير", 1500, None),
    ("ألف ريال فقط لا غير", 1000, None),
    (
        "وقدره ثلاثة و ثلاثون ألفا و مائتان و ثمانون ريال",
        33280,
        None,
    ),
    ("فقط خمسمائه ريال لا غير", 500, None),
    ("ألف فقط", 1000, None),
    # 21-23  hamza + heh variants must not break the lookup
    ("الف و ثلاثمائه و خمسون ريال", 1350, None),
    ("ألفاً و خمسمائة", 1500, None),
    ("ثلاثة الاف ريال", 3000, None),
    # 24-25  fractions
    (
        "ألف و تسعمائة و سبعة عشر ريال و أربعة 64/100 لا غير",
        1921,
        (64, 100),
    ),
    # Arabic-Indic digit fraction must be normalised to ASCII first.
    ("خمسة ريال و ٢٥⁄١٠٠", 5, (25, 100)),
    # 26-27  large amounts
    ("خمسون ألف", 50000, None),
    ("مائة ألف", 100000, None),
    # 28  leading "و" in a nominal-only legal amount (no leading
    # framing); the parser must absorb the dangling conjunction.
    ("و خمسمائة و خمسون ريال", 550, None),
    # 29  "X عشر" teen formation
    ("خمسة عشر ألف", 15000, None),
    # 30  trailing "هلله" stays as framing, not a value.
    ("ألف و خمسة هلله", 1005, None),
]


@pytest.mark.parametrize(("text", "expected", "fractional"), CASES, ids=lambda v: str(v)[:30])
def test_parse_amount_value(text: str, expected: int, fractional: tuple[int, int] | None) -> None:
    parsed = parse_amount(text)
    assert parsed.value == expected, (text, parsed.value, expected, parsed)
    assert parsed.fractional == fractional, (text, parsed.fractional, fractional)


def test_parse_amount_emits_warnings_for_unknown_tokens() -> None:
    parsed = parse_amount("ألف غريبة جدا")
    assert parsed.value == 1000
    assert any("unknown token" in w for w in parsed.warnings)
    assert parsed.confidence < 1.0


def test_parse_amount_handles_empty_string() -> None:
    parsed = parse_amount("")
    assert parsed.value == 0
    assert parsed.fractional is None


def test_parse_amount_handles_only_framing_words() -> None:
    parsed = parse_amount("فقط ريال لا غير")
    assert parsed.value == 0
    assert parsed.fractional is None
    assert parsed.warnings == []


def test_parse_amount_strips_bidi_controls() -> None:
    """Reconstructed strings shouldn't carry BiDi controls, but if they
    leak through (e.g., from a third-party source) the parser must still
    recover.
    """

    parsed = parse_amount("‫ألف و خمسمائة‬")
    assert parsed.value == 1500
