"""Verifier tests on hand-crafted (courtesy_pred, legal_pred) pairs."""

from __future__ import annotations

import pytest

from checks.verification.verify import verify


def test_verify_perfect_match() -> None:
    result = verify("1500", "ألف و خمسمائة ريال")
    assert result.match is True
    assert result.legal_value == 1500
    assert result.courtesy_value == 1500
    assert result.delta_halalas == 0


def test_verify_simple_mismatch() -> None:
    result = verify("1500", "ألف ريال")
    assert result.match is False
    assert result.legal_value == 1000
    assert result.courtesy_value == 1500
    # legal=100_000 halalas, courtesy=150_000 halalas → delta = -50_000
    assert result.delta_halalas == -50_000


def test_verify_legal_with_fractional_matches_decimal_courtesy() -> None:
    result = verify("1234.56", "ألف و مائتان و اربعة و ثلاثون ريال و 56/100")
    assert result.legal_value == 1234
    assert result.legal_fractional == (56, 100)
    assert result.legal_halalas == 123_456
    assert result.courtesy_halalas == 123_456
    assert result.match is True


def test_verify_one_side_empty_is_undetermined() -> None:
    result = verify("", "ألف ريال")
    assert result.match is False
    assert any("UNDETERMINED" in e for e in result.explanations)


def test_verify_both_empty_is_zero_undetermined() -> None:
    result = verify("", "")
    assert result.match is False
    assert result.legal_halalas == 0
    assert result.courtesy_halalas == 0


def test_verify_handles_courtesy_with_thousands_separator() -> None:
    # Some prediction strings could include commas; the verifier strips
    # them via the courtesy regex (digits + optional decimal). Without
    # comma-stripping, the regex fails → fallback (0, 0).
    result = verify("1,500", "ألف و خمسمائة")
    # The courtesy parser doesn't accept commas in the regex, so the
    # courtesy value comes back as 0 and verification fails. We document
    # that behaviour here so future Comma support can be added safely.
    assert result.courtesy_value == 0
    assert result.match is False


def test_verify_to_dict_is_json_friendly() -> None:
    import json

    result = verify("1500", "ألف و خمسمائة ريال")
    blob = json.dumps(result.to_dict(), ensure_ascii=False)
    parsed = json.loads(blob)
    assert parsed["match"] is True
    assert parsed["legal_value"] == 1500
    assert parsed["courtesy_value"] == 1500


def test_verify_explanations_contain_diagnostics() -> None:
    result = verify("100", "ألف ريال")
    text = " ".join(result.explanations)
    assert "1000" in text
    assert "100" in text
    assert "FAILED" in text


@pytest.mark.parametrize(
    ("courtesy", "legal", "expected_match"),
    [
        ("48626", "ثمانية و اربعون ألف و ستمائة و ستة و عشرون ريال", True),
        ("4500", "اربعة آلاف و خمسمائة ريال", True),
        ("2000", "ألفان ريال", True),
        ("2415", "ألفان و أربعمائة و خمسة عشر ريال", True),
        ("3705", "ثلاثة آلاف و سبعمائه و خمسة", True),
        ("100", "ألف", False),  # 100 ≠ 1000
    ],
)
def test_verify_real_world_pairs(courtesy: str, legal: str, expected_match: bool) -> None:
    result = verify(courtesy, legal)
    assert result.match is expected_match, (courtesy, legal, result)
