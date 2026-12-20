"""End-to-end tokeniser round-trip tests.

We run two kinds of test:

1. **Strict round-trips** that must always pass and that lock down the
   tokeniser's contract:

   * ``decode(encode(x)) == cleaned(x)`` for every line in
     ``CourtesyAmounts_raw/``.
   * ``decode(encode_subtokens(gold)) == gold`` for every line in
     ``LegalAmounts_tokenized/`` (vocab is built from this same set, so
     this round-trip is exact by construction).

2. **Soft consistency** tests that capture the gap between our rule-based
   sub-tokeniser and the cohort's gold annotations. They print a summary
   when failing thresholds are exceeded so a regression is visible without
   blocking development. The tolerated UNK / mismatch rates are recorded
   in ``docs/DATA_AUDIT.md``.
"""

from __future__ import annotations

import json
import re

import pytest

from checks.data.audit import compare_legal_tokenization, load_all_records, project_paths
from checks.data.tokenizers import (
    BOM,
    CourtesyTokenizer,
    LegalTokenizer,
    canonical_id,
    iter_label_file,
    parse_courtesy_raw_line,
    parse_courtesy_tokenized_line,
    parse_legal_raw_line,
    parse_legal_tokenized_line,
)

PATHS = project_paths()
NLP_AVAILABLE = PATHS["bbox"].is_dir() and PATHS["images"].is_dir()
ALLOWED_COURTESY = re.compile(r"[\d./]")


# ---------------------------------------------------------------------------
# Unit tests (no dataset dependency — always run)
# ---------------------------------------------------------------------------


def test_canonical_id_strips_prefixes_and_pads() -> None:
    assert canonical_id("Cac00000.tif") == "ac00000"
    assert canonical_id("Lac00000.tif") == "ac00000"
    assert canonical_id("ac00111.tif") == "ac00111"
    assert canonical_id("Cac1311.tiff") == "ac01311"
    assert canonical_id(BOM + "Cac01324.tif") == "ac01324"


def test_canonical_id_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        canonical_id("not-a-check.png")


def test_courtesy_round_trip_examples() -> None:
    tok = CourtesyTokenizer()
    for amount in ("48626", "1350", "100000", "6242.60", "0.05", "9/16"):
        assert tok.decode(tok.encode(amount)) == amount


def test_courtesy_pad_tokens_at_boundaries() -> None:
    tok = CourtesyTokenizer()
    ids = tok.encode("123")
    assert ids[0] == CourtesyTokenizer.PAD_ID
    assert ids[-1] == CourtesyTokenizer.PAD_ID
    assert ids[1:-1] == [1, 2, 3]


def test_courtesy_strips_unsupported_chars() -> None:
    tok = CourtesyTokenizer()
    assert tok.decode(tok.encode("1,234.50 SAR")) == "1234.50"


def test_courtesy_from_course_tokens_round_trip() -> None:
    course_form: list[int | str] = [10, 1, 0, 5, ".", 5, 0, 10]
    int_form = CourtesyTokenizer.from_course_tokens(course_form)
    assert int_form == [10, 1, 0, 5, CourtesyTokenizer.DOT_ID, 5, 0, 10]
    assert CourtesyTokenizer().decode(int_form) == "105.50"


def test_legal_subtoken_round_trip_handcrafted() -> None:
    vocab = [LegalTokenizer.PAD, LegalTokenizer.UNK, "أ", "لف", "ر", "يا", "ل"]
    tok = LegalTokenizer(vocab)
    ids = tok.encode_subtokens(["أ", "لف", "ر", "يا", "ل"])
    assert tok.decode(ids) == ["أ", "لف", "ر", "يا", "ل"]


def test_legal_unknown_subtoken_maps_to_unk() -> None:
    vocab = [LegalTokenizer.PAD, LegalTokenizer.UNK, "أ", "لف"]
    tok = LegalTokenizer(vocab)
    ids = tok.encode_subtokens(["أ", "لف", "غير"])
    assert ids[-1] == LegalTokenizer.UNK_ID


# ---------------------------------------------------------------------------
# Dataset-driven tests (skipped when dataset folders are absent — e.g. CI)
# ---------------------------------------------------------------------------


pytestmark = pytest.mark.skipif(
    not NLP_AVAILABLE, reason="dataset folders unavailable in this environment"
)


def _iter_courtesy_raw_pairs() -> list[tuple[str, str, str]]:
    pairs: list[tuple[str, str, str]] = []
    for batch in sorted(PATHS["courtesy_raw"].iterdir()):
        if batch.suffix.lower() != ".txt":
            continue
        for line in iter_label_file(batch):
            try:
                check_id, amount = parse_courtesy_raw_line(line)
            except ValueError:
                continue
            pairs.append((batch.name, check_id, amount))
    return pairs


def _iter_legal_tokenized_lists() -> list[list[str]]:
    out: list[list[str]] = []
    for batch in sorted(PATHS["legal_tok"].iterdir()):
        if batch.suffix.lower() != ".txt":
            continue
        for line in iter_label_file(batch):
            try:
                _, tokens = parse_legal_tokenized_line(line)
            except (ValueError, SyntaxError):
                continue
            out.append(tokens)
    return out


def test_courtesy_raw_round_trip_full_corpus() -> None:
    tok = CourtesyTokenizer()
    failures: list[tuple[str, str, str, str]] = []
    for batch_name, check_id, amount in _iter_courtesy_raw_pairs():
        cleaned = "".join(ALLOWED_COURTESY.findall(amount))
        decoded = tok.decode(tok.encode(amount))
        if decoded != cleaned:
            failures.append((batch_name, check_id, amount, decoded))
    assert not failures, f"first 5 failures: {failures[:5]}"


def test_courtesy_tokenized_matches_raw_threshold() -> None:
    """For every check that has both raw and tokenised courtesy, encoding
    the raw amount must equal the gold tokenised list (after the gold
    list's mixed-type representation is mapped through ``from_course_tokens``).

    A small number of checks (≤10) are known to disagree because the raw
    or the tokenised file was hand-edited inconsistently. The IDs are
    captured in :func:`find_courtesy_inconsistencies` and excluded from
    train / val / smoke. We assert the *agreement rate* stays high so a
    new disagreement (which would indicate a parser regression) is caught.
    """

    records = load_all_records(PATHS)
    tok = CourtesyTokenizer()
    matched = 0
    mismatched = 0
    for rec in records.values():
        if rec.courtesy_raw is None or rec.courtesy_tokens is None:
            continue
        if tok.encode(rec.courtesy_raw) == CourtesyTokenizer.from_course_tokens(
            rec.courtesy_tokens
        ):
            matched += 1
        else:
            mismatched += 1
    total = matched + mismatched
    if total == 0:
        pytest.skip("no overlapping raw / tokenised courtesy pairs")
    rate = matched / total
    assert rate >= 0.99, (
        f"courtesy raw vs tokenised agreement dropped to {rate:.3%} "
        f"(matched={matched}, mismatched={mismatched}); see DATA_AUDIT.md"
    )


def test_legal_subtoken_round_trip_full_corpus() -> None:
    """Round-trip through the persisted vocab. Pre-condition: the vocab
    file produced by ``scripts/build_manifests.py`` exists and was built
    from this same gold set.
    """

    vocab_path = PATHS["manifests"] / "legal_vocab.json"
    if not vocab_path.exists():
        pytest.skip(f"legal vocab not yet built at {vocab_path}")
    tok = LegalTokenizer.load(vocab_path)
    for tokens in _iter_legal_tokenized_lists():
        ids = tok.encode_subtokens(tokens)
        assert tok.decode(ids) == tokens


def test_legal_consistency_threshold() -> None:
    """Soft check: our rule-based sub-tokeniser must agree with the gold
    annotations on at least 90% of legal raws. Any drop below that
    threshold is treated as a regression worth investigating.
    """

    records = load_all_records(PATHS)
    consistency = compare_legal_tokenization(records, max_examples=0)
    total = consistency.matched + consistency.mismatched
    if total == 0:
        pytest.skip("no legal raw / gold pairs available")
    rate = consistency.matched / total
    assert rate >= 0.90, (
        f"legal tokeniser agreement dropped to {rate:.1%} "
        f"(matched={consistency.matched}, mismatched={consistency.mismatched})"
    )


def test_legal_vocab_file_round_trips() -> None:
    vocab_path = PATHS["manifests"] / "legal_vocab.json"
    if not vocab_path.exists():
        pytest.skip(f"legal vocab not yet built at {vocab_path}")
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    assert vocab[:2] == [LegalTokenizer.PAD, LegalTokenizer.UNK]
    tok = LegalTokenizer(vocab)
    assert tok.vocab == vocab


def test_label_parsers_handle_known_format_quirks() -> None:
    bidi_line = "Lac00000.tif\t‫['ثمانيه', 'و', 'اربع']‬\n"
    assert parse_legal_tokenized_line(bidi_line)[1] == ["ثمانيه", "و", "اربع"]

    bom_line = BOM + "Cac01324.tif\t1234\n"
    assert parse_courtesy_raw_line(bom_line) == ("ac01324", "1234")

    space_line = "Cac1311.tiff 10358\n"
    assert parse_courtesy_raw_line(space_line) == ("ac01311", "10358")

    fraction_line = "Cac01010.tif\t[10, 1, 1, '/', 9, 10]\n"
    cid, tokens = parse_courtesy_tokenized_line(fraction_line)
    assert cid == "ac01010"
    assert tokens == [10, 1, 1, "/", 9, 10]

    legal_raw = "Lac00000.tif\tثمانيه و اربعون الف\n"
    assert parse_legal_raw_line(legal_raw) == ("ac00000", "ثمانيه و اربعون الف")
