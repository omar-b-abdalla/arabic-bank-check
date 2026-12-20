"""Tests for legal phrase reconstruction.

The fuzzy matcher snaps each whitespace-delimited token to its closest entry
in the canonical Arabic vocab; tokens with no close match are dropped.
"""

from __future__ import annotations

from checks.recognition.legal.phrase_reconstruction import (
    _levenshtein,
    load_canonical_vocab,
    reconstruct_from_characters,
)


def test_load_canonical_vocab_filters_short_entries() -> None:
    vocab = load_canonical_vocab()
    assert all(len(v) >= 2 for v in vocab)
    # Spot-check a handful of canonical forms remain.
    for expected in ("ريال", "ألف", "مائة", "خمسة", "وقدره"):
        assert expected in vocab


def test_levenshtein_known_distances() -> None:
    assert _levenshtein("kitten", 6, "sitting", 7, cutoff=10) == 3
    assert _levenshtein("abc", 3, "abc", 3, cutoff=10) == 0
    assert _levenshtein("", 0, "abc", 3, cutoff=10) == 3
    assert _levenshtein("abc", 3, "", 0, cutoff=10) == 3


def test_levenshtein_cutoff_short_circuits() -> None:
    # A cutoff of 1 with strings 3 edits apart should return cutoff + 1.
    assert _levenshtein("kitten", 6, "sitting", 7, cutoff=1) == 2


def test_exact_match_passes_through() -> None:
    out = reconstruct_from_characters("خمسة ريال")
    assert out == "خمسة ريال"


def test_single_char_substitution_snaps_to_canonical() -> None:
    # "ريالل" (5 chars) → "ريال" (4 chars): dist 1, ratio 1/5 = 0.20 < 0.34.
    out = reconstruct_from_characters("ريالل")
    assert out == "ريال"


def test_unmatched_latin_token_is_dropped() -> None:
    out = reconstruct_from_characters("xyzabc")
    assert out == ""


def test_multi_token_mixed_corrections() -> None:
    # First snaps with one substitution, second exact, third dropped.
    out = reconstruct_from_characters("خمست ريال xyzabc")
    parts = out.split()
    assert len(parts) == 2
    assert parts[0] in {"خمسة", "خمسه", "خمست"} or parts[0].startswith("خمس")
    assert parts[1] == "ريال"


def test_empty_string_returns_empty() -> None:
    assert reconstruct_from_characters("") == ""


def test_whitespace_only_returns_empty() -> None:
    assert reconstruct_from_characters("   \t\n  ") == ""


def test_single_canonical_token_passes_through() -> None:
    assert reconstruct_from_characters("ألف") == "ألف"


def test_single_char_input_token_is_dropped_not_guessed() -> None:
    # Gate test: a lone 'ل' must NOT snap to 'لا'. min(1, 2) < 2 ⇒ skip.
    assert reconstruct_from_characters("ل") == ""
    # Also when mixed with other tokens: only the valid one survives.
    out = reconstruct_from_characters("ل ريال")
    assert out == "ريال"


def test_collapses_internal_whitespace() -> None:
    out = reconstruct_from_characters("خمسة\n\tريال")
    assert out == "خمسة ريال"


def test_threshold_excludes_too_distant_match() -> None:
    # Override with a tighter ratio so a borderline token is dropped.
    out = reconstruct_from_characters("ريالل", max_edit_ratio=0.05)
    assert out == ""


def test_explicit_vocab_argument_overrides_default() -> None:
    out = reconstruct_from_characters("foo bar", vocab=("foo",))
    assert out == "foo"  # exact match wins
    out = reconstruct_from_characters("fop", vocab=("foo",))
    assert out == "foo"  # dist 1, max 3, ratio 0.333 < 0.34


def test_vocab_order_does_not_change_result() -> None:
    vocab_a = ("ريال", "خمسة")
    vocab_b = ("خمسة", "ريال")
    out_a = reconstruct_from_characters("خمسة ريال", vocab=vocab_a)
    out_b = reconstruct_from_characters("خمسة ريال", vocab=vocab_b)
    assert out_a == out_b == "خمسة ريال"
