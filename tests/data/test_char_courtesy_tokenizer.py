"""Tests for :class:`CharacterCourtesyTokenizer`.

The courtesy character alphabet is closed (digits ``0-9``, ``.``,
``/``), so the default constructor produces a deterministic vocab and
``encode``/``decode`` should round-trip every well-formed amount string
without UNKs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from checks.data.char_tokenizer import CharacterCourtesyTokenizer


def test_default_vocab_has_pad_unk_and_courtesy_chars() -> None:
    tok = CharacterCourtesyTokenizer()
    assert tok.vocab[0] == CharacterCourtesyTokenizer.PAD
    assert tok.vocab[1] == CharacterCourtesyTokenizer.UNK
    # 10 digits + dot + slash = 12, plus 2 specials = 14.
    assert tok.vocab_size == 14
    # Every digit is a separate vocab entry.
    for d in "0123456789":
        assert d in tok.vocab


def test_encode_decode_roundtrip_on_amount_strings() -> None:
    tok = CharacterCourtesyTokenizer()
    for amount in ["1000", "28445", "5573.75", "1/2", "0.50", "100000"]:
        assert tok.decode(tok.encode(amount)) == amount


def test_unknown_character_maps_to_unk() -> None:
    tok = CharacterCourtesyTokenizer()
    ids = tok.encode("12X3")
    assert ids[0] != CharacterCourtesyTokenizer.UNK_ID  # '1'
    assert ids[2] == CharacterCourtesyTokenizer.UNK_ID  # 'X'
    assert ids[3] != CharacterCourtesyTokenizer.UNK_ID  # '3'


def test_decode_strips_pad_and_unk() -> None:
    tok = CharacterCourtesyTokenizer()
    digit_one_id = tok.encode("1")[0]
    digit_zero_id = tok.encode("0")[0]
    ids = [
        CharacterCourtesyTokenizer.PAD_ID,
        digit_one_id,
        CharacterCourtesyTokenizer.UNK_ID,
        digit_zero_id,
        digit_zero_id,
        CharacterCourtesyTokenizer.PAD_ID,
    ]
    assert tok.decode(ids) == "100"


def test_decode_rejects_out_of_range_id() -> None:
    tok = CharacterCourtesyTokenizer()
    with pytest.raises(ValueError):
        tok.decode([99])


def test_init_rejects_vocab_without_specials() -> None:
    with pytest.raises(ValueError):
        CharacterCourtesyTokenizer(["0", "1", "2"])


def test_save_load_round_trip(tmp_path: Path) -> None:
    tok = CharacterCourtesyTokenizer()
    p = tmp_path / "courtesy_char_vocab.json"
    tok.save(p)
    reloaded = CharacterCourtesyTokenizer.load(p)
    assert reloaded.vocab == tok.vocab
    # Same encode behaviour after reload.
    for amount in ["1000", "5573.75", "1/2"]:
        assert reloaded.encode(amount) == tok.encode(amount)


def test_fit_builds_deterministic_vocab() -> None:
    tok = CharacterCourtesyTokenizer.fit(["1000", "5573.75", "1/2"])
    # PAD, UNK, then sorted unique chars across the three input strings.
    assert tok.vocab[:2] == [CharacterCourtesyTokenizer.PAD, CharacterCourtesyTokenizer.UNK]
    assert tok.vocab[2:] == [".", "/", "0", "1", "2", "3", "5", "7"]
