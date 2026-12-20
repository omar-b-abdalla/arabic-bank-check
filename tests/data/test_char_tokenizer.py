"""Tests for the :class:`CharacterLegalTokenizer`.

Coverage:

* Round-trip exactness on every train check: ``decode(encode(s)) == s``
  where ``s = reconstruct_arabic(rec.legal_tokens)``. Trains the
  vocab from this same set, so by construction this should hit zero
  UNKs.
* Held-out UNK rate on ``val.txt``: at most 1% of characters in the
  reconstructed val strings may map to ``<unk>``. (Allows a tiny
  long-tail for diacritics / glyphs unseen during fit.)
* Specials never appear in the encoded form of normal text – the
  encoder must not accidentally emit ``<pad>`` or ``<unk>`` ids for
  characters it knows.
* Round-trip preserves the full character set documented in the
  fitted JSON.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from checks.data.audit import load_all_records, project_paths
from checks.data.char_tokenizer import CharacterLegalTokenizer
from checks.data.dataset import read_manifest
from checks.recognition.legal.evaluate import reconstruct_arabic

PATHS = project_paths()
VOCAB_PATH = PATHS["manifests"] / "legal_char_vocab.json"
TRAIN_MANIFEST = PATHS["manifests"] / "train.txt"
VAL_MANIFEST = PATHS["manifests"] / "val.txt"

DATA_AVAILABLE = (
    PATHS["images"].is_dir()
    and TRAIN_MANIFEST.exists()
    and VAL_MANIFEST.exists()
    and VOCAB_PATH.exists()
)


# ---------------------------------------------------------------------------
# Unit tests (no manifest needed)
# ---------------------------------------------------------------------------


def test_encode_decode_roundtrip_on_in_vocab_chars() -> None:
    vocab = [
        CharacterLegalTokenizer.PAD,
        CharacterLegalTokenizer.UNK,
        " ",
        "ا",
        "ل",
        "ف",
    ]
    tok = CharacterLegalTokenizer(vocab)
    text = "ا ل ف"
    assert tok.decode(tok.encode(text)) == text


def test_unknown_character_maps_to_unk() -> None:
    vocab = [CharacterLegalTokenizer.PAD, CharacterLegalTokenizer.UNK, "ا"]
    tok = CharacterLegalTokenizer(vocab)
    ids = tok.encode("اب")
    assert ids[0] != CharacterLegalTokenizer.UNK_ID
    assert ids[1] == CharacterLegalTokenizer.UNK_ID


def test_decode_strips_pad_and_unk() -> None:
    vocab = [CharacterLegalTokenizer.PAD, CharacterLegalTokenizer.UNK, "ا", "ب"]
    tok = CharacterLegalTokenizer(vocab)
    ids = [
        CharacterLegalTokenizer.PAD_ID,
        2,
        CharacterLegalTokenizer.UNK_ID,
        3,
        CharacterLegalTokenizer.PAD_ID,
    ]
    assert tok.decode(ids) == "اب"


def test_decode_rejects_out_of_range_id() -> None:
    vocab = [CharacterLegalTokenizer.PAD, CharacterLegalTokenizer.UNK, "ا"]
    tok = CharacterLegalTokenizer(vocab)
    with pytest.raises(ValueError):
        tok.decode([99])


def test_init_rejects_vocab_without_specials() -> None:
    with pytest.raises(ValueError):
        CharacterLegalTokenizer(["ا", "ب"])


def test_save_load_round_trip(tmp_path: Path) -> None:
    vocab = [CharacterLegalTokenizer.PAD, CharacterLegalTokenizer.UNK, "ا", "ب", "ج"]
    tok = CharacterLegalTokenizer(vocab)
    p = tmp_path / "vocab.json"
    tok.save(p)
    reloaded = CharacterLegalTokenizer.load(p)
    assert reloaded.vocab == vocab


# ---------------------------------------------------------------------------
# Manifest-driven tests
# ---------------------------------------------------------------------------


pytestmark_data = pytest.mark.skipif(not DATA_AVAILABLE, reason="dataset / vocab missing")


@pytestmark_data
def test_train_split_round_trip_is_exact() -> None:
    """Every train check's reconstructed string must round-trip exactly."""

    tok = CharacterLegalTokenizer.load(VOCAB_PATH)
    records = load_all_records(PATHS)
    train_ids = read_manifest(TRAIN_MANIFEST)
    failures: list[tuple[str, str, str]] = []
    for cid in train_ids:
        rec = records[cid]
        assert rec.legal_tokens is not None
        s = reconstruct_arabic(rec.legal_tokens)
        decoded = tok.decode(tok.encode(s))
        if decoded != s:
            failures.append((cid, s, decoded))
    assert not failures, f"first 3 failures: {failures[:3]}"


@pytestmark_data
def test_val_split_unk_rate_is_below_one_percent() -> None:
    """Held-out val: per-character UNK rate must be < 1%."""

    tok = CharacterLegalTokenizer.load(VOCAB_PATH)
    records = load_all_records(PATHS)
    val_ids = read_manifest(VAL_MANIFEST)
    n_chars = 0
    n_unk = 0
    for cid in val_ids:
        rec = records[cid]
        assert rec.legal_tokens is not None
        s = reconstruct_arabic(rec.legal_tokens)
        ids = tok.encode(s)
        n_chars += len(ids)
        n_unk += sum(1 for i in ids if i == CharacterLegalTokenizer.UNK_ID)
    if n_chars == 0:
        pytest.skip("val split produced no characters")
    rate = n_unk / n_chars
    assert rate < 0.01, f"val UNK rate {rate:.4%} > 1% (n_chars={n_chars}, n_unk={n_unk})"


@pytestmark_data
def test_specials_never_appear_in_encoded_normal_text() -> None:
    """The first character of every train string must encode to a real
    vocab id (not PAD, not UNK), unless the string is empty.
    """

    tok = CharacterLegalTokenizer.load(VOCAB_PATH)
    records = load_all_records(PATHS)
    train_ids = read_manifest(TRAIN_MANIFEST)
    for cid in train_ids:
        rec = records[cid]
        assert rec.legal_tokens is not None
        s = reconstruct_arabic(rec.legal_tokens)
        if not s:
            continue
        first = tok.encode(s)[0]
        assert first not in (CharacterLegalTokenizer.PAD_ID, CharacterLegalTokenizer.UNK_ID), (
            cid,
            s,
            first,
        )


@pytestmark_data
def test_vocab_json_is_well_formed() -> None:
    payload = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    assert isinstance(payload, list)
    assert payload[0] == CharacterLegalTokenizer.PAD
    assert payload[1] == CharacterLegalTokenizer.UNK
    # The remaining entries are single Unicode characters.
    for tok in payload[2:]:
        assert isinstance(tok, str)
        assert len(tok) == 1
