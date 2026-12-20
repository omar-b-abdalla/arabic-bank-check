"""Test for the unified legal loader (architecture auto-detection).

Transformer dispatch is not unit-tested here because constructing a
LegalTransformer requires a populated sub-token vocab and the
autoregressive ``generate`` path is exercised by
``tests/recognition/legal/test_legal.py``. The character path is the
new code under test.
"""

from __future__ import annotations

from pathlib import Path

import torch

from checks.data.char_tokenizer import CharacterLegalTokenizer
from checks.recognition.legal.loader import load_legal_model
from checks.recognition.legal.model_crnn_character import (
    LegalCRNNCharacter,
    save_crnn_character_checkpoint,
)


def test_legal_loader_dispatches_crnn_character(tmp_path: Path) -> None:
    """Character checkpoint loads and recognize() returns a string."""

    vocab = [
        CharacterLegalTokenizer.PAD,
        CharacterLegalTokenizer.UNK,
        "ا",
        "ب",
        "ج",
    ]
    tok = CharacterLegalTokenizer(vocab)
    char_vocab_path = tmp_path / "legal_char_vocab.json"
    tok.save(char_vocab_path)

    model = LegalCRNNCharacter(vocab_size=tok.vocab_size)
    ckpt = tmp_path / "crnn_char.pt"
    save_crnn_character_checkpoint(model, ckpt)

    # A throwaway sub-token vocab to satisfy the loader signature; the
    # character path does not actually read it.
    legal_vocab_path = tmp_path / "legal_vocab.json"
    legal_vocab_path.write_text("[]", encoding="utf-8")

    loaded = load_legal_model(
        ckpt, legal_vocab_path=legal_vocab_path, char_vocab_path=char_vocab_path
    )
    assert loaded.architecture == "crnn_character"
    assert loaded.image_height == 140
    assert loaded.max_width == 1340
    assert loaded.flip_horizontal is True

    # Forward + recognize round-trip — output is a string (may be empty
    # with random weights, that's fine for the dispatch test).
    x = torch.zeros(1, 1, 140, 1340)
    text = loaded.recognize(x)
    assert isinstance(text, str)


def test_character_recognize_canonicalizes_garbled_output(monkeypatch, tmp_path: Path) -> None:
    """A garbled CTC decode is snapped to canonical vocab tokens."""

    vocab = [
        CharacterLegalTokenizer.PAD,
        CharacterLegalTokenizer.UNK,
        "ا",
        "ب",
        "ج",
    ]
    tok = CharacterLegalTokenizer(vocab)
    char_vocab_path = tmp_path / "legal_char_vocab.json"
    tok.save(char_vocab_path)

    model = LegalCRNNCharacter(vocab_size=tok.vocab_size)
    ckpt = tmp_path / "crnn_char.pt"
    save_crnn_character_checkpoint(model, ckpt)
    legal_vocab_path = tmp_path / "legal_vocab.json"
    legal_vocab_path.write_text("[]", encoding="utf-8")

    # Pretend the CTC decoder emitted a noisy mix: one off-by-one token,
    # one exact token, one Latin garbage token (drop), one 1-char token (drop).
    monkeypatch.setattr(CharacterLegalTokenizer, "decode", lambda self, ids: "ريالل خمسة xyzabc ل")

    loaded = load_legal_model(
        ckpt, legal_vocab_path=legal_vocab_path, char_vocab_path=char_vocab_path
    )
    text = loaded.recognize(torch.zeros(1, 1, 140, 1340))
    assert text == "ريال خمسة"


def test_canonical_vocab_is_cached_across_recognize_calls() -> None:
    """The YAML is read exactly once per process via lru_cache."""

    from checks.recognition.legal.phrase_reconstruction import (
        load_canonical_vocab,
        reconstruct_from_characters,
    )

    load_canonical_vocab.cache_clear()
    before = load_canonical_vocab.cache_info()
    reconstruct_from_characters("ريال")
    reconstruct_from_characters("خمسة")
    reconstruct_from_characters("ألف")
    after = load_canonical_vocab.cache_info()

    assert after.misses == before.misses + 1, "vocab should be read from disk once"
    assert after.hits == before.hits + 2, "subsequent calls should hit the cache"
