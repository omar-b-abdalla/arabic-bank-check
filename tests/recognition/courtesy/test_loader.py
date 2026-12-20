"""Tests for the unified courtesy loader (architecture auto-detection)."""

from __future__ import annotations

from pathlib import Path

import torch

from checks.recognition.courtesy.loader import load_courtesy_model
from checks.recognition.courtesy.model import CRNN, CTCVocab, save_checkpoint
from checks.recognition.courtesy.model_crnn_character import (
    CourtesyCRNNCharacter,
    save_courtesy_crnn_character_checkpoint,
)


def test_loader_dispatches_legacy_crnn(tmp_path: Path) -> None:
    """Default save_checkpoint payload carries architecture='crnn' (now)."""

    model = CRNN()
    ckpt = tmp_path / "crnn.pt"
    save_checkpoint(model, ckpt)
    loaded = load_courtesy_model(ckpt)
    assert loaded.architecture == "crnn"
    assert loaded.blank_id == CTCVocab.BLANK
    assert loaded.image_height == 32
    assert loaded.max_width == 256
    # Forward sanity: (1,1,32,256) → (T=63,1,13).
    x = torch.zeros(1, 1, 32, 256)
    logits = loaded.model(x)
    assert logits.shape == (63, 1, 13)
    # decode round-trips the CTCVocab id list.
    assert loaded.decode([1, 0, 0, 0]) == "1000"


def test_loader_falls_back_when_architecture_key_missing(tmp_path: Path) -> None:
    """Cloud checkpoints predating the architecture key default to crnn."""

    model = CRNN()
    ckpt = tmp_path / "legacy.pt"
    # Hand-rolled save that omits the architecture key.
    torch.save({"state_dict": model.state_dict(), "num_classes": model.num_classes}, ckpt)
    loaded = load_courtesy_model(ckpt)
    assert loaded.architecture == "crnn"


def test_loader_dispatches_crnn_character(tmp_path: Path, monkeypatch) -> None:
    """Character checkpoint loads via the new model + char tokenizer."""

    from checks.data.char_tokenizer import CharacterCourtesyTokenizer

    # The loader looks up the char vocab from project paths; point it at a
    # tmp_path-local copy so the test does not depend on the repo file
    # existing exactly where it lives in production.
    tok = CharacterCourtesyTokenizer()
    vocab_dir = tmp_path / "manifests"
    vocab_dir.mkdir()
    tok.save(vocab_dir / "courtesy_char_vocab.json")
    monkeypatch.setattr(
        "checks.data.audit.project_paths",
        lambda root=None: {"manifests": vocab_dir, "images": tmp_path, "labels": tmp_path},
    )

    model = CourtesyCRNNCharacter(vocab_size=tok.vocab_size)
    ckpt = tmp_path / "crnn_char.pt"
    save_courtesy_crnn_character_checkpoint(model, ckpt)
    loaded = load_courtesy_model(ckpt)
    assert loaded.architecture == "crnn_character"
    # vocab_size + 1 (blank) = 15 output classes for the default vocab.
    assert loaded.blank_id == tok.vocab_size
    # Forward sanity at the architecture's preferred geometry.
    x = torch.zeros(1, 1, 140, 768)
    logits = loaded.model(x)
    assert logits.shape == (191, 1, tok.vocab_size + 1)
    # decode is the char tokenizer's decode.
    digit_one = tok.encode("1")[0]
    digit_zero = tok.encode("0")[0]
    assert loaded.decode([digit_one, digit_zero, digit_zero, digit_zero]) == "1000"
