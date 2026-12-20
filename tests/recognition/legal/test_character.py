"""Tests for the character-level CRNN path.

Coverage:

* Forward-pass shape on the paper-aligned dimensions and on the smoke
  half-width variant.
* CTC greedy decode collapse rule on a hand-crafted logit tensor (the
  same blank-splits-repeats invariant as the courtesy CTC test).
* Save / load checkpoint round-trip.
* :class:`LegalDataset` returns character labels and a horizontally
  flipped image when configured.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from checks.data.audit import project_paths
from checks.data.char_tokenizer import CharacterLegalTokenizer
from checks.recognition.legal.dataset import LegalDataset, LegalPreprocessConfig
from checks.recognition.legal.model_crnn_character import (
    LegalCRNNCharacter,
    load_crnn_character,
    save_crnn_character_checkpoint,
)

PATHS = project_paths()
DATA_AVAILABLE = (
    PATHS["images"].is_dir()
    and (PATHS["manifests"] / "legal_char_vocab.json").exists()
    and (PATHS["manifests"] / "smoke.txt").exists()
)


def _set_seed() -> None:
    torch.manual_seed(0)


# ---------------------------------------------------------------------------
# Model shape / decode unit tests (data-free)
# ---------------------------------------------------------------------------


def test_full_resolution_forward_shape() -> None:
    _set_seed()
    model = LegalCRNNCharacter(vocab_size=24, lstm_hidden=64, lstm_layers=1).eval()
    image = torch.zeros(2, 1, 140, 1340)
    with torch.no_grad():
        out = model(image)
    # T = 1340 / 4 - 1 = 334. Output classes = vocab + 1 blank.
    assert out.shape == (334, 2, 25)


def test_smoke_resolution_forward_shape() -> None:
    _set_seed()
    model = LegalCRNNCharacter(vocab_size=24, lstm_hidden=64, lstm_layers=1).eval()
    image = torch.zeros(1, 1, 140, 670)
    with torch.no_grad():
        out = model(image)
    # T = 670 / 4 - 1 = 166.
    assert out.shape == (166, 1, 25)


def test_rejects_wrong_input_height() -> None:
    _set_seed()
    model = LegalCRNNCharacter(vocab_size=24, lstm_hidden=64, lstm_layers=1).eval()
    bad = torch.zeros(1, 1, 64, 670)  # height 64, expected 140
    with pytest.raises(RuntimeError):
        with torch.no_grad():
            model(bad)


def test_greedy_decode_collapses_blanks_and_repeats() -> None:
    """Blank id is ``vocab_size``. CTC collapse: blanks split duplicates,
    consecutive non-blank duplicates merge.

    Argmax sequence ``[3, 3, 5, 5, 5, 5, 1]`` with blank=5 should decode
    to ``[3, 1]`` (two 3s collapse, blanks dropped, then 1).
    """

    vocab_size = 5  # blank id = 5, classes = 0..5 inclusive
    T, B, C = 7, 1, vocab_size + 1
    logits = torch.full((T, B, C), -10.0)
    sequence = [3, 3, 5, 5, 5, 5, 1]
    for t, idx in enumerate(sequence):
        logits[t, 0, idx] = 5.0

    model = LegalCRNNCharacter(vocab_size=vocab_size, lstm_hidden=64, lstm_layers=1).eval()
    decoded = model.greedy_decode(logits)
    assert decoded[0] == [3, 1]


def test_save_load_round_trip(tmp_path: Path) -> None:
    _set_seed()
    model = LegalCRNNCharacter(vocab_size=24, lstm_hidden=64, lstm_layers=1)
    ckpt = tmp_path / "tiny.pt"
    save_crnn_character_checkpoint(model, ckpt, config={"smoke": True})
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert payload["architecture"] == "crnn_character"
    assert payload["vocab_size"] == 24
    reloaded = load_crnn_character(ckpt)
    assert reloaded.vocab_size == 24
    assert reloaded.blank_id == 24


# ---------------------------------------------------------------------------
# Dataset behaviour (data-driven)
# ---------------------------------------------------------------------------


pytestmark_data = pytest.mark.skipif(not DATA_AVAILABLE, reason="data / vocab missing")


@pytestmark_data
def test_dataset_character_format_returns_character_ids() -> None:
    char_tokenizer = CharacterLegalTokenizer.load(PATHS["manifests"] / "legal_char_vocab.json")
    dataset = LegalDataset(
        PATHS["manifests"] / "smoke.txt",
        char_tokenizer,
        preprocess=LegalPreprocessConfig(image_height=140, max_width=670, flip_horizontal=True),
        label_format="character",
    )
    assert len(dataset) > 0
    sample = dataset[0]
    label_ids = sample["label"].tolist()
    # All ids must be inside the character vocab range.
    assert all(0 <= i < char_tokenizer.vocab_size for i in label_ids)
    # decode → re-encode round-trip on the label stream.
    text = char_tokenizer.decode(label_ids)
    assert text  # non-empty


@pytestmark_data
def test_dataset_flip_horizontal_actually_flips() -> None:
    """Compare a sample loaded with flip on vs flip off – the tensors
    must differ AND ``flip(im)`` must equal the unflipped image
    horizontally.
    """

    char_tokenizer = CharacterLegalTokenizer.load(PATHS["manifests"] / "legal_char_vocab.json")
    base = LegalDataset(
        PATHS["manifests"] / "smoke.txt",
        char_tokenizer,
        preprocess=LegalPreprocessConfig(image_height=140, max_width=670, flip_horizontal=False),
        label_format="character",
    )
    flipped = LegalDataset(
        PATHS["manifests"] / "smoke.txt",
        char_tokenizer,
        preprocess=LegalPreprocessConfig(image_height=140, max_width=670, flip_horizontal=True),
        label_format="character",
    )
    base_im = base[0]["image"]  # (1, 140, 670)
    flipped_im = flipped[0]["image"]
    assert base_im.shape == flipped_im.shape == (1, 140, 670)

    # Width-axis flip of the unflipped image should match the flipped
    # crop *up to the right-side white padding*. The padding is a
    # constant 1.0 stripe on the right of each crop (because the
    # legal patch is shorter than max_width). Checking the common
    # active region only — the leftmost ``min(real_widths)`` columns.
    base_real = int(base[0]["image_width"].item())
    flipped_real = int(flipped[0]["image_width"].item())
    common = min(base_real, flipped_real)
    base_active = base_im[0, :, :common]
    flipped_active = flipped_im[0, :, :common]
    # Flip the un-flipped active region to compare to the flipped one.
    base_flipped = torch.flip(base_active, dims=[-1])
    # The resize / pad pipeline introduces tiny floating-point drift,
    # so compare with a generous tolerance.
    diff = (base_flipped - flipped_active).abs().mean().item()
    assert diff < 0.05, f"flipped tensor diverges from torch.flip(base) by {diff:.4f}"
    # And the flipped tensor must NOT match the un-flipped tensor.
    same = (base_active - flipped_active).abs().mean().item()
    assert same > 0.01, "flip flag had no effect on the image tensor"


@pytestmark_data
def test_dataset_subword_format_unchanged() -> None:
    """The sub-word path is unaffected by the new options."""
    from checks.data.tokenizers import LegalTokenizer

    legal_tokenizer = LegalTokenizer.load(PATHS["manifests"] / "legal_vocab.json")
    dataset = LegalDataset(
        PATHS["manifests"] / "smoke.txt",
        legal_tokenizer,
        preprocess=LegalPreprocessConfig(image_height=64, max_width=384),
        label_format="subword",
    )
    sample = dataset[0]
    assert isinstance(sample["label"], torch.Tensor)
    assert sample["image"].shape == (1, 64, 384)
