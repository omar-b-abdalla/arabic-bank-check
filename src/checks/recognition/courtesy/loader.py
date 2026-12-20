"""Unified loader that auto-detects courtesy architecture from a checkpoint.

The Part B courtesy line has two recogniser variants — the legacy CRNN
keyed by :class:`CTCVocab` (13 output classes) and the paper-aligned
CRNN-character keyed by :class:`CharacterCourtesyTokenizer` (15 output
classes, 14 vocab + 1 blank). Pipeline and eval callers want to be
architecture-agnostic; this module reads the ``architecture`` field
from the saved payload, dispatches to the correct loader, and exposes
a small bundle holding the model plus enough metadata to decode CTC
ids back into an amount string.

Backwards compatibility: cloud checkpoints saved before the
``architecture`` key was added default to ``"crnn"``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from checks.data.char_tokenizer import CharacterCourtesyTokenizer
from checks.recognition.courtesy.model import CTCVocab, load_checkpoint
from checks.recognition.courtesy.model_crnn_character import load_courtesy_crnn_character


@dataclass
class LoadedCourtesy:
    """Architecture-agnostic handle on a courtesy recogniser."""

    model: nn.Module
    architecture: str  # "crnn" or "crnn_character"
    decode: Callable[[list[int]], str]
    blank_id: int
    # Preprocessing geometry the model was trained at; pipeline reads these
    # to pick image_height / max_width when no explicit override is given.
    image_height: int
    max_width: int


def _peek_architecture(path: Path | str, map_location: str | torch.device = "cpu") -> str:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    return str(payload.get("architecture") or "crnn")


def load_courtesy_model(
    path: Path | str, *, map_location: str | torch.device = "cpu"
) -> LoadedCourtesy:
    """Auto-detect architecture and return a uniform handle."""

    arch = _peek_architecture(path, map_location=map_location)
    if arch == "crnn":
        model = load_checkpoint(path, map_location=map_location)
        return LoadedCourtesy(
            model=model,
            architecture="crnn",
            decode=CTCVocab.decode_to_str,
            blank_id=CTCVocab.BLANK,
            image_height=32,
            max_width=256,
        )
    if arch == "crnn_character":
        from checks.data.audit import project_paths  # local import to avoid cycle

        paths = project_paths()
        tok = CharacterCourtesyTokenizer.load(paths["manifests"] / "courtesy_char_vocab.json")
        model = load_courtesy_crnn_character(path, map_location=map_location)
        return LoadedCourtesy(
            model=model,
            architecture="crnn_character",
            decode=tok.decode,
            blank_id=model.blank_id,
            image_height=140,
            max_width=768,
        )
    raise ValueError(f"unknown courtesy architecture {arch!r} in checkpoint {path}")


__all__ = ["LoadedCourtesy", "load_courtesy_model"]
