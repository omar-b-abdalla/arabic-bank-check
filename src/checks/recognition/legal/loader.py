"""Unified loader that auto-detects legal architecture from a checkpoint.

The Part C legal line has three trained variants: transformer, CRNN
(sub-token CTC, ablation only), and CRNN-character (paper-aligned).
Pipeline callers want to be architecture-agnostic; this module reads
the ``architecture`` field from the saved payload, dispatches to the
correct loader, and exposes a single ``recognize(batch)`` callable
that returns the reconstructed Arabic string.

Transformer path: autoregressive ``generate`` over sub-token vocab,
then :func:`reconstruct_arabic`. CRNN-character path: CTC greedy
decode against the character tokenizer, then
:func:`reconstruct_from_characters` to snap whitespace-delimited
tokens back to canonical-vocab entries before the verifier sees them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from checks.data.char_tokenizer import CharacterLegalTokenizer
from checks.data.tokenizers import LegalTokenizer
from checks.recognition.legal.model import load_transformer
from checks.recognition.legal.model_crnn_character import load_crnn_character


@dataclass
class LoadedLegal:
    """Architecture-agnostic handle on a legal recogniser."""

    model: nn.Module
    architecture: str  # "transformer" or "crnn_character"
    # recognize takes a single-image batch (1, 1, H, W) → reconstructed Arabic string.
    recognize: Callable[[torch.Tensor], str]
    # Preprocessing geometry. Pipeline reads these to choose resize / pad params.
    image_height: int
    max_width: int
    flip_horizontal: bool


def _peek_architecture(path: Path | str, map_location: str | torch.device = "cpu") -> str:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    arch = payload.get("architecture")
    if not arch:
        raise ValueError(
            f"legal checkpoint {path} lacks 'architecture' key — pre-dispatch artefact?"
        )
    return str(arch)


def _make_transformer_recognize(
    model: nn.Module, tokenizer: LegalTokenizer
) -> Callable[[torch.Tensor], str]:
    from checks.recognition.legal.evaluate import reconstruct_arabic

    def recognize(batch: torch.Tensor) -> str:
        with torch.no_grad():
            decoded_ids = model.generate(batch)[0]
        subtokens: list[str] = []
        for tok in decoded_ids:
            if 0 <= tok < len(tokenizer.vocab):
                sym = tokenizer.vocab[tok]
                if sym in (LegalTokenizer.PAD, LegalTokenizer.UNK):
                    continue
                subtokens.append(sym)
        return reconstruct_arabic(subtokens)

    return recognize


def _make_character_recognize(
    model: nn.Module, tokenizer: CharacterLegalTokenizer
) -> Callable[[torch.Tensor], str]:
    from checks.recognition.legal.phrase_reconstruction import reconstruct_from_characters

    def recognize(batch: torch.Tensor) -> str:
        with torch.no_grad():
            logits = model(batch)
        ctc_ids = model.greedy_decode(logits)[0]
        raw = tokenizer.decode(ctc_ids)
        return reconstruct_from_characters(raw)

    return recognize


def load_legal_model(
    path: Path | str,
    *,
    legal_vocab_path: Path,
    char_vocab_path: Path,
    map_location: str | torch.device = "cpu",
) -> LoadedLegal:
    """Auto-detect architecture and return a uniform handle."""

    arch = _peek_architecture(path, map_location=map_location)
    if arch == "transformer":
        subword_tokenizer = LegalTokenizer.load(legal_vocab_path)
        transformer_model = load_transformer(path, map_location=map_location)
        return LoadedLegal(
            model=transformer_model,
            architecture="transformer",
            recognize=_make_transformer_recognize(transformer_model, subword_tokenizer),
            image_height=64,
            max_width=512,
            flip_horizontal=False,
        )
    if arch == "crnn_character":
        char_tokenizer = CharacterLegalTokenizer.load(char_vocab_path)
        char_model = load_crnn_character(path, map_location=map_location)
        return LoadedLegal(
            model=char_model,
            architecture="crnn_character",
            recognize=_make_character_recognize(char_model, char_tokenizer),
            image_height=140,
            max_width=1340,
            flip_horizontal=True,
        )
    raise ValueError(f"unsupported legal architecture {arch!r} in checkpoint {path}")


__all__ = ["LoadedLegal", "load_legal_model"]
