"""CRNN (CNN + BiLSTM + CTC) for courtesy amount recognition.

Architecture
------------
Input  : (B, 1, 32, W)  – grayscale courtesy patch, fixed height 32 px,
                          variable width up to ``preprocess.max_width``.

CNN feature extractor (height collapses to 1, width stride 4)::

    Conv(1→64, 3×3, p=1)  → ReLU → MaxPool(2,2)            (B, 64, 16, W/2)
    Conv(64→128, 3×3, p=1) → ReLU → MaxPool(2,2)           (B, 128, 8, W/4)
    Conv(128→256, 3×3, p=1) → BN → ReLU
    Conv(256→256, 3×3, p=1) → ReLU → MaxPool((2,1))        (B, 256, 4, W/4)
    Conv(256→512, 3×3, p=1) → BN → ReLU
    Conv(512→512, 3×3, p=1) → ReLU → MaxPool((2,1))        (B, 512, 2, W/4)
    Conv(512→512, 2×2, p=0) → ReLU                         (B, 512, 1, W/4-1)

Receptive field along the time axis is roughly **30-40 pixels** at the
final feature map (each MaxPool / stride doubles or halves contributions
of preceding kernels). This is wider than the typical digit width on the
courtesy patch (~10-15 px after our 32-px-height resize), so a single
output frame can attend to ≥ 2 digits at once – a BiLSTM bridge then
spreads context further.

Sequence head::

    BiLSTM(input=512, hidden=256, layers=2)                (T, B, 512)
    Linear(512 → CTCVocab.SIZE)                            (T, B, 13)

We follow the standard PyTorch CTC convention: the loss expects log-
softmax inputs with shape ``(T, B, C)`` and integer targets, where ``C``
is the number of classes including the blank. Our blank id is fixed at
``CTCVocab.BLANK`` (= 12).

Vocab
-----
The model never works in tokenizer ids directly – everything in this
module uses the compact :class:`CTCVocab` encoding to keep PAD off the
softmax. Use :func:`CTCVocab.from_tokenizer_token_list` and
:func:`CTCVocab.to_tokenizer_ids` at the dataset / decode boundaries.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from torch import nn

from checks.data.tokenizers import COURTESY_VOCAB, CourtesyTokenizer


@dataclass(frozen=True)
class _CTCVocabConstants:
    """Compact CTC-side vocab.

    The recogniser emits exactly these classes; PAD is *not* representable
    because CTC handles the alignment / repetition itself. The tokenizer
    PAD token (id 10) is therefore stripped from training targets.
    """

    DOT: int = 10
    SLASH: int = 11
    BLANK: int = 12
    SIZE: int = 13  # 0-9 digits + dot + slash + blank


class CTCVocab:
    """Static helpers and id mapping between :class:`CourtesyTokenizer` and CTC."""

    DOT: ClassVar[int] = _CTCVocabConstants.DOT
    SLASH: ClassVar[int] = _CTCVocabConstants.SLASH
    BLANK: ClassVar[int] = _CTCVocabConstants.BLANK
    SIZE: ClassVar[int] = _CTCVocabConstants.SIZE

    _TOK_TO_CTC: ClassVar[dict[int, int]] = {
        COURTESY_VOCAB.DOT_ID: _CTCVocabConstants.DOT,
        COURTESY_VOCAB.SLASH_ID: _CTCVocabConstants.SLASH,
    }
    _CTC_TO_TOK: ClassVar[dict[int, int]] = {
        _CTCVocabConstants.DOT: COURTESY_VOCAB.DOT_ID,
        _CTCVocabConstants.SLASH: COURTESY_VOCAB.SLASH_ID,
    }

    @staticmethod
    def from_tokenizer_token_list(token_ids: Sequence[int | str]) -> list[int]:
        """Drop PAD, map ``.``/``/`` to compact ids, copy digits unchanged.

        Accepts either pure-int tokenizer ids or the gold mixed-type list
        from ``CourtesyAmounts/`` (where ``.`` / ``/`` may be string).
        """

        out: list[int] = []
        for tok in token_ids:
            if isinstance(tok, str):
                if tok == ".":
                    out.append(CTCVocab.DOT)
                elif tok == "/":
                    out.append(CTCVocab.SLASH)
                else:
                    raise ValueError(f"unexpected courtesy token {tok!r}")
                continue
            tid = int(tok)
            if tid == COURTESY_VOCAB.PAD_ID:
                continue
            if tid in CTCVocab._TOK_TO_CTC:
                out.append(CTCVocab._TOK_TO_CTC[tid])
            elif 0 <= tid <= 9:
                out.append(tid)
            else:
                raise ValueError(f"unexpected tokenizer id {tid}")
        return out

    @staticmethod
    def to_tokenizer_ids(ctc_ids: Sequence[int]) -> list[int]:
        """Inverse of :func:`from_tokenizer_token_list`. Drops blanks."""

        out: list[int] = []
        for cid in ctc_ids:
            if cid == CTCVocab.BLANK:
                continue
            if cid in CTCVocab._CTC_TO_TOK:
                out.append(CTCVocab._CTC_TO_TOK[cid])
            elif 0 <= cid <= 9:
                out.append(cid)
            else:
                raise ValueError(f"unexpected ctc id {cid}")
        return out

    @staticmethod
    def decode_to_str(ctc_ids: Sequence[int]) -> str:
        """Convenience: CTC ids → digit / fraction string (no PAD)."""

        return CourtesyTokenizer().decode(CTCVocab.to_tokenizer_ids(ctc_ids))


# ---------------------------------------------------------------------------
# CRNN
# ---------------------------------------------------------------------------


def _conv_block(
    in_ch: int,
    out_ch: int,
    *,
    kernel: int = 3,
    padding: int = 1,
    bn: bool = False,
) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=padding)]
    if bn:
        layers.append(nn.BatchNorm2d(out_ch))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class CRNN(nn.Module):  # type: ignore[misc]
    """CNN backbone + 2-layer BiLSTM head, CTC-ready output."""

    def __init__(
        self,
        *,
        num_classes: int = CTCVocab.SIZE,
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes

        # CNN backbone — height collapses 32 → 1, width stride 4.
        self.cnn = nn.Sequential(
            _conv_block(1, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            _conv_block(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            _conv_block(128, 256, bn=True),
            _conv_block(256, 256),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            _conv_block(256, 512, bn=True),
            _conv_block(512, 512),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            _conv_block(512, 512, kernel=2, padding=0),
        )

        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=False,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        self.classifier = nn.Linear(2 * lstm_hidden, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` is ``(B, 1, 32, W)``. Output is ``(T, B, num_classes)``.

        ``T = (W // 4) - 1`` for any divisible-by-4 width; the last
        ``Conv(2, padding=0)`` shaves one frame.
        """

        feats = self.cnn(x)  # (B, 512, 1, T)
        if feats.shape[2] != 1:
            raise RuntimeError(
                f"expected feature map height 1, got {feats.shape}; "
                "did the input height differ from 32?"
            )
        feats = feats.squeeze(2)  # (B, 512, T)
        feats = feats.permute(2, 0, 1)  # (T, B, 512)

        out, _ = self.lstm(feats)  # (T, B, 2*hidden)
        logits: torch.Tensor = self.classifier(out)  # (T, B, num_classes)
        return logits

    def greedy_decode(self, logits: torch.Tensor) -> list[list[int]]:
        """Vanilla CTC greedy decode: argmax → collapse repeats → strip blanks."""

        with torch.no_grad():
            # logits: (T, B, C). Take argmax along C, transpose to (B, T).
            ids = logits.argmax(dim=-1).transpose(0, 1).cpu().tolist()
        decoded: list[list[int]] = []
        for seq in ids:
            collapsed: list[int] = []
            prev: int | None = None
            for idx in seq:
                if idx != prev and idx != CTCVocab.BLANK:
                    collapsed.append(int(idx))
                prev = int(idx)
            decoded.append(collapsed)
        return decoded


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


@dataclass
class CourtesyCheckpoint:
    """Wrapper around the saved state-dict + minimal metadata."""

    state_dict: dict[str, torch.Tensor]
    config: dict[str, Any]
    epoch: int
    step: int
    metrics: dict[str, float]


def save_checkpoint(model: CRNN, path: str | Any, **extra: Any) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "num_classes": model.num_classes,
        "architecture": "crnn",
        **extra,
    }
    torch.save(payload, path)


def load_checkpoint(path: str | Any, *, map_location: str | torch.device = "cpu") -> CRNN:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    num_classes = int(payload.get("num_classes", CTCVocab.SIZE))
    model = CRNN(num_classes=num_classes)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
