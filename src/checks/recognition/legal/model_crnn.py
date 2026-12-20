"""CRNN + CTC alternative for the legal recogniser (ablation only).

The transformer in :mod:`checks.recognition.legal.model` is the default;
this module exists so that the report's ablation section can compare
the encoder-decoder against a CTC baseline using identical training
data and tokeniser conventions. Picked via ``architecture: crnn`` in
``configs/recognition/legal_transformer.yaml``.

Vocabulary
----------
The CTC head emits over ``vocab_size + 1`` classes – the extra slot is
the CTC blank, placed at ``vocab_size`` (so its id never collides with
the tokenizer's PAD or UNK). Targets passed to ``nn.CTCLoss`` are the
flat sub-token id concatenation with PAD removed.

Tensor shapes::

    image       : (B, 1, 64, W)
    cnn_out     : (B, 512, 1, W//4 - 1)        (height collapses to 1)
    log_probs   : (T, B, vocab_size + 1)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from checks.data.tokenizers import LegalTokenizer


def _conv_block(
    in_ch: int, out_ch: int, *, kernel: int = 3, padding: int = 1, bn: bool = False
) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=padding)]
    if bn:
        layers.append(nn.BatchNorm2d(out_ch))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class LegalCRNN(nn.Module):  # type: ignore[misc]
    """CRNN with a CTC head sized to the legal sub-token vocabulary."""

    def __init__(
        self,
        *,
        vocab_size: int,
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.blank_id = vocab_size  # last extra class

        # H=64 needs one more (2,1) pool than the H=32 courtesy CRNN to
        # reach feature-map height 1 before the final 2×2 conv.
        self.cnn = nn.Sequential(
            _conv_block(1, 64),
            nn.MaxPool2d(2, 2),
            _conv_block(64, 128),
            nn.MaxPool2d(2, 2),
            _conv_block(128, 256, bn=True),
            _conv_block(256, 256),
            nn.MaxPool2d((2, 1), (2, 1)),
            _conv_block(256, 512, bn=True),
            _conv_block(512, 512),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.MaxPool2d((2, 1), (2, 1)),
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
        self.classifier = nn.Linear(2 * lstm_hidden, vocab_size + 1)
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
        feats = self.cnn(x)
        if feats.shape[2] != 1:
            raise RuntimeError(
                f"expected feature map height 1, got {feats.shape}; image height must be 64"
            )
        feats = feats.squeeze(2)  # (B, 512, T)
        feats = feats.permute(2, 0, 1)  # (T, B, 512)
        out, _ = self.lstm(feats)
        logits: torch.Tensor = self.classifier(out)
        return logits

    def greedy_decode(self, logits: torch.Tensor) -> list[list[int]]:
        with torch.no_grad():
            ids = logits.argmax(dim=-1).transpose(0, 1).cpu().tolist()
        decoded: list[list[int]] = []
        for seq in ids:
            collapsed: list[int] = []
            prev: int | None = None
            for idx in seq:
                if idx != prev and idx != self.blank_id and idx != LegalTokenizer.PAD_ID:
                    collapsed.append(int(idx))
                prev = int(idx)
            decoded.append(collapsed)
        return decoded


@dataclass
class LegalCRNNCheckpoint:
    state_dict: dict[str, torch.Tensor]
    vocab_size: int


def save_crnn_checkpoint(model: LegalCRNN, path: Any, **extra: Any) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "vocab_size": model.vocab_size,
        "architecture": "crnn",
        **extra,
    }
    torch.save(payload, path)


def load_crnn(path: Any, *, map_location: str | torch.device = "cpu") -> LegalCRNN:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model = LegalCRNN(vocab_size=int(payload["vocab_size"]))
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


__all__: Sequence[str] = [
    "LegalCRNN",
    "load_crnn",
    "save_crnn_checkpoint",
]
