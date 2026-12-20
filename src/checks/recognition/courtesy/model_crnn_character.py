"""Character-level CRNN+CTC for courtesy amount recognition.

Mirrors :class:`checks.recognition.legal.model_crnn_character.LegalCRNNCharacter`
exactly — the same six-stage CNN backbone tuned for ``H=140`` input,
the same BiLSTM head, and the same CTC blank convention. The only
differences from the legal twin are:

* Vocab size is governed by :class:`CharacterCourtesyTokenizer`
  (defaults to 14: ``<pad>``, ``<unk>``, ``0-9``, ``.``, ``/``).
* The classifier's blank-logit bias is initialised to ``-2.0``,
  carrying forward the courtesy-side defensive fix that suppresses the
  trivial all-blank CTC attractor at epoch 0.

Backbone shape derivation (identical to the legal twin)::

    Input            (B, 1, 140, W)
    Conv 1→64,   BN, ReLU, MaxPool(2,2)   → (B, 64,  70, W/2)
    Conv 64→128, BN, ReLU, MaxPool(2,2)   → (B, 128, 35, W/4)
    Conv 128→256,BN, ReLU, MaxPool(2,1)   → (B, 256, 17, W/4)
    Conv 256→256,BN, ReLU, MaxPool(2,1)   → (B, 256,  8, W/4)
    Conv 256→512,BN, ReLU, MaxPool(2,1)   → (B, 512,  4, W/4)
    Conv 512→512,BN, ReLU, MaxPool(2,1)   → (B, 512,  2, W/4)
    Conv 512→512, k=(2,2), p=0            → (B, 512,  1, W/4-1)

Sequence head: ``(T, B, 512)`` → BiLSTM(2 layers, hidden 256) → Linear
to ``vocab_size + 1`` classes (the extra slot is the CTC blank, with
``blank_id = vocab_size``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


def _conv_bn_relu(in_ch: int, out_ch: int, *, kernel: int = 3, padding: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=padding),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class CourtesyCRNNCharacter(nn.Module):  # type: ignore[misc]
    """Character-level CRNN+CTC for courtesy digit recognition.

    Use ``CourtesyCRNNCharacter(vocab_size=tokenizer.vocab_size)``;
    the output head adds one extra class for the CTC blank.
    """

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
        self.blank_id = vocab_size  # extra class on the output head.

        self.cnn = nn.Sequential(
            _conv_bn_relu(1, 64),
            nn.MaxPool2d(2, 2),  # (140, W) → (70, W/2)
            _conv_bn_relu(64, 128),
            nn.MaxPool2d(2, 2),  # → (35, W/4)
            _conv_bn_relu(128, 256),
            nn.MaxPool2d((2, 1), (2, 1)),  # → (17, W/4)
            _conv_bn_relu(256, 256),
            nn.MaxPool2d((2, 1), (2, 1)),  # → (8, W/4)
            _conv_bn_relu(256, 512),
            nn.MaxPool2d((2, 1), (2, 1)),  # → (4, W/4)
            _conv_bn_relu(512, 512),
            nn.MaxPool2d((2, 1), (2, 1)),  # → (2, W/4)
            nn.Conv2d(512, 512, kernel_size=2, padding=0),  # → (1, W/4-1)
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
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

        # Suppress blank emission at init so the model is forced to emit
        # non-blank classes from epoch 1, blocking the all-blank CTC
        # attractor. Carries forward from courtesy-defensive-fixes.
        with torch.no_grad():
            self.classifier.bias[self.blank_id] = -2.0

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
                f"expected feature map height 1, got {feats.shape}; image height must be 140"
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
                if idx != prev and idx != self.blank_id:
                    collapsed.append(int(idx))
                prev = int(idx)
            decoded.append(collapsed)
        return decoded


@dataclass
class CourtesyCRNNCharacterCheckpoint:
    state_dict: dict[str, torch.Tensor]
    vocab_size: int


def save_courtesy_crnn_character_checkpoint(
    model: CourtesyCRNNCharacter, path: Any, **extra: Any
) -> None:
    lstm = model.lstm
    payload = {
        "state_dict": model.state_dict(),
        "vocab_size": model.vocab_size,
        "lstm_hidden": int(lstm.hidden_size),
        "lstm_layers": int(lstm.num_layers),
        "architecture": "crnn_character",
        **extra,
    }
    torch.save(payload, path)


def load_courtesy_crnn_character(
    path: Any, *, map_location: str | torch.device = "cpu"
) -> CourtesyCRNNCharacter:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model = CourtesyCRNNCharacter(
        vocab_size=int(payload["vocab_size"]),
        lstm_hidden=int(payload.get("lstm_hidden", 256)),
        lstm_layers=int(payload.get("lstm_layers", 2)),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


__all__: Sequence[str] = [
    "CourtesyCRNNCharacter",
    "load_courtesy_crnn_character",
    "save_courtesy_crnn_character_checkpoint",
]
