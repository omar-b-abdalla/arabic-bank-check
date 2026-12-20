"""Paper-aligned CRNN+CTC for character-level Arabic legal recognition.

This is the third Part-C variant, sized to match the dimensions
documented in `docs/REFERENCE_PAPER_NOTES.md`:

* Input: ``(B, 1, 140, 1340)`` greyscale crops, normalised to ``[0, 1]``.
* Vocab: per-character (paper reports 24, ours is ~52 due to digit /
  diacritic preservation – see `docs/REFERENCE_PAPER_NOTES.md` § "How
  our 238-sub-token approach diverges").
* Output: CTC log-probs of shape ``(T, B, V + 1)`` where ``V`` is the
  character vocab size and the extra slot is the CTC blank
  (``blank_id = vocab_size``, matches our other CTC heads).

Backbone shape derivation
-------------------------

Six pooling stages collapse height 140 → 1, width keeps stride 4::

    Input            (B, 1,   140, 1340)
    Conv 1→64,   BN, ReLU, MaxPool(2,2)   → (B, 64,  70, 670)
    Conv 64→128, BN, ReLU, MaxPool(2,2)   → (B, 128, 35, 335)
    Conv 128→256,BN, ReLU, MaxPool(2,1)   → (B, 256, 17, 335)   (floor(35/2)=17)
    Conv 256→256,BN, ReLU, MaxPool(2,1)   → (B, 256,  8, 335)
    Conv 256→512,BN, ReLU, MaxPool(2,1)   → (B, 512,  4, 335)
    Conv 512→512,BN, ReLU, MaxPool(2,1)   → (B, 512,  2, 335)
    Conv 512→512, k=(2,2), p=0            → (B, 512,  1, 334)

Note: ``floor(35/2)=17``, ``floor(17/2)=8``, ``floor(8/2)=4``, etc.
After the final 2×2 head conv, height is 1 and width is ``W/4 - 1``
(``334`` for the 1340 input). For the smoke override at half resolution
(140 → 70, 1340 → 670), the same backbone yields height 1 too because
``floor(70/2)=35``... wait — half-resolution height 70 lands the chain
on ``floor(70/2)=35, 35→17, 17→8, 8→4, 4→2, 2→1`` after six pools and
the head shave to 0. That under-shaves; smoke uses image_height=140 to
keep the math simple, but with batch_size=2 and only 16 samples it
still fits in M3 CPU memory comfortably. See the smoke config.

Sequence head: ``(T, B, 512)`` → BiLSTM(2 layers, hidden 256) → Linear
to ``vocab_size + 1`` classes.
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


class LegalCRNNCharacter(nn.Module):  # type: ignore[misc]
    """Character-level CRNN+CTC for the paper-aligned ablation.

    Use ``LegalCRNNCharacter(vocab_size=char_tokenizer.vocab_size)``;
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
            nn.MaxPool2d(2, 2),  # (140, 1340) → (70, 670)
            _conv_bn_relu(64, 128),
            nn.MaxPool2d(2, 2),  # → (35, 335)
            _conv_bn_relu(128, 256),
            nn.MaxPool2d((2, 1), (2, 1)),  # → (17, 335)
            _conv_bn_relu(256, 256),
            nn.MaxPool2d((2, 1), (2, 1)),  # → (8, 335)
            _conv_bn_relu(256, 512),
            nn.MaxPool2d((2, 1), (2, 1)),  # → (4, 335)
            _conv_bn_relu(512, 512),
            nn.MaxPool2d((2, 1), (2, 1)),  # → (2, 335)
            nn.Conv2d(512, 512, kernel_size=2, padding=0),  # → (1, 334)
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
                f"expected feature map height 1, got {feats.shape}; " "image height must be 140"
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
class LegalCRNNCharacterCheckpoint:
    state_dict: dict[str, torch.Tensor]
    vocab_size: int


def save_crnn_character_checkpoint(model: LegalCRNNCharacter, path: Any, **extra: Any) -> None:
    # Persist the LSTM hyper-parameters so the loader can rebuild the
    # exact module shape on disk; without these, loading a smoke
    # checkpoint (smaller LSTM) into a default-sized model errors with
    # ``Missing key`` / ``size mismatch``.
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


def load_crnn_character(
    path: Any, *, map_location: str | torch.device = "cpu"
) -> LegalCRNNCharacter:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model = LegalCRNNCharacter(
        vocab_size=int(payload["vocab_size"]),
        lstm_hidden=int(payload.get("lstm_hidden", 256)),
        lstm_layers=int(payload.get("lstm_layers", 2)),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


__all__: Sequence[str] = [
    "LegalCRNNCharacter",
    "load_crnn_character",
    "save_crnn_character_checkpoint",
]
