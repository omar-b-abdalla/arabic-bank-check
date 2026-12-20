"""Transformer encoder-decoder for Arabic legal-amount recognition.

Why encoder-decoder over CRNN+CTC
---------------------------------
CTC is excellent for monotonic alignment problems (digits laid out
left-to-right at fixed pace). The Arabic legal amount is markedly
different:

* Sub-token order is **right-to-left in script** but reads as a
  monotonic sequence in our gold tokenisation (we strip BiDi controls
  before encoding). Either model could handle that.
* The same image can decode to **variable-length sub-token sequences**
  with non-monotonic glue tokens (``و`` conjunctions, ``فقط/لا/غير``
  fixed phrases) that break the CTC blank-collapsing intuition.
* The vocabulary is 240 tokens — large enough that an attention-based
  decoder, which can reuse cross-attention to focus on whichever input
  region a sub-token comes from, is more flexible than a per-frame
  emission head.

For ablations we ship a CRNN+CTC baseline alongside in
``model_crnn.py``; pick between them via the ``architecture`` knob in
the YAML config.

Tensor shapes
-------------
Throughout this module we use ``B`` for batch, ``H/W`` for image
height/width, ``T`` for the *visual* sequence length emitted by the
CNN, ``L`` for the label sub-token sequence length, and ``V`` for the
vocabulary size including PAD/UNK::

    image                           : (B, 1, H, W)
    cnn_features                    : (B, d_model, 1, T)         (H collapses to 1)
    encoder memory                  : (T, B, d_model)
    decoder input ids (teacher)     : (B, L)
    decoder logits                  : (B, L, V)

We follow PyTorch's ``nn.Transformer`` convention: encoder/decoder
inputs have shape ``(seq_len, batch, d_model)``, NOT batch-first.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from checks.data.tokenizers import LegalTokenizer

# Special token ids the decoder needs in addition to the vocab.
# We reserve ``vocab_size`` and ``vocab_size + 1`` for BOS / EOS so the
# stored vocab JSON stays semantically clean (PAD=0, UNK=1, then sub-
# tokens). The model exposes the effective output classes count via
# :func:`output_vocab_size`.

PAD_ID = LegalTokenizer.PAD_ID
UNK_ID = LegalTokenizer.UNK_ID


@dataclass(frozen=True)
class LegalSpecialIds:
    pad: int
    unk: int
    bos: int
    eos: int


def special_ids(vocab_size: int) -> LegalSpecialIds:
    return LegalSpecialIds(pad=PAD_ID, unk=UNK_ID, bos=vocab_size, eos=vocab_size + 1)


def output_vocab_size(vocab_size: int) -> int:
    """Total number of decoder output classes (vocab + BOS + EOS)."""
    return vocab_size + 2


# ---------------------------------------------------------------------------
# CNN front-end
# ---------------------------------------------------------------------------


def _conv_block(
    in_ch: int, out_ch: int, *, kernel: int = 3, padding: int = 1, bn: bool = False
) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=padding)]
    if bn:
        layers.append(nn.BatchNorm2d(out_ch))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class _CNNFrontend(nn.Module):  # type: ignore[misc]
    """Extracts a sequence of feature columns from the input image.

    Height collapses ``64 → 1`` over four 2× pools; width keeps stride 4.
    Output shape: ``(B, d_model, 1, W // 4)``.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        # H=64 input collapses 64→32→16→8→4→2→1 across five pools and a
        # 2×2 head conv. W goes 1×→2×→4× downsample then loses one frame
        # at the head conv: ``T = W // 4 - 1``.
        self.body = nn.Sequential(
            _conv_block(1, 64),
            nn.MaxPool2d(2, 2),  # H/2, W/2
            _conv_block(64, 128),
            nn.MaxPool2d(2, 2),  # H/4, W/4
            _conv_block(128, 256, bn=True),
            _conv_block(256, 256),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/8, W/4
            _conv_block(256, d_model, bn=True),
            _conv_block(d_model, d_model),
            nn.MaxPool2d((2, 1), (2, 1)),  # H/16, W/4
            nn.MaxPool2d((2, 1), (2, 1)),  # H/32, W/4
            _conv_block(d_model, d_model, kernel=2, padding=0),  # H -> 1, W -> W/4 - 1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.body(x)
        if out.shape[2] != 1:
            raise RuntimeError(
                f"expected feature map height 1, got shape {out.shape}; "
                f"input image height must be 64"
            )
        return out  # (B, d_model, 1, T)


# ---------------------------------------------------------------------------
# Positional encoding
# ---------------------------------------------------------------------------


class _SinusoidalPE(nn.Module):  # type: ignore[misc]
    """Standard ``Attention is all you need`` sinusoidal PE."""

    def __init__(self, d_model: int, max_len: int = 1024) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div)
        pe[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pe", pe.unsqueeze(1))  # (max_len, 1, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, B, d_model)
        if x.shape[0] > self.pe.shape[0]:
            raise RuntimeError(
                f"sequence length {x.shape[0]} exceeds positional encoding "
                f"limit {self.pe.shape[0]}"
            )
        return x + self.pe[: x.shape[0]]


# ---------------------------------------------------------------------------
# Transformer encoder-decoder
# ---------------------------------------------------------------------------


class LegalTransformer(nn.Module):  # type: ignore[misc]
    """CNN → Transformer encoder → Transformer decoder.

    Use ``LegalTransformer(vocab_size=tokenizer.vocab_size, ...)``. The
    decoder emits over ``output_vocab_size(vocab_size)`` classes – the
    extra two are BOS and EOS.
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.10,
        max_target_len: int = 128,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.specials = special_ids(vocab_size)
        self.output_size = output_vocab_size(vocab_size)
        self.d_model = d_model
        self.max_target_len = max_target_len

        self.cnn = _CNNFrontend(d_model)
        self.encoder_pe = _SinusoidalPE(d_model, max_len=2048)
        self.decoder_pe = _SinusoidalPE(d_model, max_len=max_target_len + 4)

        self.token_embedding = nn.Embedding(self.output_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        self.classifier = nn.Linear(d_model, self.output_size)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    # -- helpers -------------------------------------------------------------

    def _encode(self, image: torch.Tensor) -> torch.Tensor:
        feats = self.cnn(image).squeeze(2)  # (B, d_model, T)
        feats = feats.permute(2, 0, 1)  # (T, B, d_model)
        feats = self.encoder_pe(feats)
        memory: torch.Tensor = self.encoder(feats)  # (T, B, d_model)
        return memory

    def _causal_mask(self, length: int, device: torch.device) -> torch.Tensor:
        # Bool mask (True = masked) matches the dtype of the key-padding
        # mask, avoiding the float/bool deprecation warning in torch 2.4+.
        return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)

    # -- forward (teacher forced) -------------------------------------------

    def forward(self, image: torch.Tensor, decoder_inputs: torch.Tensor) -> torch.Tensor:
        """Teacher-forced forward used during training.

        ``decoder_inputs`` is ``(B, L)`` and already includes a BOS at
        position 0. The classifier output is ``(B, L, V_out)`` so that
        the cross-entropy loss can be computed against the *next*
        target token at each position.
        """

        memory = self._encode(image)
        b, length = decoder_inputs.shape

        embed = self.token_embedding(decoder_inputs) * math.sqrt(self.d_model)
        embed = embed.transpose(0, 1)  # (L, B, d_model)
        embed = self.decoder_pe(embed)

        tgt_mask = self._causal_mask(length, device=embed.device)
        tgt_key_padding_mask = decoder_inputs == self.specials.pad

        decoded = self.decoder(
            tgt=embed,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        decoded = decoded.transpose(0, 1)  # (B, L, d_model)
        logits: torch.Tensor = self.classifier(decoded)  # (B, L, V_out)
        return logits

    # -- inference (autoregressive greedy) ----------------------------------

    def generate(
        self,
        image: torch.Tensor,
        *,
        max_len: int | None = None,
    ) -> list[list[int]]:
        """Greedy autoregressive decoding.

        Returns one list of sub-token ids per batch entry, with BOS / EOS
        / PAD already stripped. The loop terminates per-sample at EOS or
        the global ``max_len`` budget. Wrapped in ``torch.no_grad()``
        internally so the public signature stays type-annotated for mypy.
        """

        max_len = max_len or self.max_target_len
        with torch.no_grad():
            memory = self._encode(image)
            bsz = image.shape[0]
            device = image.device

            ys = torch.full((bsz, 1), self.specials.bos, dtype=torch.long, device=device)
            finished = torch.zeros(bsz, dtype=torch.bool, device=device)

            for _ in range(max_len):
                embed = self.token_embedding(ys) * math.sqrt(self.d_model)
                embed = embed.transpose(0, 1)
                embed = self.decoder_pe(embed)
                tgt_mask = self._causal_mask(ys.shape[1], device=device)
                decoded = self.decoder(tgt=embed, memory=memory, tgt_mask=tgt_mask)
                last_logits = self.classifier(decoded[-1])  # (B, V_out)
                next_token = last_logits.argmax(dim=-1)
                ys = torch.cat([ys, next_token.unsqueeze(1)], dim=1)
                finished = finished | (next_token == self.specials.eos)
                if bool(finished.all()):
                    break

        out: list[list[int]] = []
        for row in ys.tolist():
            stripped: list[int] = []
            for tok in row[1:]:  # drop the leading BOS
                if tok == self.specials.eos:
                    break
                if tok in (self.specials.pad, self.specials.bos):
                    continue
                stripped.append(int(tok))
            out.append(stripped)
        return out


# ---------------------------------------------------------------------------
# Helpers for training: prepend BOS / append EOS for teacher forcing
# ---------------------------------------------------------------------------


def prepare_teacher_forcing(
    label_ids: torch.Tensor,
    label_lengths: torch.Tensor,
    specials: LegalSpecialIds,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(decoder_input, target)`` from padded label ids.

    ``decoder_input`` is ``[BOS, t_0, t_1, ..., t_{L-1}]`` with PAD on
    positions past ``label_len``. ``target`` is the same shifted left so
    position ``i`` is the token to predict at step ``i``.

    The shapes are ``(B, max_len + 1)`` for both. PAD positions in the
    target are masked out by ``ignore_index=PAD_ID`` in the loss.
    """

    bsz, max_len = label_ids.shape
    device = label_ids.device

    decoder_input = torch.full((bsz, max_len + 1), specials.pad, dtype=torch.long, device=device)
    target = torch.full((bsz, max_len + 1), specials.pad, dtype=torch.long, device=device)
    decoder_input[:, 0] = specials.bos
    for i in range(bsz):
        length = int(label_lengths[i].item())
        if length > 0:
            decoder_input[i, 1 : 1 + length] = label_ids[i, :length]
            target[i, :length] = label_ids[i, :length]
        target[i, length] = specials.eos
    return decoder_input, target


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


@dataclass
class LegalCheckpoint:
    state_dict: dict[str, torch.Tensor]
    config: dict[str, Any]
    epoch: int
    step: int
    metrics: dict[str, float]


def save_checkpoint(model: LegalTransformer, path: Any, **extra: Any) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "vocab_size": model.vocab_size,
        "d_model": model.d_model,
        "max_target_len": model.max_target_len,
        "architecture": "transformer",
        **extra,
    }
    torch.save(payload, path)


def load_transformer(
    path: Any,
    *,
    map_location: str | torch.device = "cpu",
    overrides: dict[str, Any] | None = None,
) -> LegalTransformer:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    cfg = dict(payload.get("config") or {})
    if overrides:
        cfg.update(overrides)
    model = LegalTransformer(
        vocab_size=int(payload["vocab_size"]),
        d_model=int(payload.get("d_model", cfg.get("d_model", 256))),
        nhead=int(cfg.get("nhead", 8)),
        num_encoder_layers=int(cfg.get("num_encoder_layers", 4)),
        num_decoder_layers=int(cfg.get("num_decoder_layers", 4)),
        dim_feedforward=int(cfg.get("dim_feedforward", 1024)),
        dropout=float(cfg.get("dropout", 0.10)),
        max_target_len=int(payload.get("max_target_len", cfg.get("max_target_len", 128))),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model


__all__: Sequence[str] = [
    "LegalSpecialIds",
    "LegalTransformer",
    "load_transformer",
    "output_vocab_size",
    "prepare_teacher_forcing",
    "save_checkpoint",
    "special_ids",
]
