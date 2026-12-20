"""Train the Arabic legal-amount recogniser.

Two modes:

* default  – ``configs/recognition/legal_transformer.yaml`` against
  Session 1's train / val manifests.
* ``--smoke`` – overlays ``configs/recognition/legal_smoke.yaml`` on top
  of the real config (smaller transformer, smoke manifest, 2 epochs,
  CPU). Saves to ``runs/legal/smoke/``.
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from checks.data.audit import project_paths  # noqa: E402
from checks.data.char_tokenizer import CharacterLegalTokenizer  # noqa: E402
from checks.data.tokenizers import LegalTokenizer  # noqa: E402
from checks.recognition.legal.dataset import (  # noqa: E402
    LegalDataset,
    LegalPreprocessConfig,
    collate_legal_batch,
)
from checks.recognition.legal.model import (  # noqa: E402
    LegalTransformer,
    prepare_teacher_forcing,
    save_checkpoint,
    special_ids,
)
from checks.recognition.legal.model_crnn import LegalCRNN, save_crnn_checkpoint  # noqa: E402
from checks.recognition.legal.model_crnn_character import (  # noqa: E402
    LegalCRNNCharacter,
    save_crnn_character_checkpoint,
)

LOGGER = logging.getLogger(__name__)

CONFIG_PATH = REPO / "configs" / "recognition" / "legal_transformer.yaml"
SMOKE_OVERLAY = REPO / "configs" / "recognition" / "legal_smoke.yaml"


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} did not parse to a dict")
    return payload


def _build_loader(
    manifest: Path,
    *,
    tokenizer: LegalTokenizer | CharacterLegalTokenizer,
    augment: bool,
    config: dict[str, Any],
    shuffle: bool,
    label_format: str = "subword",
) -> DataLoader[Any]:
    dataset = LegalDataset(
        manifest,
        tokenizer,
        augment=augment,
        preprocess=LegalPreprocessConfig(
            image_height=int(config["image_height"]),
            max_width=int(config["max_width"]),
            flip_horizontal=bool(config.get("flip_horizontal", False)),
        ),
        seed=int(config.get("seed", 42)),
        label_format="character" if label_format == "character" else "subword",
    )
    return DataLoader(
        dataset,
        batch_size=int(config["batch_size"]),
        shuffle=shuffle,
        collate_fn=collate_legal_batch,
        num_workers=int(config.get("num_workers", 0)),
    )


def _build_transformer(config: dict[str, Any], vocab_size: int) -> LegalTransformer:
    return LegalTransformer(
        vocab_size=vocab_size,
        d_model=int(config["d_model"]),
        nhead=int(config["nhead"]),
        num_encoder_layers=int(config["num_encoder_layers"]),
        num_decoder_layers=int(config["num_decoder_layers"]),
        dim_feedforward=int(config["dim_feedforward"]),
        dropout=float(config["dropout"]),
        max_target_len=int(config["max_target_len"]),
    )


def _build_crnn(config: dict[str, Any], vocab_size: int) -> LegalCRNN:
    return LegalCRNN(
        vocab_size=vocab_size,
        lstm_hidden=int(config.get("lstm_hidden", 256)),
        lstm_layers=int(config.get("lstm_layers", 2)),
        dropout=float(config.get("dropout", 0.1)),
    )


def _build_crnn_character(config: dict[str, Any], vocab_size: int) -> LegalCRNNCharacter:
    return LegalCRNNCharacter(
        vocab_size=vocab_size,
        lstm_hidden=int(config.get("lstm_hidden", 256)),
        lstm_layers=int(config.get("lstm_layers", 2)),
        dropout=float(config.get("dropout", 0.1)),
    )


def _train_one_epoch(
    model: LegalTransformer,
    loader: DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float,
) -> float:
    model.train()
    running = 0.0
    n = 0
    for batch in loader:
        images = batch["images"].to(device)
        labels = batch["labels"].to(device)
        label_lengths = batch["label_lengths"].to(device)

        decoder_input, target = prepare_teacher_forcing(labels, label_lengths, model.specials)
        logits = model(images, decoder_input)  # (B, L, V)
        loss = criterion(
            logits.reshape(-1, logits.shape[-1]),
            target.reshape(-1),
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss: {loss.item()}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        bsz = images.shape[0]
        running += float(loss.item()) * bsz
        n += bsz
    return running / max(1, n)


@torch.no_grad()
def _val_loss(
    model: LegalTransformer,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    running = 0.0
    n = 0
    for batch in loader:
        images = batch["images"].to(device)
        labels = batch["labels"].to(device)
        label_lengths = batch["label_lengths"].to(device)
        decoder_input, target = prepare_teacher_forcing(labels, label_lengths, model.specials)
        logits = model(images, decoder_input)
        loss = criterion(
            logits.reshape(-1, logits.shape[-1]),
            target.reshape(-1),
        )
        bsz = images.shape[0]
        running += float(loss.item()) * bsz
        n += bsz
    return running / max(1, n)


def _train_one_epoch_crnn(
    model: LegalCRNN | LegalCRNNCharacter,
    loader: DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    ctc_loss: nn.CTCLoss,
    device: torch.device,
    grad_clip: float,
    pad_id: int,
) -> float:
    """Train one epoch of the CRNN ablation with CTC loss.

    Targets are the flat-concatenated sub-token id lists, with PAD
    positions stripped (CTC handles alignment, padding inflates the
    target length and biases the loss). This mirrors the courtesy CRNN
    training loop.
    """

    model.train()
    running = 0.0
    n = 0
    for batch in loader:
        images = batch["images"].to(device)
        labels = batch["labels"].to(device)
        label_lengths = batch["label_lengths"].to(device)

        # Flatten per-sample labels, dropping PAD positions.
        flat_labels: list[torch.Tensor] = []
        for i, length in enumerate(label_lengths.tolist()):
            row = labels[i, :length]
            row = row[row != pad_id]
            flat_labels.append(row)
        ctc_labels = torch.cat(flat_labels, dim=0)
        ctc_lengths = torch.tensor(
            [t.shape[0] for t in flat_labels], dtype=torch.long, device=device
        )

        logits = model(images)  # (T, B, C)
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        input_lengths = torch.full(
            size=(logits.shape[1],),
            fill_value=logits.shape[0],
            dtype=torch.long,
            device=device,
        )
        loss = ctc_loss(log_probs, ctc_labels, input_lengths, ctc_lengths)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite CRNN loss: {loss.item()}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        bsz = images.shape[0]
        running += float(loss.item()) * bsz
        n += bsz
    return running / max(1, n)


@torch.no_grad()
def _val_loss_crnn(
    model: LegalCRNN | LegalCRNNCharacter,
    loader: DataLoader[Any],
    ctc_loss: nn.CTCLoss,
    device: torch.device,
    pad_id: int,
) -> float:
    model.eval()
    running = 0.0
    n = 0
    for batch in loader:
        images = batch["images"].to(device)
        labels = batch["labels"].to(device)
        label_lengths = batch["label_lengths"].to(device)

        flat_labels: list[torch.Tensor] = []
        for i, length in enumerate(label_lengths.tolist()):
            row = labels[i, :length]
            row = row[row != pad_id]
            flat_labels.append(row)
        ctc_labels = torch.cat(flat_labels, dim=0)
        ctc_lengths = torch.tensor(
            [t.shape[0] for t in flat_labels], dtype=torch.long, device=device
        )

        logits = model(images)
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        input_lengths = torch.full(
            size=(logits.shape[1],),
            fill_value=logits.shape[0],
            dtype=torch.long,
            device=device,
        )
        loss = ctc_loss(log_probs, ctc_labels, input_lengths, ctc_lengths)
        bsz = images.shape[0]
        running += float(loss.item()) * bsz
        n += bsz
    return running / max(1, n)


def run_training(config: dict[str, Any]) -> Path:
    _set_seeds(int(config.get("seed", 42)))

    project = Path(config.get("project", "runs/legal"))
    if not project.is_absolute():
        project = REPO / project
    out_dir = project / str(config.get("name", "full"))
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = project_paths()
    architecture = str(config.get("architecture", "transformer")).lower()
    label_format = "character" if architecture == "crnn_character" else "subword"

    if label_format == "character":
        char_vocab_path = paths["manifests"] / "legal_char_vocab.json"
        if not char_vocab_path.exists():
            raise SystemExit(f"missing {char_vocab_path}; run scripts/build_char_vocab.py first")
        tokenizer: LegalTokenizer | CharacterLegalTokenizer = CharacterLegalTokenizer.load(
            char_vocab_path
        )
        LOGGER.info("loaded character tokenizer with vocab_size=%d", tokenizer.vocab_size)
    else:
        vocab_path = paths["manifests"] / "legal_vocab.json"
        tokenizer = LegalTokenizer.load(vocab_path)
        LOGGER.info("loaded sub-word tokenizer with vocab_size=%d", tokenizer.vocab_size)

    train_manifest = REPO / config["train_manifest"]
    val_manifest = REPO / config["val_manifest"]

    train_loader = _build_loader(
        train_manifest,
        tokenizer=tokenizer,
        augment=bool(config.get("augment", False)),
        config=config,
        shuffle=True,
        label_format=label_format,
    )
    val_loader = _build_loader(
        val_manifest,
        tokenizer=tokenizer,
        augment=False,
        config=config,
        shuffle=False,
        label_format=label_format,
    )

    device = torch.device(str(config.get("device", "cpu")))
    grad_clip = float(config.get("grad_clip", 0.0))
    epochs = int(config["epochs"])
    best_val = float("inf")
    best_path = out_dir / "best.pt"

    if architecture == "transformer":
        assert isinstance(tokenizer, LegalTokenizer)
        model_t = _build_transformer(config, vocab_size=tokenizer.vocab_size).to(device)
        optimizer = torch.optim.AdamW(
            model_t.parameters(),
            lr=float(config.get("lr", 3e-4)),
            weight_decay=float(config.get("weight_decay", 0.0)),
        )
        criterion = nn.CrossEntropyLoss(
            ignore_index=special_ids(tokenizer.vocab_size).pad,
            label_smoothing=float(config.get("label_smoothing", 0.0)),
        )
        for epoch in range(1, epochs + 1):
            train_loss = _train_one_epoch(
                model_t, train_loader, optimizer, criterion, device, grad_clip
            )
            val_loss = _val_loss(model_t, val_loader, criterion, device)
            LOGGER.info("epoch=%d train_loss=%.4f val_loss=%.4f", epoch, train_loss, val_loss)
            if val_loss < best_val:
                best_val = val_loss
                save_checkpoint(
                    model_t,
                    best_path,
                    config={**config},
                    epoch=epoch,
                    step=epoch * len(train_loader),
                    metrics={"train_loss": train_loss, "val_loss": val_loss},
                )
                LOGGER.info("  ↳ new best val_loss=%.4f, saved %s", val_loss, best_path)
        if not best_path.exists():
            save_checkpoint(
                model_t,
                best_path,
                config={**config},
                epoch=epochs,
                step=epochs * len(train_loader),
                metrics={"val_loss": best_val},
            )
    elif architecture == "crnn":
        assert isinstance(tokenizer, LegalTokenizer)
        model_c = _build_crnn(config, vocab_size=tokenizer.vocab_size).to(device)
        optimizer = torch.optim.AdamW(
            model_c.parameters(),
            lr=float(config.get("lr", 3e-4)),
            weight_decay=float(config.get("weight_decay", 0.0)),
        )
        ctc_loss = nn.CTCLoss(blank=model_c.blank_id, zero_infinity=True)
        pad_id = LegalTokenizer.PAD_ID
        for epoch in range(1, epochs + 1):
            train_loss = _train_one_epoch_crnn(
                model_c, train_loader, optimizer, ctc_loss, device, grad_clip, pad_id
            )
            val_loss = _val_loss_crnn(model_c, val_loader, ctc_loss, device, pad_id)
            LOGGER.info("epoch=%d train_loss=%.4f val_loss=%.4f", epoch, train_loss, val_loss)
            if val_loss < best_val:
                best_val = val_loss
                save_crnn_checkpoint(
                    model_c,
                    best_path,
                    config={**config},
                    epoch=epoch,
                    step=epoch * len(train_loader),
                    metrics={"train_loss": train_loss, "val_loss": val_loss},
                )
                LOGGER.info("  ↳ new best val_loss=%.4f, saved %s", val_loss, best_path)
        if not best_path.exists():
            save_crnn_checkpoint(
                model_c,
                best_path,
                config={**config},
                epoch=epochs,
                step=epochs * len(train_loader),
                metrics={"val_loss": best_val},
            )
    elif architecture == "crnn_character":
        assert isinstance(tokenizer, CharacterLegalTokenizer)
        model_cc = _build_crnn_character(config, vocab_size=tokenizer.vocab_size).to(device)
        optimizer = torch.optim.AdamW(
            model_cc.parameters(),
            lr=float(config.get("lr", 1e-3)),
            weight_decay=float(config.get("weight_decay", 0.0)),
        )
        ctc_loss = nn.CTCLoss(blank=model_cc.blank_id, zero_infinity=True)
        pad_id = CharacterLegalTokenizer.PAD_ID
        for epoch in range(1, epochs + 1):
            train_loss = _train_one_epoch_crnn(
                model_cc, train_loader, optimizer, ctc_loss, device, grad_clip, pad_id
            )
            val_loss = _val_loss_crnn(model_cc, val_loader, ctc_loss, device, pad_id)
            LOGGER.info("epoch=%d train_loss=%.4f val_loss=%.4f", epoch, train_loss, val_loss)
            if val_loss < best_val:
                best_val = val_loss
                save_crnn_character_checkpoint(
                    model_cc,
                    best_path,
                    config={**config},
                    epoch=epoch,
                    step=epoch * len(train_loader),
                    metrics={"train_loss": train_loss, "val_loss": val_loss},
                )
                LOGGER.info("  ↳ new best val_loss=%.4f, saved %s", val_loss, best_path)
        if not best_path.exists():
            save_crnn_character_checkpoint(
                model_cc,
                best_path,
                config={**config},
                epoch=epochs,
                step=epochs * len(train_loader),
                metrics={"val_loss": best_val},
            )
    else:
        raise ValueError(
            f"architecture must be 'transformer', 'crnn', or 'crnn_character', "
            f"got {architecture!r}"
        )

    return out_dir


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    config = _load_yaml(args.config)
    if args.smoke:
        config.update(_load_yaml(SMOKE_OVERLAY))
    run_training(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
