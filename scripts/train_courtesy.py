"""Train the courtesy CRNN with CTC loss.

Two modes:

* default  – uses ``configs/recognition/courtesy_crnn.yaml`` against the
  Session 1 train / val manifests.
* ``--smoke`` – CPU sanity run on the 16-id smoke set with GT-cropped
  patches, batch 2, 2 epochs. Saves to ``runs/courtesy/smoke/``.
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

from checks.data.char_tokenizer import CharacterCourtesyTokenizer  # noqa: E402
from checks.recognition.courtesy.dataset import (  # noqa: E402
    CourtesyDataset,
    PreprocessConfig,
    collate_batch,
)
from checks.recognition.courtesy.model import CRNN, CTCVocab, save_checkpoint  # noqa: E402
from checks.recognition.courtesy.model_crnn_character import (  # noqa: E402
    CourtesyCRNNCharacter,
    save_courtesy_crnn_character_checkpoint,
)

LOGGER = logging.getLogger(__name__)

CONFIG_PATH = REPO / "configs" / "recognition" / "courtesy_crnn.yaml"
MANIFESTS = REPO / "data" / "manifests"


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} did not parse to a dict")
    return payload


def _smoke_overrides() -> dict[str, Any]:
    return {
        "epochs": 2,
        "batch_size": 2,
        "device": "cpu",
        "num_workers": 0,
        "name": "smoke",
        "patience": 0,
        "augment": False,
        "image_height": 32,
        "max_width": 256,
        "train_manifest": "data/manifests/smoke.txt",
        "val_manifest": "data/manifests/smoke.txt",
    }


COURTESY_CHAR_VOCAB_PATH = MANIFESTS / "courtesy_char_vocab.json"


def build_model(config: dict[str, Any]) -> CRNN:
    return CRNN(
        num_classes=CTCVocab.SIZE,
        lstm_hidden=int(config.get("lstm_hidden", 256)),
        lstm_layers=int(config.get("lstm_layers", 2)),
        dropout=float(config.get("dropout", 0.1)),
    )


def _resolve_char_tokenizer() -> CharacterCourtesyTokenizer:
    """Load the persisted courtesy character vocab, fitting + saving on first use."""

    if COURTESY_CHAR_VOCAB_PATH.exists():
        return CharacterCourtesyTokenizer.load(COURTESY_CHAR_VOCAB_PATH)
    tok = CharacterCourtesyTokenizer()
    tok.save(COURTESY_CHAR_VOCAB_PATH)
    LOGGER.info("wrote courtesy char vocab to %s", COURTESY_CHAR_VOCAB_PATH)
    return tok


def _make_loader(
    manifest: Path,
    *,
    augment: bool,
    config: dict[str, Any],
    shuffle: bool,
    char_tokenizer: CharacterCourtesyTokenizer | None = None,
) -> DataLoader[Any]:
    dataset = CourtesyDataset(
        manifest,
        augment=augment,
        preprocess=PreprocessConfig(
            image_height=int(config["image_height"]),
            max_width=int(config["max_width"]),
        ),
        seed=int(config.get("seed", 42)),
        char_tokenizer=char_tokenizer,
    )
    return DataLoader(
        dataset,
        batch_size=int(config["batch_size"]),
        shuffle=shuffle,
        collate_fn=collate_batch,
        num_workers=int(config.get("num_workers", 0)),
    )


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    optimizer: torch.optim.Optimizer,
    ctc_loss: nn.CTCLoss,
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
        image_widths = batch["image_widths"].to(device)

        logits = model(images)  # (T, B, C)
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        # CNN width-stride: T_i = (W_i // 4) - 1. Pass per-sample content
        # length so CTC ignores the uniform-white padded tail.
        input_lengths = (image_widths // 4 - 1).clamp(min=1).long()

        loss = ctc_loss(log_probs, labels, input_lengths, label_lengths)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss encountered: {loss.item()}")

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
    model: nn.Module,
    loader: DataLoader[Any],
    ctc_loss: nn.CTCLoss,
    device: torch.device,
) -> float:
    model.eval()
    running = 0.0
    n = 0
    for batch in loader:
        images = batch["images"].to(device)
        labels = batch["labels"].to(device)
        label_lengths = batch["label_lengths"].to(device)
        image_widths = batch["image_widths"].to(device)
        logits = model(images)
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        input_lengths = (image_widths // 4 - 1).clamp(min=1).long()
        loss = ctc_loss(log_probs, labels, input_lengths, label_lengths)
        bsz = images.shape[0]
        running += float(loss.item()) * bsz
        n += bsz
    return running / max(1, n)


def run_training(config: dict[str, Any]) -> Path:
    _set_seeds(int(config.get("seed", 42)))

    project = Path(config.get("project", "runs/courtesy"))
    if not project.is_absolute():
        project = REPO / project
    out_dir = project / str(config.get("name", "full"))
    out_dir.mkdir(parents=True, exist_ok=True)

    train_manifest = REPO / config["train_manifest"]
    val_manifest = REPO / config["val_manifest"]

    architecture = str(config.get("architecture", "crnn"))
    char_tokenizer: CharacterCourtesyTokenizer | None = None
    if architecture == "crnn":
        save_fn = save_checkpoint
        blank_id = CTCVocab.BLANK
    elif architecture == "crnn_character":
        char_tokenizer = _resolve_char_tokenizer()
        save_fn = save_courtesy_crnn_character_checkpoint
        # blank_id derived from model below.
        blank_id = None
    else:
        raise ValueError(f"unknown architecture {architecture!r}")

    train_loader = _make_loader(
        train_manifest,
        augment=bool(config.get("augment", False)),
        config=config,
        shuffle=True,
        char_tokenizer=char_tokenizer,
    )
    val_loader = _make_loader(
        val_manifest,
        augment=False,
        config=config,
        shuffle=False,
        char_tokenizer=char_tokenizer,
    )

    device = torch.device(str(config.get("device", "cpu")))
    if architecture == "crnn":
        model: nn.Module = build_model(config).to(device)
    else:
        assert char_tokenizer is not None
        model = CourtesyCRNNCharacter(
            vocab_size=char_tokenizer.vocab_size,
            lstm_hidden=int(config.get("lstm_hidden", 256)),
            lstm_layers=int(config.get("lstm_layers", 2)),
            dropout=float(config.get("dropout", 0.1)),
        ).to(device)
        blank_id = model.blank_id

    optimizer_name = str(config.get("optimizer", "AdamW")).lower()
    if optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config.get("lr", 1e-3)),
            weight_decay=float(config.get("weight_decay", 0.0)),
        )
    elif optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=float(config.get("lr", 1e-3)),
            momentum=0.9,
            weight_decay=float(config.get("weight_decay", 0.0)),
        )
    else:
        raise ValueError(f"unknown optimizer {optimizer_name!r}")

    assert blank_id is not None
    ctc_loss = nn.CTCLoss(blank=blank_id, zero_infinity=True)
    grad_clip = float(config.get("grad_clip", 0.0))
    epochs = int(config["epochs"])
    best_val = float("inf")
    best_path = out_dir / "best.pt"

    for epoch in range(1, epochs + 1):
        train_loss = _train_one_epoch(model, train_loader, optimizer, ctc_loss, device, grad_clip)
        val_loss = _val_loss(model, val_loader, ctc_loss, device)
        LOGGER.info("epoch=%d train_loss=%.4f val_loss=%.4f", epoch, train_loss, val_loss)
        if val_loss < best_val:
            best_val = val_loss
            save_fn(
                model,
                best_path,
                config={**config},
                epoch=epoch,
                step=epoch * len(train_loader),
                metrics={"train_loss": train_loss, "val_loss": val_loss},
            )
            LOGGER.info("  ↳ new best val_loss=%.4f, saved %s", val_loss, best_path)

    if not best_path.exists():
        save_fn(
            model,
            best_path,
            config={**config},
            epoch=epochs,
            step=epochs * len(train_loader),
            metrics={"val_loss": best_val},
        )
    return out_dir


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run a CPU sanity training on data/manifests/smoke.txt",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    config = _load_config(args.config)
    if args.smoke:
        config.update(_smoke_overrides())
    run_training(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
