"""Train a YOLO detector for Part A.

Driven by ``configs/detection/yolov8s.yaml``. Two modes:

* default  – uses the real config + ``data/yolo/full/checks.yaml`` (which
  must be produced by :mod:`checks.detection.prepare_yolo` against
  ``data/manifests/{train,val}.txt``).
* ``--smoke`` – CPU-only sanity run on the 16-id smoke set with a tiny
  budget. Re-prepares ``data/yolo/smoke/`` from
  ``data/manifests/smoke.txt`` and overrides epochs/batch/imgsz/device.

Ultralytics is imported lazily so the unit tests can run in a minimal
environment.
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from checks.detection.prepare_yolo import prepare_yolo  # noqa: E402

LOGGER = logging.getLogger(__name__)

CONFIG_PATH = REPO / "configs" / "detection" / "yolov8s.yaml"
MANIFESTS = REPO / "data" / "manifests"


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _load_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} did not parse to a dict")
    return payload


def _smoke_overrides() -> dict[str, Any]:
    return {
        "model": "yolov8n.pt",
        "data_name": "smoke",
        "epochs": 2,
        "batch": 2,
        "imgsz": 320,
        "device": "cpu",
        "workers": 0,
        "name": "smoke",
        "patience": 0,
        "save_period": -1,
    }


def run_training(config: dict[str, Any], data_yaml: Path) -> Path:
    from ultralytics import YOLO  # heavy dep, imported lazily

    _set_seeds(int(config.get("seed", 42)))

    # Ultralytics' settings.yaml carries a global ``runs_dir`` that gets
    # *prepended* to any relative ``project`` arg, which on this machine
    # buries our outputs under /opt/homebrew/runs/detect/. Force the
    # project path to absolute so the run lands inside the repo.
    project_path = Path(config.get("project", "runs/detection"))
    if not project_path.is_absolute():
        project_path = REPO / project_path

    model = YOLO(config["model"])
    train_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": config["epochs"],
        "batch": config["batch"],
        "imgsz": config["imgsz"],
        "optimizer": config.get("optimizer", "SGD"),
        "lr0": config.get("lr0", 0.01),
        "lrf": config.get("lrf", 0.01),
        "momentum": config.get("momentum", 0.937),
        "weight_decay": config.get("weight_decay", 0.0005),
        "warmup_epochs": config.get("warmup_epochs", 3.0),
        "seed": config.get("seed", 42),
        "patience": config.get("patience", 30),
        "device": config.get("device", 0),
        "workers": config.get("workers", 4),
        "project": str(project_path),
        "name": config.get("name", "full"),
        "exist_ok": config.get("exist_ok", True),
        "save_period": config.get("save_period", 10),
        "verbose": config.get("verbose", True),
        # Augmentations.
        "hsv_h": config.get("hsv_h", 0.0),
        "hsv_s": config.get("hsv_s", 0.0),
        "hsv_v": config.get("hsv_v", 0.0),
        "degrees": config.get("degrees", 0.0),
        "translate": config.get("translate", 0.0),
        "scale": config.get("scale", 0.0),
        "shear": config.get("shear", 0.0),
        "perspective": config.get("perspective", 0.0),
        "flipud": config.get("flipud", 0.0),
        "fliplr": config.get("fliplr", 0.0),
        "mosaic": config.get("mosaic", 0.0),
        "mixup": config.get("mixup", 0.0),
        "copy_paste": config.get("copy_paste", 0.0),
    }

    LOGGER.info("starting Ultralytics training: %s", train_kwargs)
    results = model.train(**train_kwargs)

    save_dir = Path(getattr(results, "save_dir", train_kwargs["project"]))
    LOGGER.info("training finished, save_dir=%s", save_dir)
    return save_dir


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run a CPU-only sanity training on data/manifests/smoke.txt",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    config = _load_config(args.config)

    if args.smoke:
        config.update(_smoke_overrides())
        manifest = MANIFESTS / "smoke.txt"
        data_yaml = prepare_yolo(manifest, manifest, "smoke")
    else:
        data_yaml = REPO / "data" / "yolo" / config["data_name"] / "checks.yaml"
        if not data_yaml.exists():
            train_manifest = MANIFESTS / "train.txt"
            val_manifest = MANIFESTS / "val.txt"
            data_yaml = prepare_yolo(train_manifest, val_manifest, config["data_name"])

    run_training(config, data_yaml)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
