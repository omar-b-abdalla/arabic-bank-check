"""Shared smoke-test configuration used by every training script.

The project follows a code-first, train-once workflow: scripts are validated
locally with a tiny budget before any real cloud run. Every training entry
point should accept a ``--smoke`` flag and, when set, swap its training loop
for a :class:`SmokeConfig` driven mini-run.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SmokeConfig:
    """Tiny budget used to validate a training script end-to-end.

    Attributes:
        samples: Number of dataset samples to load (cap on both train and val).
        epochs: Number of epochs to run.
        batch_size: Mini-batch size.
        device: Torch device string. Always ``"cpu"`` by default to keep
            smoke tests reproducible across machines.
    """

    samples: int = 8
    epochs: int = 2
    batch_size: int = 1
    device: str = "cpu"
