#!/usr/bin/env python3
"""fig_courtesy_training_trajectory.png — collapsed vs CRNN-character overlay.

Two stacked subplots: top = train_loss, bottom = val_loss. Each panel has two
lines: the collapsed CRNN baseline (red, 80 epochs, plateau ≈ 2.29) and the
CRNN-character resolution (blue, 100 epochs, smooth descent).

Data sources on session/cloud-results:
  - runs/cloud_train.log STEP 4a (collapsed; each epoch line duplicated by the
    cloud tmux stdout+stderr capture — dedupe via dict-by-epoch overwrite)
  - runs/mini_campaign.log (resolution; not duplicated)
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "report" / "figures" / "fig_courtesy_training_trajectory.png"

EPOCH_RE = re.compile(r"INFO epoch=(\d+) train_loss=([\d.]+) val_loss=([\d.]+)")
STEP_RE = re.compile(r"\[campaign\].* :: STEP (\S+) ::")


def git_show(path: str) -> str:
    return subprocess.check_output(["git", "show", f"session/cloud-results:{path}"], text=True)


def parse_log(text: str, step: str | None = None) -> dict[int, tuple[float, float]]:
    """Return {epoch: (train_loss, val_loss)} for the named STEP section.

    If step is None, parses the whole text (single-model logs). Duplicate epoch
    lines are deduped by dict overwrite.
    """
    rows: dict[int, tuple[float, float]] = {}
    in_section = step is None
    for line in text.splitlines():
        m_step = STEP_RE.search(line)
        if m_step:
            in_section = step is not None and m_step.group(1) == step
            continue
        if not in_section:
            continue
        m = EPOCH_RE.search(line)
        if m:
            rows[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    return rows


def main() -> None:
    collapsed = parse_log(git_show("runs/cloud_train.log"), step="4a")
    resolution = parse_log(git_show("runs/mini_campaign.log"))

    if not collapsed or not resolution:
        raise SystemExit(f"empty parse: collapsed={len(collapsed)} resolution={len(resolution)}")

    ec = sorted(collapsed)
    er = sorted(resolution)
    c_train = [collapsed[e][0] for e in ec]
    c_val = [collapsed[e][1] for e in ec]
    r_train = [resolution[e][0] for e in er]
    r_val = [resolution[e][1] for e in er]

    fig, (ax_t, ax_v) = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
    ax_t.plot(ec, c_train, color="C3", linewidth=1.6, label="Collapsed CRNN baseline")
    ax_t.plot(er, r_train, color="C0", linewidth=1.6, label="CRNN-character (resolution)")
    ax_t.set_ylabel("train loss")
    ax_t.set_yscale("log")
    ax_t.grid(True, alpha=0.3, which="both")

    ax_v.plot(ec, c_val, color="C3", linewidth=1.6)
    ax_v.plot(er, r_val, color="C0", linewidth=1.6)
    ax_v.set_ylabel("val loss")
    ax_v.set_xlabel("epoch")
    ax_v.set_yscale("log")
    ax_v.grid(True, alpha=0.3, which="both")

    handles, labels = ax_t.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.99),
        frameon=False,
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"wrote {OUT}")
    print(f"  collapsed:  {len(collapsed)} epochs, train_loss {c_train[0]:.3f} → {c_train[-1]:.3f}")
    print(
        f"  resolution: {len(resolution)} epochs, train_loss {r_train[0]:.3f} → {r_train[-1]:.3f}"
    )


if __name__ == "__main__":
    main()
