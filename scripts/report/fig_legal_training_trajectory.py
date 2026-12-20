#!/usr/bin/env python3
"""fig_legal_training_trajectory.png — transformer vs CRNN-character overlay.

Two stacked subplots: top = train_loss, bottom = val_loss. Each panel has two
lines: the legal transformer (red, STEP 4b in the cloud campaign, ends with
reconstructed_cer 0.739) and the legal CRNN-character (blue, STEP 4d, ends
with reconstructed_cer 0.177). The CRNN sub-token ablation (STEP 4c) is
omitted from this figure to keep the visual comparison clean; its metrics
appear in the §5.3 table.

Data source: runs/cloud_train.log on session/cloud-results. Each epoch line
is duplicated (tmux stdout+stderr capture); dedupe via dict-by-epoch.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "report" / "figures" / "fig_legal_training_trajectory.png"

EPOCH_RE = re.compile(r"INFO epoch=(\d+) train_loss=([\d.]+) val_loss=([\d.]+)")
STEP_RE = re.compile(r"\[campaign\].* :: STEP (\S+) ::")


def git_show(path: str) -> str:
    return subprocess.check_output(["git", "show", f"session/cloud-results:{path}"], text=True)


def parse_log(text: str, step: str) -> dict[int, tuple[float, float]]:
    rows: dict[int, tuple[float, float]] = {}
    in_section = False
    for line in text.splitlines():
        m_step = STEP_RE.search(line)
        if m_step:
            in_section = m_step.group(1) == step
            continue
        if not in_section:
            continue
        m = EPOCH_RE.search(line)
        if m:
            rows[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    return rows


def main() -> None:
    text = git_show("runs/cloud_train.log")
    transformer = parse_log(text, step="4b")
    crnn_char = parse_log(text, step="4d")

    if not transformer or not crnn_char:
        raise SystemExit(f"empty parse: transformer={len(transformer)} crnn_char={len(crnn_char)}")

    et = sorted(transformer)
    ec = sorted(crnn_char)
    t_train = [transformer[e][0] for e in et]
    t_val = [transformer[e][1] for e in et]
    c_train = [crnn_char[e][0] for e in ec]
    c_val = [crnn_char[e][1] for e in ec]

    fig, (ax_t, ax_v) = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)
    ax_t.plot(et, t_train, color="C3", linewidth=1.6, label="Transformer (sub-token)")
    ax_t.plot(ec, c_train, color="C0", linewidth=1.6, label="CRNN-character")
    ax_t.set_ylabel("train loss")
    ax_t.set_yscale("log")
    ax_t.grid(True, alpha=0.3, which="both")

    ax_v.plot(et, t_val, color="C3", linewidth=1.6)
    ax_v.plot(ec, c_val, color="C0", linewidth=1.6)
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
    print(
        f"  transformer: {len(transformer)} epochs, train_loss {t_train[0]:.3f} → {t_train[-1]:.3f}"
    )
    print(
        f"  crnn_char:   {len(crnn_char)} epochs, train_loss {c_train[0]:.3f} → {c_train[-1]:.3f}"
    )


if __name__ == "__main__":
    main()
