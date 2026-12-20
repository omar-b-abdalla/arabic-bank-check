#!/usr/bin/env python3
"""fig_courtesy_crnn_char_arch.png — courtesy CRNN-character architecture.

Mirrors the docstring shape derivation in
src/checks/recognition/courtesy/model_crnn_character.py. Vertical
flow: 1×140×W input → 6 CNN stages (Conv-BN-ReLU + MaxPool) → final
height-compressing conv → reshape to (T,B,C) → BiLSTM → linear
classifier → (T,B,15) for CTC.

Annotations on the right of each arrow show the tensor shape after
the operation. Width W enters as a symbolic dimension; the model
trains at max_width=768 so T ≈ 191 in practice.

No external data; coordinates hand-laid in an 11x14 logical grid.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "report" / "figures" / "fig_courtesy_crnn_char_arch.png"

BOX_EDGE = "#3a3a3a"
BOX_FILL_CNN = "#eef2f7"
BOX_FILL_RESHAPE = "#f4f4f4"
BOX_FILL_RNN = "#f6f0e6"
BOX_FILL_CLASSIFIER = "#eef5ec"
BOX_FILL_INPUT = "#e8f0fa"
BOX_FILL_OUTPUT = "#e8f5e9"
ARROW = "#3a3a3a"
SHAPE_COLOR = "#444"


def box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fill: str = BOX_FILL_CNN,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=fill,
            edgecolor=BOX_EDGE,
            linewidth=1.0,
        )
    )
    ax.text(x, y, text, fontsize=8.5, ha="center", va="center", linespacing=1.25)


def arrow_with_shape(ax, x: float, y1: float, y2: float, shape: str) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x, y1),
            (x, y2),
            arrowstyle="-|>",
            mutation_scale=11,
            color=ARROW,
            linewidth=1.0,
        )
    )
    ax.text(
        x + 0.35,
        (y1 + y2) / 2,
        shape,
        fontsize=7.5,
        ha="left",
        va="center",
        color=SHAPE_COLOR,
        family="monospace",
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(5.5, 10.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(-2.6, 14.5)
    ax.set_aspect("equal")
    ax.axis("off")

    cx = 4.0
    w = 5.6

    box(ax, cx, 14.0, w, 0.7, "Input image  (1 channel, H=140, width W)", fill=BOX_FILL_INPUT)
    arrow_with_shape(ax, cx, 13.6, 12.95, "(1, 140, W)")

    stages = [
        ("Conv 1→64,  BN, ReLU\nMaxPool 2×2", "(64,  70,  W/2)"),
        ("Conv 64→128, BN, ReLU\nMaxPool 2×2", "(128, 35,  W/4)"),
        ("Conv 128→256, BN, ReLU\nMaxPool 2×1", "(256, 17,  W/4)"),
        ("Conv 256→256, BN, ReLU\nMaxPool 2×1", "(256,  8,  W/4)"),
        ("Conv 256→512, BN, ReLU\nMaxPool 2×1", "(512,  4,  W/4)"),
        ("Conv 512→512, BN, ReLU\nMaxPool 2×1", "(512,  2,  W/4)"),
    ]
    y = 12.45
    h_stage = 1.0
    for label, shape in stages:
        box(ax, cx, y, w, h_stage, label, fill=BOX_FILL_CNN)
        arrow_with_shape(ax, cx, y - h_stage / 2, y - h_stage - 0.30, shape)
        y -= h_stage + 0.60

    box(ax, cx, y, w, 0.85, "Conv 512→512  (kernel 2×2, no pad)", fill=BOX_FILL_CNN)
    arrow_with_shape(ax, cx, y - 0.42, y - 1.05, "(512, 1, W/4−1)")
    y -= 1.55

    box(ax, cx, y, w, 0.75, "Squeeze height + permute", fill=BOX_FILL_RESHAPE)
    arrow_with_shape(ax, cx, y - 0.37, y - 1.05, "(T, B, 512)")
    y -= 1.55

    box(ax, cx, y, w, 0.9, "BiLSTM  (2 layers, hidden 256)", fill=BOX_FILL_RNN)
    arrow_with_shape(ax, cx, y - 0.45, y - 1.15, "(T, B, 512)")
    y -= 1.65

    box(
        ax,
        cx,
        y,
        w,
        0.9,
        "Linear classifier\n(512 → 14 vocab + CTC blank = 15)",
        fill=BOX_FILL_CLASSIFIER,
    )
    ax.text(
        cx + w / 2 + 0.35,
        y,
        "(T, B, 15)",
        fontsize=7.5,
        ha="left",
        va="center",
        color=SHAPE_COLOR,
        family="monospace",
    )

    ax.text(
        cx + w / 2 + 1.1,
        1.0,
        "T = W/4 − 1\n14 vocab classes:\n  0–9, '.', '/',\n  <pad>, <unk>",
        fontsize=7,
        ha="left",
        va="bottom",
        color="#555",
        linespacing=1.3,
        style="italic",
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
