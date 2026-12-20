#!/usr/bin/env python3
"""fig_pipeline_diagram.png — end-to-end system overview.

Flow: input check image → detection (YOLOv8s, Part A) →
courtesy crop / legal crop → courtesy CRNN-character (Part B) and
legal CRNN-character (Part C) with fuzzy phrase reconstruction →
words_to_int (Part D) → verifier (Part D). The mutual-improvement
loop is drawn as a dashed loopback to signal "experimental, disabled
by default" — its analysis lives in §6.4.

No external data dependencies; coordinates are hand-laid in a 12x12
logical grid.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "report" / "figures" / "fig_pipeline_diagram.png"

BOX_EDGE = "#3a3a3a"
BOX_FILL = "#f4f4f4"
BOX_FILL_INPUT = "#e8f0fa"
BOX_FILL_OUTPUT = "#e8f5e9"
ARROW = "#3a3a3a"
PART_COLOR = "#777"
MI_COLOR = "#888"


def box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    part: str = "",
    fill: str = BOX_FILL,
    part_pos: str = "tl",
) -> None:
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fill,
        edgecolor=BOX_EDGE,
        linewidth=1.1,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, fontsize=9, ha="center", va="center", linespacing=1.25)
    if part:
        if part_pos == "tr":
            ax.text(
                x + w / 2 - 0.12,
                y + h / 2 + 0.15,
                part,
                fontsize=7.5,
                ha="right",
                va="bottom",
                color=PART_COLOR,
                style="italic",
            )
        else:
            ax.text(
                x - w / 2 + 0.12,
                y + h / 2 + 0.15,
                part,
                fontsize=7.5,
                ha="left",
                va="bottom",
                color=PART_COLOR,
                style="italic",
            )


def arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str = "",
    color: str = ARROW,
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=11,
        color=color,
        linewidth=1.0,
    )
    ax.add_patch(arr)
    if label:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(
            mx,
            my,
            label,
            fontsize=7.5,
            ha="center",
            va="center",
            color="#333",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        )


def main() -> None:
    fig, ax = plt.subplots(figsize=(7.0, 7.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 12)
    ax.set_aspect("equal")
    ax.axis("off")

    box(ax, 6, 11.0, 3.6, 0.8, "Arabic bank check image", fill=BOX_FILL_INPUT)
    arrow(ax, 6, 10.55, 6, 9.95)

    box(ax, 6, 9.4, 3.6, 0.8, "YOLOv8s detector", part="Part A")
    arrow(ax, 4.6, 8.95, 3.5, 8.3, label="legal bbox")
    arrow(ax, 7.4, 8.95, 8.5, 8.3, label="courtesy bbox")

    box(ax, 3.0, 7.85, 2.6, 0.65, "Legal crop", fill="#fafafa")
    box(ax, 9.0, 7.85, 2.6, 0.65, "Courtesy crop", fill="#fafafa")
    arrow(ax, 3.0, 7.50, 3.0, 6.85)
    arrow(ax, 9.0, 7.50, 9.0, 6.85)

    box(ax, 3.0, 6.20, 2.9, 1.0, "Legal CRNN-character\n(CTC greedy decode)", part="Part C")
    box(ax, 9.0, 6.20, 2.9, 1.0, "Courtesy CRNN-character\n(CTC greedy decode)", part="Part B")

    arrow(ax, 3.0, 5.65, 3.0, 4.95, label="raw chars")
    arrow(ax, 9.0, 5.65, 9.0, 1.95, label="digit string")

    box(ax, 3.0, 4.50, 2.9, 0.7, "Fuzzy phrase reconstruction", part="Part D", part_pos="tr")
    arrow(ax, 3.0, 4.10, 3.0, 3.40, label="canonical tokens")

    box(ax, 3.0, 3.05, 2.9, 0.7, "words_to_int parser", part="Part D", part_pos="tr")
    arrow(ax, 3.0, 2.65, 3.0, 1.95, label="legal value")

    box(
        ax,
        6.0,
        1.45,
        5.0,
        0.9,
        "Verifier  (match / mismatch)",
        part="Part D",
        fill=BOX_FILL_OUTPUT,
        part_pos="tr",
    )

    mi_x_right = 11.6
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MplPath

    verts = [
        (8.5, 1.45),
        (mi_x_right, 1.45),
        (mi_x_right, 6.20),
        (10.55, 6.20),
    ]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO]
    ax.add_patch(
        PathPatch(
            MplPath(verts, codes),
            fill=False,
            edgecolor=MI_COLOR,
            linewidth=1.0,
            linestyle=(0, (4, 2)),
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (10.75, 6.20),
            (10.45, 6.20),
            arrowstyle="-|>",
            mutation_scale=11,
            color=MI_COLOR,
            linewidth=1.0,
        )
    )
    ax.text(
        mi_x_right + 0.05,
        3.83,
        "mutual\nimprovement\n(disabled —\nsee §6.4)",
        fontsize=7,
        ha="left",
        va="center",
        color=MI_COLOR,
        style="italic",
        linespacing=1.2,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
