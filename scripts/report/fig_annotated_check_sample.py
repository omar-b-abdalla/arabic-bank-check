#!/usr/bin/env python3
"""fig_annotated_check_sample.png — representative check + detector overlay.

A single Arabic bank check from CheckImages/ with the YOLOv8s detector's
predicted bounding boxes overlaid and labelled. Demonstrates the input
domain for §2 (Dataset).

Check chosen: ac00013 — clean handwriting, both fields present and
detected with high confidence (legal 0.857, courtesy 0.846), and the
amount is a round 3000 SAR so anyone glancing at the figure can read
the courtesy numerals. This is the same check used as the canonical
example throughout earlier analyses, which keeps cross-figure
continuity for a reader paging through the report.

Bbox source: session/cloud-results:runs/pipeline_v2/val/predictions.json
(the YOLOv8s checkpoint shipped with the Part A cloud campaign).

Image source: CheckImages/ac00013.tif (gitignored licensed data —
present locally only; the figure script will fail with a clear
filesystem error if run outside the licensed environment).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "report" / "figures" / "fig_annotated_check_sample.png"

CHECK_ID = "ac00013"
IMG_PATH = REPO / "CheckImages" / f"{CHECK_ID}.tif"

CLASS_COLOR = {
    "legal_amount": "#1f77b4",
    "courtesy_amount": "#ff7f0e",
}
CLASS_LABEL = {
    "legal_amount": "legal amount",
    "courtesy_amount": "courtesy amount",
}


def git_show_json(path: str) -> dict:
    raw = subprocess.check_output(["git", "show", f"session/cloud-results:{path}"], text=True)
    return json.loads(raw)


def main() -> None:
    if not IMG_PATH.exists():
        raise SystemExit(f"missing {IMG_PATH} — licensed CheckImages/ not present in this checkout")

    preds = git_show_json("runs/pipeline_v2/val/predictions.json")
    entry = next(e for e in preds["predictions"] if e["check_id"] == CHECK_ID)
    bboxes = entry["detection"]["bboxes"]

    img = Image.open(IMG_PATH)
    arr = img.convert("RGB")
    w, h = arr.size

    fig, ax = plt.subplots(figsize=(7.0, 7.0 * h / w))
    ax.imshow(arr, cmap="gray")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")

    for b in bboxes:
        x1, y1, x2, y2 = b["xyxy"]
        cls = b["class_name"]
        color = CLASS_COLOR.get(cls, "#888")
        label = CLASS_LABEL.get(cls, cls)
        rect = Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2.0,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            x1,
            y1 - 8,
            f"{label}  (conf {b['confidence']:.2f})",
            fontsize=9,
            color="white",
            ha="left",
            va="bottom",
            bbox={"facecolor": color, "edgecolor": "none", "pad": 2},
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", pad_inches=0.05)
    print(f"wrote {OUT}")
    print(f"  check_id={CHECK_ID}  image={w}x{h}")
    for b in bboxes:
        print(
            f"    {b['class_name']:>16}  xyxy=[{b['xyxy'][0]:.0f},{b['xyxy'][1]:.0f},"
            f"{b['xyxy'][2]:.0f},{b['xyxy'][3]:.0f}]  conf={b['confidence']:.3f}"
        )


if __name__ == "__main__":
    main()
