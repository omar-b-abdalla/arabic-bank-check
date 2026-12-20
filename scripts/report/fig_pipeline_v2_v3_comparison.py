#!/usr/bin/env python3
"""fig_pipeline_v2_v3_comparison.png — v2 vs v3 verifier story.

Two-panel side-by-side:
  Left  — grouped bars: v2 vs v3 verifier n_match per tier
          (val, val_mi, test, test_mi).
  Right — stacked TP/FP for the v3-only "wins" (entries where v3
          verifier matched but v2 did not), split by val and val_mi.
          TPs are solid green, FPs are red with diagonal hatching so
          the distinction reads at any size and in greyscale print.

The right panel only covers val and val_mi because GT labels for the
test tiers are not available locally (the test manifest is the hidden
test set).

Data on session/cloud-results:
  - runs/pipeline_v{2,3}/{val,val_mi,test,test_mi}/predictions.json
  - runs/courtesy_char/full/eval_val_gt/eval_report.json (val GT)
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "report" / "figures" / "fig_pipeline_v2_v3_comparison.png"

TIERS = ("val", "val_mi", "test", "test_mi")
TIER_LABELS = {"val": "val", "val_mi": "val + MI", "test": "test", "test_mi": "test + MI"}


def git_show_json(path: str) -> dict:
    raw = subprocess.check_output(["git", "show", f"session/cloud-results:{path}"], text=True)
    return json.loads(raw)


def text_to_int(s: str | None) -> int | None:
    if s is None:
        return None
    try:
        return int(round(float(s)))
    except (ValueError, TypeError):
        return None


def main() -> None:
    v2 = {t: git_show_json(f"runs/pipeline_v2/{t}/predictions.json") for t in TIERS}
    v3 = {t: git_show_json(f"runs/pipeline_v3/{t}/predictions.json") for t in TIERS}
    gt = git_show_json("runs/courtesy_char/full/eval_val_gt/eval_report.json")
    val_gt = {s["check_id"]: s["reference"] for s in gt["samples"]}

    n_match_v2 = [v2[t]["summary"]["n_match"] for t in TIERS]
    n_match_v3 = [v3[t]["summary"]["n_match"] for t in TIERS]

    tp_fp: dict[str, tuple[int, int]] = {}
    for t in ("val", "val_mi"):
        v2_idx = {e["check_id"]: e for e in v2[t]["predictions"]}
        v3_idx = {e["check_id"]: e for e in v3[t]["predictions"]}
        tp = fp = 0
        for cid, e3 in v3_idx.items():
            m3 = bool(e3.get("verification", {}).get("match"))
            m2 = bool(v2_idx[cid].get("verification", {}).get("match"))
            if not (m3 and not m2):
                continue
            gt_i = text_to_int(val_gt.get(cid))
            pred_i = text_to_int(e3.get("courtesy", {}).get("text"))
            if gt_i is None or pred_i is None:
                continue
            if gt_i == pred_i:
                tp += 1
            else:
                fp += 1
        tp_fp[t] = (tp, fp)

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.5, 4.0), width_ratios=[1.5, 1.0])

    x = list(range(len(TIERS)))
    w = 0.38
    bars_v2 = ax_l.bar(
        [i - w / 2 for i in x],
        n_match_v2,
        width=w,
        color="#888",
        edgecolor="black",
        linewidth=0.5,
        label="pipeline_v2",
    )
    bars_v3 = ax_l.bar(
        [i + w / 2 for i in x],
        n_match_v3,
        width=w,
        color="#4477aa",
        edgecolor="black",
        linewidth=0.5,
        label="pipeline_v3",
    )
    for bars in (bars_v2, bars_v3):
        for b in bars:
            h = b.get_height()
            ax_l.text(
                b.get_x() + b.get_width() / 2,
                h + max(n_match_v3 + n_match_v2) * 0.012,
                f"{int(h)}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax_l.set_xticks(x)
    ax_l.set_xticklabels([TIER_LABELS[t] for t in TIERS])
    ax_l.set_ylabel("verifier n_match")
    ax_l.set_title("Verifier matches per tier")
    ax_l.legend(loc="upper left", frameon=False, fontsize=9)
    ax_l.grid(True, axis="y", alpha=0.3)
    ax_l.set_axisbelow(True)

    tiers_r = ("val", "val_mi")
    xr = list(range(len(tiers_r)))
    tps = [tp_fp[t][0] for t in tiers_r]
    fps = [tp_fp[t][1] for t in tiers_r]
    ax_r.bar(
        xr,
        tps,
        color="#228833",
        edgecolor="black",
        linewidth=0.5,
        label="True positive",
    )
    ax_r.bar(
        xr,
        fps,
        bottom=tps,
        color="#cc3311",
        edgecolor="black",
        linewidth=0.5,
        hatch="///",
        label="False positive",
    )
    for i, (tp, fp) in enumerate(zip(tps, fps, strict=True)):
        if tp > 0:
            ax_r.text(i, tp / 2, f"{tp}", ha="center", va="center", fontsize=9, color="white")
        if fp > 0:
            ax_r.text(i, tp + fp / 2, f"{fp}", ha="center", va="center", fontsize=9, color="white")
    ax_r.set_xticks(xr)
    ax_r.set_xticklabels([TIER_LABELS[t] for t in tiers_r])
    ax_r.set_ylabel("v3-only wins")
    ax_r.set_title("Wins decomposed (val tiers only)")
    ax_r.legend(
        handles=[
            Patch(facecolor="#228833", edgecolor="black", label="True positive"),
            Patch(facecolor="#cc3311", edgecolor="black", hatch="///", label="False positive"),
        ],
        loc="upper left",
        frameon=False,
        fontsize=9,
    )
    ax_r.grid(True, axis="y", alpha=0.3)
    ax_r.set_axisbelow(True)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"wrote {OUT}")
    for t in TIERS:
        print(f"  {t:8} v2={v2[t]['summary']['n_match']:>4} v3={v3[t]['summary']['n_match']:>4}")
    for t in tiers_r:
        print(f"  TP/FP {t:8} tp={tp_fp[t][0]:>3} fp={tp_fp[t][1]:>3}")


if __name__ == "__main__":
    main()
