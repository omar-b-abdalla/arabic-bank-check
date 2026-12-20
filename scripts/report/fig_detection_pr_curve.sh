#!/usr/bin/env bash
# fig_detection_pr_curve.png — YOLO precision-recall curve.
#
# Source: Ultralytics-generated PNG on session/cloud-results.
# We copy verbatim rather than re-rendering; the Ultralytics plot
# already has per-class + overall PR curves with clean styling.
set -euo pipefail
cd "$(dirname "$0")/../.."

SRC="session/cloud-results:runs/detection/full/BoxPR_curve.png"
OUT="report/figures/fig_detection_pr_curve.png"

git show "$SRC" > "$OUT"
echo "wrote $OUT ($(stat -f%z "$OUT") bytes)"
