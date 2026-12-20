#!/usr/bin/env bash
# fig_detection_confusion_matrix.png — YOLO normalized confusion matrix.
#
# Source: Ultralytics-generated PNG on session/cloud-results. Verbatim
# copy; the normalized variant is preferred over the raw counts so the
# per-class detection-quality story reads cleanly regardless of class
# imbalance.
set -euo pipefail
cd "$(dirname "$0")/../.."

SRC="session/cloud-results:runs/detection/full/confusion_matrix_normalized.png"
OUT="report/figures/fig_detection_confusion_matrix.png"

git show "$SRC" > "$OUT"
echo "wrote $OUT ($(stat -f%z "$OUT") bytes)"
