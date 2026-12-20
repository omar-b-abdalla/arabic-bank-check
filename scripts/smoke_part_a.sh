#!/usr/bin/env bash
# End-to-end Part-A smoke run on the 16-id smoke set, CPU only.
# Runs train → evaluate → extract_crops. Exits non-zero on any failure.
#
# Expected wall time on a laptop CPU: under 5 minutes.

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

uv run python scripts/train_detection.py --smoke

uv run python -m checks.detection.evaluate \
    --checkpoint runs/detection/smoke/weights/best.pt \
    --manifest data/manifests/smoke.txt \
    --out runs/detection/smoke \
    --imgsz 320 \
    --device cpu

uv run python scripts/extract_crops.py \
    --checkpoint runs/detection/smoke/weights/best.pt \
    --manifest data/manifests/smoke.txt \
    --out data/crops/smoke \
    --imgsz 320 \
    --device cpu

echo "smoke_part_a OK"
