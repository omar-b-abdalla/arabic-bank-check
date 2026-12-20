#!/usr/bin/env bash
# End-to-end Part-C smoke run on the 16-id smoke set, CPU only.
# Trains the small transformer overlay and evaluates it via autoregressive
# greedy decode over GT-cropped legal patches.

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

uv run python scripts/train_legal.py --smoke

uv run python -m checks.recognition.legal.evaluate \
    --checkpoint runs/legal/smoke/best.pt \
    --manifest data/manifests/smoke.txt \
    --out runs/legal/smoke \
    --device cpu \
    --image-height 64 \
    --max-width 384 \
    --batch-size 2

echo "smoke_part_c OK"
