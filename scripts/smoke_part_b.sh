#!/usr/bin/env bash
# End-to-end Part-B smoke run on the 16-id smoke set, CPU only.
# Trains the CRNN and evaluates it on GT-cropped courtesy patches.

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

uv run python scripts/train_courtesy.py --smoke

uv run python -m checks.recognition.courtesy.evaluate \
    --checkpoint runs/courtesy/smoke/best.pt \
    --manifest data/manifests/smoke.txt \
    --out runs/courtesy/smoke \
    --device cpu

echo "smoke_part_b OK"
