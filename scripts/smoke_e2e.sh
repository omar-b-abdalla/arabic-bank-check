#!/usr/bin/env bash
# End-to-end Part-D smoke. Runs the full pipeline (detection → courtesy →
# legal → verification) on the 16-id smoke set using the Session 2-4
# smoke checkpoints. Quality is irrelevant; structural correctness of
# predictions.json is what we're locking down.

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

uv run python scripts/run_pipeline.py \
    --manifest data/manifests/smoke.txt \
    --checkpoint-detection runs/detection/smoke/weights/best.pt \
    --checkpoint-courtesy runs/courtesy/smoke/best.pt \
    --checkpoint-legal runs/legal/smoke/best.pt \
    --out runs/pipeline/smoke \
    --device cpu \
    --detection-imgsz 320

# Sanity: predictions.json must contain exactly 16 entries.
N=$(uv run python -c "
import json, sys
data = json.load(open('runs/pipeline/smoke/predictions.json', encoding='utf-8'))
print(len(data['predictions']))
")
echo "predictions.json contains $N entries"
[[ "$N" -eq 16 ]] || { echo "ERROR: expected 16 entries"; exit 1; }

echo "smoke_e2e OK"
