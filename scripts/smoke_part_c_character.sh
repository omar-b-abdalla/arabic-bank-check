#!/usr/bin/env bash
# End-to-end Part-C character-level smoke. Trains the paper-aligned
# CRNN+CTC for 2 epochs on the 16-id smoke set at half-width on CPU.
# Mirrors smoke_part_c.sh's structure but exercises the third Part-C
# architecture (character-level + horizontal flip + paper image
# dimensions).

set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# Build the character vocab if it is missing — first-time runs need it.
if [[ ! -f data/manifests/legal_char_vocab.json ]]; then
    echo "[smoke] building character vocab"
    uv run python scripts/build_char_vocab.py
fi

uv run python scripts/train_legal.py \
    --config configs/recognition/legal_crnn_character_smoke.yaml

uv run python -m checks.recognition.legal.evaluate \
    --checkpoint runs/legal_crnn_character/smoke/best.pt \
    --manifest data/manifests/smoke.txt \
    --out runs/legal_crnn_character/smoke \
    --device cpu \
    --image-height 140 \
    --max-width 670 \
    --flip-horizontal \
    --batch-size 2

# Sanity: the eval JSON must contain a finite reconstructed_cer (a
# number, not None / null), and the checkpoint must reload via
# _detect_architecture as 'crnn_character'.
uv run python <<'PY'
import json
from pathlib import Path
import torch
from checks.recognition.legal.evaluate import _detect_architecture

report = json.loads(Path("runs/legal_crnn_character/smoke/eval_report.json").read_text())
cer = report["metrics"]["reconstructed_cer"]
assert isinstance(cer, (int, float)), f"reconstructed_cer not numeric: {cer!r}"
assert cer >= 0.0, f"reconstructed_cer is negative: {cer}"
arch = _detect_architecture(Path("runs/legal_crnn_character/smoke/best.pt"))
assert arch == "crnn_character", f"checkpoint architecture mismatch: {arch!r}"
print(f"smoke sanity OK (reconstructed_cer={cer:.4f}, architecture={arch})")
PY

echo "smoke_part_c_character OK"
