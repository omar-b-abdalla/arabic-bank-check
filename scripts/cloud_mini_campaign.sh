#!/usr/bin/env bash
# Mini cloud campaign: train courtesy CRNN-character and re-run the
# pipeline against it + legal_crnn_character. Assumes the original
# campaign artefacts have already been re-uploaded so detection,
# legal-char, and the predicted crop directories exist on disk.
#
# Resumable: each step writes a marker under runs/.markers/MINI_STEP_<n>_DONE.
# Re-running skips done steps. Delete the marker (or pass FORCE=1) to
# re-run a single step.
#
# Logs to runs/cloud_mini.log via tee.
#
# Required pre-existing inputs (script aborts loudly if any are missing):
#   runs/detection/full/weights/best.pt       (from original campaign)
#   runs/legal_crnn_character/full/best.pt    (from original campaign)
#   data/crops/val/courtesy/                  (predicted crops, from original Step 3)
#   data/crops/val/legal/                     (predicted crops, from original Step 3)
#   data/manifests/val.txt
#   data/manifests/test.txt
#   data/manifests/courtesy_char_vocab.json   (auto-fitted by train_courtesy.py
#                                              on first run if missing)
#
# Mini-steps:
#   1  Train courtesy CRNN-character    (configs/recognition/courtesy_crnn_character.yaml)
#   2  Eval courtesy on val GT crops    → runs/courtesy_char/full/eval_val_gt
#   3  Eval courtesy on val pred crops  → runs/courtesy_char/full/eval_val_predicted
#   4  Pipeline val (no mutual improvement)  → runs/pipeline_v2/val
#   5  Pipeline val_mi                       → runs/pipeline_v2/val_mi
#   6  Pipeline test (no mutual improvement) → runs/pipeline_v2/test
#   7  Pipeline test_mi                      → runs/pipeline_v2/test_mi
#   8  Tar runs/courtesy_char + runs/pipeline_v2 → artifacts_v2.tar.gz + sha256

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

LOG="runs/cloud_mini.log"
MARK="runs/.markers"
mkdir -p "$MARK" "$(dirname "$LOG")"

exec > >(tee -a "$LOG") 2>&1

step_done() { [[ -f "$MARK/MINI_STEP_${1}_DONE" ]] && [[ "${FORCE:-0}" != "1" ]]; }
mark()      { touch "$MARK/MINI_STEP_${1}_DONE"; }
log()       { printf '\n[mini] %s :: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }

require_path() {
    if [[ ! -e "$1" ]]; then
        log "FATAL: required input missing: $1 ($2)"
        exit 1
    fi
}

DET_CKPT="runs/detection/full/weights/best.pt"
LEGAL_CHAR_CKPT="runs/legal_crnn_character/full/best.pt"
COURTESY_CHAR_CKPT="runs/courtesy_char/full/best.pt"

# ---------------------------------------------------------------------------
# Pre-flight: anything not produced by this script must already exist.
# ---------------------------------------------------------------------------
require_path "$DET_CKPT"                       "from original campaign artefacts.tar.gz"
require_path "$LEGAL_CHAR_CKPT"                "from original campaign artefacts.tar.gz"
require_path "data/crops/val/courtesy"         "predicted crops; rerun extract_crops if missing"
require_path "data/crops/val/legal"            "predicted crops; rerun extract_crops if missing"
require_path "data/manifests/val.txt"          "Session 1 manifest"
require_path "data/manifests/test.txt"         "Session 1 manifest"
require_path "configs/recognition/courtesy_crnn_character.yaml" "from session/courtesy-character-port"

# ---------------------------------------------------------------------------
# Step 1 – Train courtesy CRNN-character
# ---------------------------------------------------------------------------
if step_done 1; then
    log "MINI_STEP 1 already done – skipping courtesy CRNN-character training"
else
    log "MINI_STEP 1 :: courtesy CRNN-character training"
    uv run python scripts/train_courtesy.py \
        --config configs/recognition/courtesy_crnn_character.yaml
    mark 1
fi
require_path "$COURTESY_CHAR_CKPT" "produced by MINI_STEP 1; check training output"

# ---------------------------------------------------------------------------
# Step 2 – Eval courtesy on val GT crops
# ---------------------------------------------------------------------------
if step_done 2; then
    log "MINI_STEP 2 already done – skipping courtesy GT eval"
else
    log "MINI_STEP 2 :: courtesy eval (val GT crops)"
    uv run python -m checks.recognition.courtesy.evaluate \
        --checkpoint "$COURTESY_CHAR_CKPT" \
        --manifest data/manifests/val.txt \
        --out runs/courtesy_char/full/eval_val_gt
    mark 2
fi

# ---------------------------------------------------------------------------
# Step 3 – Eval courtesy on val predicted crops
# ---------------------------------------------------------------------------
if step_done 3; then
    log "MINI_STEP 3 already done – skipping courtesy predicted-crops eval"
else
    log "MINI_STEP 3 :: courtesy eval (val predicted crops)"
    uv run python -m checks.recognition.courtesy.evaluate \
        --checkpoint "$COURTESY_CHAR_CKPT" \
        --manifest data/manifests/val.txt \
        --crops-dir data/crops/val/courtesy \
        --out runs/courtesy_char/full/eval_val_predicted
    mark 3
fi

# ---------------------------------------------------------------------------
# Steps 4-7 – Pipeline runs (val ± MI, test ± MI) under runs/pipeline_v2/
# ---------------------------------------------------------------------------
# All four invocations use the new courtesy CRNN-character checkpoint and
# the legal CRNN-character checkpoint. run_pipeline.py auto-detects each
# architecture from the saved payload via the unified loaders, so no extra
# flags beyond the original cloud_train_all.sh shape are needed.

if step_done 4; then
    log "MINI_STEP 4 already done – skipping pipeline val (no MI)"
else
    log "MINI_STEP 4 :: pipeline val (no mutual improvement)"
    uv run python scripts/run_pipeline.py \
        --manifest data/manifests/val.txt \
        --checkpoint-detection "$DET_CKPT" \
        --checkpoint-courtesy "$COURTESY_CHAR_CKPT" \
        --checkpoint-legal "$LEGAL_CHAR_CKPT" \
        --out runs/pipeline_v2/val \
        --no-viz
    mark 4
fi

if step_done 5; then
    log "MINI_STEP 5 already done – skipping pipeline val_mi"
else
    log "MINI_STEP 5 :: pipeline val (with mutual improvement)"
    uv run python scripts/run_pipeline.py \
        --manifest data/manifests/val.txt \
        --checkpoint-detection "$DET_CKPT" \
        --checkpoint-courtesy "$COURTESY_CHAR_CKPT" \
        --checkpoint-legal "$LEGAL_CHAR_CKPT" \
        --out runs/pipeline_v2/val_mi \
        --no-viz \
        --enable-mutual-improvement
    mark 5
fi

if step_done 6; then
    log "MINI_STEP 6 already done – skipping pipeline test (no MI)"
else
    log "MINI_STEP 6 :: pipeline test (no mutual improvement)"
    uv run python scripts/run_pipeline.py \
        --manifest data/manifests/test.txt \
        --checkpoint-detection "$DET_CKPT" \
        --checkpoint-courtesy "$COURTESY_CHAR_CKPT" \
        --checkpoint-legal "$LEGAL_CHAR_CKPT" \
        --out runs/pipeline_v2/test \
        --no-viz
    mark 6
fi

if step_done 7; then
    log "MINI_STEP 7 already done – skipping pipeline test_mi"
else
    log "MINI_STEP 7 :: pipeline test (with mutual improvement)"
    uv run python scripts/run_pipeline.py \
        --manifest data/manifests/test.txt \
        --checkpoint-detection "$DET_CKPT" \
        --checkpoint-courtesy "$COURTESY_CHAR_CKPT" \
        --checkpoint-legal "$LEGAL_CHAR_CKPT" \
        --out runs/pipeline_v2/test_mi \
        --no-viz \
        --enable-mutual-improvement
    mark 7
fi

# ---------------------------------------------------------------------------
# Step 8 – Tarball (just the v2 outputs + markers; not detection/legal_char)
# ---------------------------------------------------------------------------
if step_done 8; then
    log "MINI_STEP 8 already done – artifacts_v2.tar.gz exists"
else
    log "MINI_STEP 8 :: tarring v2 outputs → artifacts_v2.tar.gz"
    # Collect MINI marker filenames explicitly so the wildcard expands in
    # the shell, not inside tar.
    MARKERS=("$MARK"/MINI_STEP_*_DONE)
    tar --owner=0 --group=0 --no-xattrs -czf artifacts_v2.tar.gz \
        runs/courtesy_char/ \
        runs/pipeline_v2/ \
        "${MARKERS[@]}"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum artifacts_v2.tar.gz | tee artifacts_v2.tar.gz.sha256
    else
        shasum -a 256 artifacts_v2.tar.gz | tee artifacts_v2.tar.gz.sha256
    fi
    SIZE=$(du -h artifacts_v2.tar.gz | awk '{print $1}')
    log "MINI_STEP 8 :: artifacts_v2.tar.gz = $SIZE"
    mark 8
fi

log "mini-campaign complete; download artifacts_v2.tar.gz before destroying the instance"
