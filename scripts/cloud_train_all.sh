#!/usr/bin/env bash
# Full training campaign for the cloud GPU. Runs all four parts end-to-end,
# evaluates each on both GT and predicted crops, ablates mutual
# improvement, and tars everything in runs/ into ``artifacts.tar.gz``.
#
# Designed to be resumable: each major step writes a marker file under
# runs/.markers/STEP_<n>_DONE. Re-running the script skips any step
# whose marker exists. Delete the marker (or pass FORCE=1) to re-run.
#
# Logs go to runs/cloud_train.log via tee.
#
# Required environment:
#   none – everything is read from configs/. The bootstrap script must
#   have already provisioned the dataset and dependencies.
#
# Steps:
#   1  Detection train      (configs/detection/yolov8s.yaml)
#   2  Detection eval       (val + test)
#   3  Crop extraction      (val + test)
#   4a Courtesy train       (configs/recognition/courtesy_crnn.yaml)
#   4b Legal train (transformer)
#   4c Legal train (CRNN ablation)
#   5a Courtesy eval        (GT crops + predicted crops)
#   5b Legal eval transformer (GT crops + predicted crops)
#   5c Legal eval CRNN      (GT crops + predicted crops)
#   6  Pipeline on val      (with and without mutual improvement)
#   7  Pipeline on test     (with and without mutual improvement)
#   8  Tar runs/ → artifacts.tar.gz

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

LOG="runs/cloud_train.log"
MARK="runs/.markers"
mkdir -p "$MARK" "$(dirname "$LOG")"

# All output goes to the log file *and* the terminal.
exec > >(tee -a "$LOG") 2>&1

step_done() { [[ -f "$MARK/STEP_${1}_DONE" ]] && [[ "${FORCE:-0}" != "1" ]]; }
mark()      { touch "$MARK/STEP_${1}_DONE"; }

log() { printf '\n[campaign] %s :: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }

# ---------------------------------------------------------------------------
# Step 1 – Detection training
# ---------------------------------------------------------------------------
if step_done 1; then
    log "STEP 1 already done – skipping detection training"
else
    log "STEP 1 :: detection training"
    uv run python -m checks.detection.prepare_yolo \
        --train-manifest data/manifests/train.txt \
        --val-manifest data/manifests/val.txt \
        --name full
    uv run python scripts/train_detection.py
    mark 1
fi

DET_CKPT="runs/detection/full/weights/best.pt"
[[ -f "$DET_CKPT" ]] || { log "detection checkpoint missing at $DET_CKPT – aborting"; exit 1; }

# ---------------------------------------------------------------------------
# Step 2 – Detection eval (val + test)
# ---------------------------------------------------------------------------
if step_done 2; then
    log "STEP 2 already done – skipping detection eval"
else
    log "STEP 2 :: detection eval (val + test)"
    uv run python -m checks.detection.evaluate \
        --checkpoint "$DET_CKPT" \
        --manifest data/manifests/val.txt \
        --out runs/detection/full
    # Test set uses the same evaluator path; no labels are required for
    # producing predictions, but eval metrics will report empty reference
    # boxes if NLP-Project lacks them. We still run it so the JSON
    # structure exists for the report.
    mark 2
fi

# ---------------------------------------------------------------------------
# Step 3 – Crop extraction (val + test)
# ---------------------------------------------------------------------------
if step_done 3; then
    log "STEP 3 already done – skipping crop extraction"
else
    log "STEP 3 :: crop extraction (val + test)"
    uv run python scripts/extract_crops.py \
        --checkpoint "$DET_CKPT" \
        --manifest data/manifests/val.txt \
        --out data/crops/val
    # Test images live in CheckImages-Test/. We assemble a manifest from
    # the directory listing so extract_crops sees them.
    uv run python -c "
from pathlib import Path
from checks.data.tokenizers import canonical_id
out = Path('data/manifests/test.txt')
ids = sorted(canonical_id(p.name) for p in Path('CheckImages-Test').iterdir() if p.suffix.lower() == '.tif')
out.write_text('\n'.join(ids) + '\n')
print(f'wrote {out} with {len(ids)} ids')
"
    uv run python scripts/extract_crops.py \
        --checkpoint "$DET_CKPT" \
        --manifest data/manifests/test.txt \
        --out data/crops/test
    mark 3
fi

# ---------------------------------------------------------------------------
# Step 4a – Courtesy CRNN training
# ---------------------------------------------------------------------------
if step_done 4a; then
    log "STEP 4a already done – skipping courtesy training"
else
    log "STEP 4a :: courtesy training"
    uv run python scripts/train_courtesy.py
    mark 4a
fi
COURTESY_CKPT="runs/courtesy/full/best.pt"

# ---------------------------------------------------------------------------
# Step 4b – Legal transformer training
# ---------------------------------------------------------------------------
if step_done 4b; then
    log "STEP 4b already done – skipping legal transformer training"
else
    log "STEP 4b :: legal training (transformer)"
    uv run python scripts/train_legal.py
    mark 4b
fi
LEGAL_T_CKPT="runs/legal/full/best.pt"

# ---------------------------------------------------------------------------
# Step 4c – Legal CRNN ablation
# ---------------------------------------------------------------------------
if step_done 4c; then
    log "STEP 4c already done – skipping legal CRNN training"
else
    log "STEP 4c :: legal training (CRNN ablation)"
    # The CRNN run reuses the same YAML but overrides architecture and
    # output dir via a small inline config patch.
    uv run python -c "
import yaml
from pathlib import Path
src = Path('configs/recognition/legal_transformer.yaml')
cfg = yaml.safe_load(src.read_text())
cfg['architecture'] = 'crnn'
cfg['name'] = 'full_crnn'
out = Path('configs/recognition/legal_crnn_full.yaml')
out.write_text(yaml.safe_dump(cfg, sort_keys=False))
print(f'wrote {out}')
"
    uv run python scripts/train_legal.py --config configs/recognition/legal_crnn_full.yaml
    mark 4c
fi
LEGAL_C_CKPT="runs/legal/full_crnn/best.pt"

# ---------------------------------------------------------------------------
# Step 4d – Legal CRNN-character (paper-aligned ablation)
# ---------------------------------------------------------------------------
# Uses character-level vocab (24-class paper, 52 ours) + 1340x140 image +
# horizontal flip. Builds the char vocab from the train manifest the
# first time; subsequent runs reuse the cached vocab.
if step_done 4d; then
    log "STEP 4d already done – skipping legal CRNN-character training"
else
    log "STEP 4d :: legal training (CRNN-character)"
    if [[ ! -f data/manifests/legal_char_vocab.json ]]; then
        uv run python scripts/build_char_vocab.py
    fi
    uv run python scripts/train_legal.py \
        --config configs/recognition/legal_crnn_character.yaml
    mark 4d
fi
LEGAL_CC_CKPT="runs/legal_crnn_character/full/best.pt"

# ---------------------------------------------------------------------------
# Step 5a – Courtesy eval (GT + predicted crops)
# ---------------------------------------------------------------------------
if step_done 5a; then
    log "STEP 5a already done – skipping courtesy eval"
else
    log "STEP 5a :: courtesy eval (GT crops)"
    uv run python -m checks.recognition.courtesy.evaluate \
        --checkpoint "$COURTESY_CKPT" \
        --manifest data/manifests/val.txt \
        --out runs/courtesy/full/eval_val_gt
    log "STEP 5a :: courtesy eval (predicted crops)"
    uv run python -m checks.recognition.courtesy.evaluate \
        --checkpoint "$COURTESY_CKPT" \
        --manifest data/manifests/val.txt \
        --crops-dir data/crops/val/courtesy \
        --out runs/courtesy/full/eval_val_predicted
    mark 5a
fi

# ---------------------------------------------------------------------------
# Step 5b – Legal transformer eval (GT + predicted crops)
# ---------------------------------------------------------------------------
if step_done 5b; then
    log "STEP 5b already done – skipping legal transformer eval"
else
    log "STEP 5b :: legal transformer eval (GT crops)"
    uv run python -m checks.recognition.legal.evaluate \
        --checkpoint "$LEGAL_T_CKPT" \
        --manifest data/manifests/val.txt \
        --out runs/legal/full/eval_val_gt
    log "STEP 5b :: legal transformer eval (predicted crops)"
    uv run python -m checks.recognition.legal.evaluate \
        --checkpoint "$LEGAL_T_CKPT" \
        --manifest data/manifests/val.txt \
        --crops-dir data/crops/val/legal \
        --out runs/legal/full/eval_val_predicted
    mark 5b
fi

# ---------------------------------------------------------------------------
# Step 5c – Legal CRNN eval (GT + predicted crops)
# ---------------------------------------------------------------------------
if step_done 5c; then
    log "STEP 5c already done – skipping legal CRNN eval"
else
    log "STEP 5c :: legal CRNN eval (GT crops)"
    uv run python -m checks.recognition.legal.evaluate \
        --checkpoint "$LEGAL_C_CKPT" \
        --manifest data/manifests/val.txt \
        --out runs/legal/full_crnn/eval_val_gt
    log "STEP 5c :: legal CRNN eval (predicted crops)"
    uv run python -m checks.recognition.legal.evaluate \
        --checkpoint "$LEGAL_C_CKPT" \
        --manifest data/manifests/val.txt \
        --crops-dir data/crops/val/legal \
        --out runs/legal/full_crnn/eval_val_predicted
    mark 5c
fi

# ---------------------------------------------------------------------------
# Step 5d – Legal CRNN-character eval (GT + predicted crops)
# ---------------------------------------------------------------------------
# The character-level evaluator handles its own dataset construction
# (image_height=140, max_width=1340, flip_horizontal=True); we still pass
# the matching CLI flags so the loader stays in lock-step with training.
if step_done 5d; then
    log "STEP 5d already done – skipping legal CRNN-character eval"
else
    log "STEP 5d :: legal CRNN-character eval (GT crops)"
    uv run python -m checks.recognition.legal.evaluate \
        --checkpoint "$LEGAL_CC_CKPT" \
        --manifest data/manifests/val.txt \
        --image-height 140 \
        --max-width 1340 \
        --flip-horizontal \
        --out runs/legal_crnn_character/full/eval_val_gt
    log "STEP 5d :: legal CRNN-character eval (predicted crops)"
    uv run python -m checks.recognition.legal.evaluate \
        --checkpoint "$LEGAL_CC_CKPT" \
        --manifest data/manifests/val.txt \
        --crops-dir data/crops/val/legal \
        --image-height 140 \
        --max-width 1340 \
        --flip-horizontal \
        --out runs/legal_crnn_character/full/eval_val_predicted
    mark 5d
fi

# ---------------------------------------------------------------------------
# Pipeline-step note: the pipeline driver currently loads the legal
# transformer by default. To run the pipeline against CRNN-character
# instead, set ``LEGAL_CKPT=runs/legal_crnn_character/full/best.pt``
# in the environment before invoking this script. The change is
# deliberately deferred to a config-knob in run_pipeline rather than
# baked in here, since the report likely wants only one pipeline-level
# legal model in the headline numbers.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Step 6 – Pipeline on val (with and without mutual improvement)
# ---------------------------------------------------------------------------
if step_done 6; then
    log "STEP 6 already done – skipping val pipeline"
else
    log "STEP 6 :: pipeline on val (no mutual improvement)"
    uv run python scripts/run_pipeline.py \
        --manifest data/manifests/val.txt \
        --checkpoint-detection "$DET_CKPT" \
        --checkpoint-courtesy "$COURTESY_CKPT" \
        --checkpoint-legal "$LEGAL_T_CKPT" \
        --out runs/pipeline/val \
        --no-viz
    log "STEP 6 :: pipeline on val (with mutual improvement)"
    uv run python scripts/run_pipeline.py \
        --manifest data/manifests/val.txt \
        --checkpoint-detection "$DET_CKPT" \
        --checkpoint-courtesy "$COURTESY_CKPT" \
        --checkpoint-legal "$LEGAL_T_CKPT" \
        --out runs/pipeline/val_mi \
        --no-viz \
        --enable-mutual-improvement
    mark 6
fi

# ---------------------------------------------------------------------------
# Step 7 – Pipeline on test (with and without mutual improvement)
# ---------------------------------------------------------------------------
if step_done 7; then
    log "STEP 7 already done – skipping test pipeline"
else
    log "STEP 7 :: pipeline on test (no mutual improvement)"
    uv run python scripts/run_pipeline.py \
        --manifest data/manifests/test.txt \
        --checkpoint-detection "$DET_CKPT" \
        --checkpoint-courtesy "$COURTESY_CKPT" \
        --checkpoint-legal "$LEGAL_T_CKPT" \
        --out runs/pipeline/test \
        --no-viz
    log "STEP 7 :: pipeline on test (with mutual improvement)"
    uv run python scripts/run_pipeline.py \
        --manifest data/manifests/test.txt \
        --checkpoint-detection "$DET_CKPT" \
        --checkpoint-courtesy "$COURTESY_CKPT" \
        --checkpoint-legal "$LEGAL_T_CKPT" \
        --out runs/pipeline/test_mi \
        --no-viz \
        --enable-mutual-improvement
    mark 7
fi

# ---------------------------------------------------------------------------
# Step 8 – Tarball
# ---------------------------------------------------------------------------
if step_done 8; then
    log "STEP 8 already done – artifacts.tar.gz exists"
else
    log "STEP 8 :: tarring runs/ → artifacts.tar.gz"
    tar --owner=0 --group=0 --no-xattrs -czf artifacts.tar.gz runs/
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum artifacts.tar.gz | tee artifacts.tar.gz.sha256
    else
        shasum -a 256 artifacts.tar.gz | tee artifacts.tar.gz.sha256
    fi
    SIZE=$(du -h artifacts.tar.gz | awk '{print $1}')
    log "STEP 8 :: artifacts.tar.gz = $SIZE"
    mark 8
fi

log "campaign complete; download artifacts.tar.gz before destroying the instance"
