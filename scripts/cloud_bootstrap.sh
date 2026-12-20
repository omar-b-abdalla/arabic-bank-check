#!/usr/bin/env bash
# Bootstrap a fresh vast.ai instance for the training campaign.
#
# Required environment variables:
#   DATASET_URL          – HTTP(S) URL of the dataset.tar.gz (private share).
#   DATASET_SHA256       – the sha256 we expect (from dataset.tar.gz.sha256).
#
# Optional:
#   SKIP_SMOKES=1        – skip the smoke-script sanity check.
#   SKIP_DATASET=1       – skip download/extract (already provisioned).
#
# What this does, in order:
#   1. Install uv and run ``uv sync --frozen --extra dev``.
#   2. Download $DATASET_URL → /workspace/checks/dataset.tar.gz.
#   3. Verify sha256 matches $DATASET_SHA256 (mandatory).
#   4. Extract to /workspace/checks/ (CheckImages/, CheckImages-Test/, NLP-Project/).
#   5. Run scripts/check_dataset.py and exit non-zero on missing folders.
#   6. Run all four smoke scripts as a final cloud-vs-local parity check
#      (~10 minutes on a 4090, ~$0.10 in compute). Skip with SKIP_SMOKES=1.
#
# Designed to be safe to re-run: every step is idempotent, the sha256
# check guards against partial downloads, and ``uv sync --frozen`` is a
# no-op if the venv is up to date.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

log() { printf '[bootstrap] %s\n' "$*"; }
fail() { printf '[bootstrap] ERROR: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# Step 1: uv + dependencies
# ---------------------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
    log "installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
log "uv version: $(uv --version)"

log "syncing locked dependencies"
uv sync --frozen --extra dev

# ---------------------------------------------------------------------------
# Step 2-4: dataset
# ---------------------------------------------------------------------------
if [[ "${SKIP_DATASET:-0}" != "1" ]]; then
    : "${DATASET_URL:?DATASET_URL is required}"
    : "${DATASET_SHA256:?DATASET_SHA256 is required (from dataset.tar.gz.sha256)}"

    if [[ ! -f dataset.tar.gz ]]; then
        log "downloading dataset (this may take a few minutes)"
        curl --fail --location --show-error --silent --output dataset.tar.gz "$DATASET_URL"
    else
        log "dataset.tar.gz already present – skipping download"
    fi

    log "verifying sha256"
    if command -v sha256sum >/dev/null 2>&1; then
        ACTUAL=$(sha256sum dataset.tar.gz | awk '{print $1}')
    else
        ACTUAL=$(shasum -a 256 dataset.tar.gz | awk '{print $1}')
    fi
    if [[ "$ACTUAL" != "$DATASET_SHA256" ]]; then
        fail "sha256 mismatch (expected $DATASET_SHA256, got $ACTUAL)"
    fi
    log "sha256 OK"

    if [[ ! -d CheckImages ]] || [[ ! -d CheckImages-Test ]] || [[ ! -d NLP-Project ]]; then
        log "extracting dataset"
        tar -xzf dataset.tar.gz
    else
        log "CheckImages/, CheckImages-Test/, NLP-Project/ already extracted"
    fi
fi

# ---------------------------------------------------------------------------
# Step 5: dataset health check
# ---------------------------------------------------------------------------
log "running scripts/check_dataset.py"
uv run python scripts/check_dataset.py

# ---------------------------------------------------------------------------
# Step 6: smoke parity check
# ---------------------------------------------------------------------------
if [[ "${SKIP_SMOKES:-0}" == "1" ]]; then
    log "SKIP_SMOKES=1 set – skipping smoke parity"
    log "bootstrap complete"
    exit 0
fi

log "running all four smoke scripts as a cloud-vs-local parity check"
log "  estimated wall time: ~10 minutes on a 4090"
bash scripts/smoke_part_a.sh
bash scripts/smoke_part_b.sh
bash scripts/smoke_part_c.sh
bash scripts/smoke_e2e.sh

log "bootstrap complete – ready for scripts/cloud_train_all.sh"
