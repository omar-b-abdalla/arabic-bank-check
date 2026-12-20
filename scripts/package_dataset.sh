#!/usr/bin/env bash
# Package the licensed dataset into a single tarball + sha256 for upload
# to private storage. The tarball is gitignored and never committed.
#
# Output:
#   ./dataset.tar.gz
#   ./dataset.tar.gz.sha256
#
# Upload destination: pick one of the documented options in
# docs/CLOUD_TRAINING_RUNBOOK.md (Backblaze B2 / GCS bucket / KFUPM
# OneDrive shared link). Set the URL via the DATASET_URL env var on the
# cloud box; the bootstrap script will download from it.
#
# Usage:
#   bash scripts/package_dataset.sh

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# Sanity: the three folders we tar must all exist locally.
for d in CheckImages CheckImages-Test NLP-Project; do
    if [[ ! -d "$d" ]]; then
        echo "ERROR: $d not found in repo root; cannot package" >&2
        exit 1
    fi
done

OUT="dataset.tar.gz"
SHA="dataset.tar.gz.sha256"

if [[ -f "$OUT" ]]; then
    echo "[info] removing stale $OUT before re-packaging"
    rm -f "$OUT" "$SHA"
fi

echo "[info] tarring CheckImages/, CheckImages-Test/, NLP-Project/ → $OUT"
# --owner=0 / --group=0 keep the tar reproducible across machines.
tar \
    --owner=0 \
    --group=0 \
    --no-xattrs \
    -czf "$OUT" \
    CheckImages \
    CheckImages-Test \
    NLP-Project

# sha256 ---------------------------------------------------------------------
if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$OUT" | tee "$SHA"
elif command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$OUT" | tee "$SHA"
else
    echo "ERROR: neither shasum nor sha256sum is installed" >&2
    exit 1
fi

# Report ---------------------------------------------------------------------
SIZE=$(du -h "$OUT" | awk '{print $1}')
echo
echo "================================================================"
echo " $OUT  ($SIZE)"
echo "================================================================"
echo
echo "Next steps:"
echo "  1. Upload $OUT to a private location. Pick one:"
echo "       - KFUPM OneDrive private share (recommended for course work)"
echo "       - Backblaze B2 bucket with a signed URL"
echo "       - Google Cloud Storage object with a signed URL"
echo "  2. Capture the download URL (it must accept a plain ``curl``)."
echo "  3. On vast.ai, set DATASET_URL=<that-url> and run cloud_bootstrap.sh."
echo
echo "  See docs/CLOUD_TRAINING_RUNBOOK.md §3 for the full upload flow."
