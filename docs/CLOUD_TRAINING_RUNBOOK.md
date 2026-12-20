# Cloud Training Runbook

**Audience**: the human operator running the campaign. Assume nothing about
prior knowledge. Follow top-to-bottom.

**Estimated wall-clock**: ~4.5 hours of GPU time end-to-end on a single
RTX 4090, covering the full 3-way Part-C ablation (transformer +
CRNN-subword + paper-aligned CRNN-character). Add ~30 minutes of
bootstrap + smoke parity. Plan a **5-hour rental** to leave buffer for
download/upload.

**Estimated cost** (vast.ai 4090 ≈ $0.40/h): **$2.00–$2.50 total**.

**Concrete values used throughout**:
- Repo URL: `https://github.com/omar-b-abdalla/ICS472-NLP-Project.git` (private)
- Release tag (dataset host): `v1-dataset` on the same repo
- Dataset tarball SHA256:
  `9f3c8778de6826687dd54b8761aab429a2bc7ea6e2ef7f469210a7b7d8199993`
- Dataset size: 353 MB

---

## Section 0 – Pre-flight checklist (do this on your laptop FIRST)

Seven checks before provisioning. Each is fast; the goal is zero surprises
after the vast.ai meter starts. **Do not skip any.**

### 0.1 Local code is green and merged

```bash
cd "/Users/omarabdalla/Documents/KFUPM/T252/ICS 472/Assignments&Project/Project"
git checkout main
git status                          # clean working tree, no uncommitted changes
git log --oneline -10               # confirm sessions 0-6.5 are all merged
```

If `git status` shows uncommitted changes, commit or stash them. The cloud
will clone exactly what's pushed.

### 0.2 Local environment is healthy

```bash
uv sync --frozen
uv run pytest -x                    # all 135 tests must pass
bash scripts/smoke_part_a.sh
bash scripts/smoke_part_b.sh
bash scripts/smoke_part_c.sh
bash scripts/smoke_part_c_character.sh
bash scripts/smoke_e2e.sh
```

If any smoke fails, fix locally before continuing. Cloud time is not for
debugging.

### 0.3 Push to the private GitHub remote

```bash
git push origin main
git ls-remote origin main           # confirms remote and local SHAs match
```

The cloud instance will `git clone` from
`https://github.com/omar-b-abdalla/ICS472-NLP-Project.git`, so whatever's on `main`
is what runs on cloud. Confirm `dataset.tar.gz` is **not** pushed:

```bash
git status --ignored | grep dataset.tar.gz
# → should appear under "Ignored files" — NEVER under "Untracked" or staged
```

### 0.4 Generate a GitHub Personal Access Token (PAT)

The repo is private, so the cloud instance needs auth to clone the code
**and** download the dataset release asset. One PAT serves both purposes
because both operations live under the `Contents` permission.

1. Go to https://github.com/settings/personal-access-tokens/new (fine-grained
   tokens, **not** classic).
2. Token name: `vast-ai-checks-readonly`.
3. Expiration: 7 days (more than enough for one campaign).
4. Repository access: **Only select repositories** → pick `omar-b-abdalla/ICS472-NLP-Project`.
5. Permissions → Repository permissions → **Contents: Read-only**.
6. Generate token. Copy it immediately (GitHub shows it once).

Save the token to a temp file you'll paste from later:

```bash
echo 'ghp_REPLACE_WITH_YOUR_PAT' > ~/.cache/vast-pat.txt
chmod 600 ~/.cache/vast-pat.txt
```

Delete `~/.cache/vast-pat.txt` after the campaign and revoke the token at
https://github.com/settings/tokens.

> **Why read-only is enough**: `git clone` on a private repo and
> `gh release download` on a private release both require only `Contents:
> Read`. Creating the release itself uses your browser session (Section 1
> below), no PAT needed.

### 0.5 Package the dataset and verify its hash

If you haven't already (Session 6 did this):

```bash
bash scripts/package_dataset.sh
ls -lh dataset.tar.gz dataset.tar.gz.sha256
cat dataset.tar.gz.sha256
# → 9f3c8778de6826687dd54b8761aab429a2bc7ea6e2ef7f469210a7b7d8199993  dataset.tar.gz
```

Confirm the SHA256 matches the value in this runbook's header. If it
doesn't, re-run `package_dataset.sh` and re-check — the dataset has changed
underneath you.

### 0.6 Verify the release exists and the PAT can read it

After publishing the release per Section 1, confirm from your laptop that
the read-only PAT can both view metadata and pull bytes:

```bash
# Authenticate gh CLI with the PAT (one-time per laptop)
brew install gh                     # if not already installed
gh auth login --with-token < ~/.cache/vast-pat.txt
gh auth status                      # → Logged in to github.com as omar-b-abdalla

# Confirm the release exists with both assets
gh release view v1-dataset --repo omar-b-abdalla/ICS472-NLP-Project
# → should list dataset.tar.gz (~370 MB) and dataset.tar.gz.sha256 (~80 B)

# Pull the small sidecar as a download smoke test
mkdir -p /tmp/test-download && cd /tmp/test-download
gh release download v1-dataset \
    --repo omar-b-abdalla/ICS472-NLP-Project \
    --pattern 'dataset.tar.gz.sha256'
cat dataset.tar.gz.sha256
# → 9f3c8778de6826687dd54b8761aab429a2bc7ea6e2ef7f469210a7b7d8199993  dataset.tar.gz
cd ~ && rm -rf /tmp/test-download
```

If `gh release view` returns `release not found` or `gh release download`
returns 403, the release isn't published or your PAT scope is wrong. Fix
both before provisioning.

### 0.7 Set a vast.ai billing alert and confirm tmux fluency

1. Vast.ai dashboard → Account → Billing → set max balance / billing alert
   at **$5**. This project should cost ~$2; the alert is a tripwire for
   "you forgot to destroy the instance."

2. Make sure you remember tmux basics:
   - Detach: `Ctrl+b` then `d`
   - Reattach: `tmux attach -t train`
   - List sessions: `tmux ls`
   - Kill a stuck session: `tmux kill-session -t train`

   The 4.5-hour campaign needs to survive a closed laptop, dropped wifi, or
   accidental `Ctrl+C`. Don't run `cloud_train_all.sh` outside tmux.

If all seven checks pass, you're ready to provision. If any fail, fix
locally first.

---

## Section 1 – Publish the dataset as a private GitHub Release

The release lives on the same private code repo (`omar-b-abdalla/ICS472-NLP-Project`).
Release assets are stored on GitHub's CDN, separate from git history — they
won't enter the repo's working tree, won't show up in `git log`, won't be
cloned by `git clone`. Anyone with read access to the repo can pull them
via the Releases API.

Create the release **via the web UI** (not the `gh` CLI). The web UI uses
your browser-authenticated session and bypasses the PAT permission system
entirely, so you don't have to grant the PAT write access just to publish.

### Steps

1. Open https://github.com/omar-b-abdalla/ICS472-NLP-Project/releases/new in your
   browser.
2. **Choose a tag** dropdown → type `v1-dataset` → click *"Create new tag:
   v1-dataset on publish"*.
3. **Release title**: `Dataset v1 (private)`.
4. **Description**: paste the SHA256 for traceability:
   ```
   Licensed bank-check dataset for the ICS 472 cloud training campaign.

   SHA256: 9f3c8778de6826687dd54b8761aab429a2bc7ea6e2ef7f469210a7b7d8199993
   ```
5. **Attach binaries**: drag both files from Finder into the upload zone:
   - `dataset.tar.gz` (~353 MB)
   - `dataset.tar.gz.sha256` (~80 B)
   Wait for both upload bars to complete. The 353 MB asset takes ~2-5 min on
   residential upload bandwidth.
6. Leave **Set as the latest release** unchecked (this isn't a software
   release, just a binary host).
7. Click **Publish release**.

The release page now shows both assets with sizes. Anyone with the
`Contents: Read-only` PAT can download them.

### Alternative hosts (not used here, for reference)

If GitHub Releases ever stops being available, two fallbacks:

- **Backblaze B2**: free tier 10 GB storage / 1 GB/day. Requires creating
  an account, configuring an application key, and generating a presigned
  URL. ~10-15 minutes setup.
- **KFUPM OneDrive / SharePoint**: institutional storage but **does not
  work for direct `wget` downloads** — SharePoint sharing URLs return HTTP
  301 redirects to a browser viewer, not file bytes. Requires SharePoint
  API/OAuth workarounds. Not recommended.

---

## Section 2 – Provision the vast.ai instance

Go to https://cloud.vast.ai/create/

### Filters

- **GPU**: `RTX 4090` (single GPU). Skip multi-GPU offers; this project
  doesn't need them.
- **VRAM**: ≥24 GB (default for 4090).
- **Disk**: ≥40 GB (~5 GB dataset + ~10 GB checkpoints + headroom).
- **DLPerf**: ≥30 (filters out flaky GPUs).
- **Reliability**: ≥99% (filter the host list by this column).
- **Inet up/down**: ≥100 Mbps each (faster dataset download and artifact
  upload).
- **CUDA**: ≥12.4.

### Pricing model

- For a first run: pick **on-demand** (~$0.40 – $0.59/h). Less stress, no
  interruption risk.
- If budget-conscious and willing to handle the occasional resume:
  **interruptible** (~$0.16 – $0.30/h). The training scripts checkpoint, so
  a host pulling the rug just means resuming from the last `STEP_<n>_DONE`
  marker. Add ~30% to time estimate to cover interruptions.

### Image / template

Use the **PyTorch (cuDNN runtime)** template, specifically:

```
pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime
```

If unavailable, the `pytorch:2.4.0-cuda12.4-cudnn9-devel` variant works
identically for our purposes.

### After clicking Rent

Wait for status to flip to **Running** (typically 30 – 60 seconds). From the
instance details panel, capture:

- The SSH command (looks like `ssh -p 12345 root@ssh4.vast.ai`).
- The instance ID (numeric, for `vastai destroy <id>` later).
- The hourly rate (for sanity-checking the bill at the end).

---

## Section 3 – SSH in and bootstrap

```bash
# 3.1 SSH in (replace <port> and <host> with values from the dashboard)
ssh -p <port> root@<host>
# Accept the host key.

# 3.2 Inside the instance: clone the private repo using the PAT
PAT="ghp_PASTE_YOUR_PAT_HERE"   # the one from §0.4
cd /workspace
git clone "https://${PAT}@github.com/omar-b-abdalla/ICS472-NLP-Project.git" checks
cd checks
git rev-parse HEAD              # note the SHA, must match local

# 3.3 Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
uv --version                    # confirms install

# 3.4 Sync the env (uses uv.lock; reproducible)
uv sync --frozen

# 3.5 Verify GPU is visible to PyTorch
uv run python -c "
import torch
print('CUDA available:', torch.cuda.is_available())
print('Device:', torch.cuda.get_device_name(0))
print('VRAM (GB):', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
"
# → expected:
# CUDA available: True
# Device: NVIDIA GeForce RTX 4090
# VRAM (GB): 23.6 (or similar)

# 3.6 Install gh CLI (single-binary, no apt repo dance)
curl -fsSL https://github.com/cli/cli/releases/download/v2.92.0/gh_2.92.0_linux_amd64.tar.gz \
    | sudo tar -C /usr/local --strip-components=1 -xzf - \
        --wildcards 'gh_*/bin/gh' 'gh_*/share/man'
gh --version                    # confirms install

# 3.7 Authenticate gh with the same PAT
echo "$PAT" | gh auth login --with-token
gh auth status                  # → Logged in to github.com as omar-b-abdalla

# 3.8 Download the dataset from the private release, verify, extract
gh release download v1-dataset \
    --repo omar-b-abdalla/ICS472-NLP-Project \
    --pattern 'dataset.tar.gz*'
ls -lh dataset.tar.gz dataset.tar.gz.sha256
sha256sum -c dataset.tar.gz.sha256
# → dataset.tar.gz: OK

tar xzf dataset.tar.gz
ls CheckImages CheckImages-Test NLP-Project | head    # sanity check

# 3.9 Run the bootstrap (skips download/extract since the dataset is in place)
SKIP_DATASET=1 bash scripts/cloud_bootstrap.sh
# This runs check_dataset.py and all five smoke scripts as cloud-env parity.
# Takes ~10 min, costs ~$0.07.
```

If `cloud_bootstrap.sh` exits 0 with all five smokes green
(`PARITY OK`), your cloud env is verified and matches the local Docker
parity check from Session 6. **Only proceed past this point if everything
above completes cleanly.**

---

## Section 4 – Run the training campaign

```bash
# 4.1 Start a tmux session so disconnects don't kill training
tmux new -s train

# 4.2 Inside tmux, run the campaign
bash scripts/cloud_train_all.sh 2>&1 | tee runs/cloud_train.log

# 4.3 Detach: Ctrl+b then d
# Reattach later: tmux attach -t train
```

### What `cloud_train_all.sh` does (9-step layout with markers)

Each step writes a `runs/.markers/STEP_<n>_DONE` file on success. Re-running
the script skips any completed step. Set `FORCE=1` to re-run everything.

| Step | Wall time   | What it does |
|------|-------------|---|
| 1    | 30–60 min   | Detection training (YOLOv8s, 100 epochs, patience 30) |
| 2    | ~2 min      | Detection eval on val |
| 3    | 5–10 min    | Crop extraction (val + test) |
| 4a   | 15–30 min   | Courtesy CRNN training (80 epochs, patience 20) |
| 4b   | 1.5–2.5 h   | Legal transformer training (100 epochs, patience 30) |
| 4c   | 30–60 min   | Legal CRNN-subword ablation training |
| 4d   | 45–75 min   | Legal CRNN-character training (paper-aligned, 1340×140 + flip) |
| 5a-d | 15–20 min   | Eval all three legal variants on GT *and* predicted crops + courtesy on both — eight `eval_report.json` files |
| 6    | 5–10 min    | Full pipeline on val, with and without mutual improvement |
| 7    | 10–15 min   | Full pipeline on test, same |
| 8    | ~2 min      | Tar `runs/` → `artifacts.tar.gz` |

**Total**: ~4.5 hours on a typical 4090. Budget for 5 hours.

### 4.2.1 Optional: pipeline against the CRNN-character legal model

`scripts/run_pipeline.py` loads the **transformer** legal checkpoint by
default. If you want the pipeline run (Steps 6 and 7) to use the
character-level model instead, edit the `--checkpoint-legal` arguments in
`scripts/cloud_train_all.sh` for those steps to point at
`runs/legal_crnn_character/full/best.pt`. The dataset preprocessing
defaults (height 64) won't match the character model's training geometry
(140); for a fair pipeline-level comparison, you'd also need to override
the legal preprocessing in `pipeline/run.py`. Treat this as a deliberate
report-time decision rather than a default.

### 4.3 What healthy training looks like (monitor in a second SSH session)

```bash
# Reattach to tmux, or open a second SSH session and run:
tail -f runs/cloud_train.log

# In a third pane, GPU utilisation:
watch -n 5 nvidia-smi

# In a fourth pane, disk usage (catch checkpoint bloat early):
watch -n 30 'df -h /workspace && du -sh runs/*'
```

Healthy signs:
- GPU util consistently 80 – 100% during training steps (Steps 1, 4a, 4b, 4c, 4d).
- Loss curves visible in the log; both train and val should descend.
- For YOLOv8s: mAP@0.5 climbing past 0.9 within 30 epochs is normal.
- For courtesy CRNN: I+D+S on val should drop below 0.2 of total digits
  within 30 epochs.
- For legal Transformer: reconstructed CER on val descending past 0.30 by
  epoch 50, past 0.15 by epoch 100, ideally below 0.10 by the end.
- For legal CRNN-character: tracks the paper's results loosely — expect
  reconstructed CER below 0.15 by the end given our data is ~3× smaller
  than the paper's.

If any of these stall or diverge, the script will not auto-stop. You'll
discover the issue post-hoc when reviewing eval JSONs and decide whether
to re-train (rare) or proceed to the report (common).

---

## Section 5 – Download artifacts and destroy the instance

### 5.1 Confirm the tarball on cloud

```bash
# Inside the cloud instance:
ls -lh artifacts.tar.gz artifacts.tar.gz.sha256
cat artifacts.tar.gz.sha256
```

### 5.2 Download to your laptop

```bash
# From your LOCAL machine — replace <port> and <host>
cd "/Users/omarabdalla/Documents/KFUPM/T252/ICS 472/Assignments&Project/Project"
scp -P <port> root@<host>:/workspace/checks/artifacts.tar.gz .
scp -P <port> root@<host>:/workspace/checks/artifacts.tar.gz.sha256 .

# Verify integrity locally
sha256sum -c artifacts.tar.gz.sha256
# → artifacts.tar.gz: OK
```

If the sha256 check fails, re-download. Don't proceed with a corrupted
tarball.

### 5.3 Extract and commit

```bash
tar xzf artifacts.tar.gz                 # produces runs/

ls runs/
# → detection/  courtesy/  legal/  legal_crnn/  legal_crnn_character/  pipeline/

git checkout -b session/cloud-results
git add runs/
git commit -m "feat(training): cloud campaign artifacts

- Detection: YOLOv8s trained 100 epochs on full split.
- Courtesy: CRNN trained 80 epochs.
- Legal: Transformer (100 ep) + CRNN-subword ablation (100 ep) +
  CRNN-character paper-aligned (100 ep).
- Eval: GT-crop and predicted-crop JSONs for all three legal variants
  and courtesy.
- Pipeline: val and test with and without mutual improvement.

See docs/PART_*_RESULTS.md for headline numbers."
git push origin session/cloud-results
```

### 5.4 Destroy the instance NOW (before you forget)

- Vast.ai dashboard → Instances → click the trash icon next to your instance.
- Confirm. Verify **Status: Destroyed** and that per-hour billing has
  stopped on the Billing page.
- Or via CLI: `vastai destroy instance <instance-id>`.

### 5.5 Clean up local secrets and the dataset release

```bash
# On laptop
rm ~/.cache/vast-pat.txt

# Optional: delete the dataset release if you don't plan a second run
gh release delete v1-dataset --repo omar-b-abdalla/ICS472-NLP-Project --yes
gh release delete-assets v1-dataset --repo omar-b-abdalla/ICS472-NLP-Project --yes
# (delete the tag too)
git push --delete origin v1-dataset

# Revoke the PAT
# Browser: https://github.com/settings/tokens → revoke vast-ai-checks-readonly
```

The dataset tarball was useful only for the cloud run. Keeping the release
around as a private artifact is fine if you might re-run; deleting closes
the loop on the licensed-data exposure surface.

---

## Section 6 – Cost reconciliation

Once the instance is destroyed, vast.ai shows the final invoice on the
Billing page.

```
Provisioning + bootstrap:    ~$0.07
Training campaign (4.5 h):   ~$1.80–$2.20 on-demand at $0.40/h
                             ~$0.70–$1.00 interruptible at $0.16/h
Storage during run:          included
Egress for artifacts.tar.gz: ~$0.02
                             ─────────
Total typical:               $2.00 – $2.50 on-demand
                             $0.80 – $1.20 interruptible
```

If your bill is more than **2× this**, something went wrong:
- Left the instance running past the campaign (forgot to destroy).
- Picked a more expensive GPU than RTX 4090.
- Multiple re-runs of the campaign (e.g., from a config bug not caught in
  smoke).

Reconcile immediately and note the cause for the report's "lessons learned"
section.

---

## Section 7 – If something goes wrong

### Smoke tests fail on cloud (§3.9)

Don't proceed. Likely causes:
- **Wrong PyTorch image** (CPU-only, wrong CUDA version, or missing CUDA
  entirely). Destroy, re-pick a `pytorch:2.4.0-cuda12.4` template.
- **Disk full.** `df -h` to confirm. Pick an instance with more disk next
  time. Destroy and re-provision.
- **PAT auth failure on `git clone` or `gh release download`.**
  `git: 'fatal: Authentication failed'` or `HTTP 401: Bad credentials` →
  your PAT has wrong scope, expired, or wasn't typed correctly. Run
  `gh auth status` to confirm. Revoke and regenerate per §0.4.
- **`gh release download` fails with 404.** The release tag isn't published
  on the repo, or you're pointing at the wrong repo name. From the cloud:
  `gh release view v1-dataset --repo omar-b-abdalla/ICS472-NLP-Project` to inspect.

### Training script crashes mid-campaign

The campaign uses `STEP_<n>_DONE` markers. To resume:

```bash
ls runs/.markers/
# → STEP_1_DONE  STEP_2_DONE  STEP_3_DONE  STEP_4A_DONE  (e.g.)

# The next step (4b) will run automatically when you re-execute:
bash scripts/cloud_train_all.sh 2>&1 | tee -a runs/cloud_train.log
```

If a specific stage needs manual intervention:

```bash
# Re-run a specific step with config tweaks (example: legal transformer OOM):
# Edit configs/recognition/legal_transformer.yaml — drop batch_size or grad_accum
rm runs/.markers/STEP_4B_DONE                # invalidate the marker
bash scripts/cloud_train_all.sh
```

### Host disappears (interruptible only)

Vast.ai will mark the instance as **Stopped**. Restart it from the
dashboard; your `/workspace` is preserved. SSH back in, reattach tmux:

```bash
tmux attach -t train
# → if the session is gone:
tmux ls
# → if no sessions, the script crashed at interruption. Resume:
bash scripts/cloud_train_all.sh 2>&1 | tee -a runs/cloud_train.log
```

The training will have crashed at the interruption point; the resume picks
up from the last completed step's marker.

### Bill is climbing and you're stuck debugging

**Destroy the instance.** Reproduce the issue locally (Docker container
from `docker/docker-compose.yml`), fix on `main`, push, then re-provision.
A fresh provision costs $0.40; an idle instance you forgot to destroy
costs $0.40/h forever.

### Artifacts download fails or is corrupted

```bash
# Re-download:
scp -P <port> root@<host>:/workspace/checks/artifacts.tar.gz .
sha256sum -c artifacts.tar.gz.sha256

# If repeated downloads corrupt: split on cloud, transfer parts, reassemble:
ssh -p <port> root@<host> 'split -b 100M /workspace/checks/artifacts.tar.gz /tmp/artifacts.part-'
scp -P <port> root@<host>:/tmp/artifacts.part-* .
cat artifacts.part-* > artifacts.tar.gz
sha256sum -c artifacts.tar.gz.sha256
```

---

## Section 8 – After the campaign: back to local

You're now in Session 7 (Report and submission). On `main` with `runs/`
populated from §5.3:

```bash
git checkout main
git pull
git merge session/cloud-results          # or open a PR if you prefer
git checkout -b session/07-report-submission
```

From here on, no GPU is needed: the rest is evaluation and the report.

---

## Quick reference: full command sequence

For when you've done this once and want a copy-paste cheat sheet.

```bash
# === LOCAL PRE-FLIGHT ===
cd "/Users/omarabdalla/Documents/KFUPM/T252/ICS 472/Assignments&Project/Project"
git checkout main && uv sync --frozen && uv run pytest -x
bash scripts/smoke_part_a.sh && bash scripts/smoke_part_b.sh && \
  bash scripts/smoke_part_c.sh && bash scripts/smoke_part_c_character.sh && \
  bash scripts/smoke_e2e.sh
git push origin main
bash scripts/package_dataset.sh
# Web UI: create release v1-dataset on omar-b-abdalla/ICS472-NLP-Project,
# upload dataset.tar.gz + dataset.tar.gz.sha256 as assets
gh release view v1-dataset --repo omar-b-abdalla/ICS472-NLP-Project   # verify
# Set vast.ai billing alert at $5

# === ON VAST.AI (after provisioning RTX 4090, on-demand) ===
ssh -p <port> root@<host>
PAT="ghp_PASTE_YOUR_PAT_HERE"
cd /workspace
git clone "https://${PAT}@github.com/omar-b-abdalla/ICS472-NLP-Project.git" checks
cd checks
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
uv sync --frozen

# Install gh CLI and authenticate
curl -fsSL https://github.com/cli/cli/releases/download/v2.92.0/gh_2.92.0_linux_amd64.tar.gz \
    | sudo tar -C /usr/local --strip-components=1 -xzf - \
        --wildcards 'gh_*/bin/gh' 'gh_*/share/man'
echo "$PAT" | gh auth login --with-token

# Pull and extract the dataset
gh release download v1-dataset --repo omar-b-abdalla/ICS472-NLP-Project --pattern 'dataset.tar.gz*'
sha256sum -c dataset.tar.gz.sha256
tar xzf dataset.tar.gz

# Bootstrap (parity smokes), then full campaign
SKIP_DATASET=1 bash scripts/cloud_bootstrap.sh                          # ~10 min
tmux new -s train
bash scripts/cloud_train_all.sh 2>&1 | tee runs/cloud_train.log         # ~4.5 h
# Ctrl+b d to detach

# === BACK ON LOCAL, AFTER CAMPAIGN FINISHES ===
scp -P <port> root@<host>:/workspace/checks/artifacts.tar.gz .
scp -P <port> root@<host>:/workspace/checks/artifacts.tar.gz.sha256 .
sha256sum -c artifacts.tar.gz.sha256
tar xzf artifacts.tar.gz
git checkout -b session/cloud-results
git add runs/ && git commit -m "feat(training): cloud campaign artifacts"
git push origin session/cloud-results

# Destroy the vast.ai instance via the dashboard. Confirm billing stopped.
# Optional: delete the dataset release and revoke the PAT.
rm ~/.cache/vast-pat.txt
```
