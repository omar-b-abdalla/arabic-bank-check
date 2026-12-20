# Part B – Courtesy Amount Recognition Results

Decoding the digit string written on the courtesy patch produced by Part
A. Trained on GT bboxes; the cloud campaign will switch to predicted
crops once the Part A detector is stable.

## Methodology

* **Architecture:** CNN feature extractor → 2-layer BiLSTM (hidden 256) →
  linear head, trained with **CTC loss**. Receptive field along the time
  axis is roughly 30-40 px at the final feature map – wider than the
  ~10-15 px width a typical resized digit occupies, so each output frame
  attends to ≥ 2 digits before the BiLSTM widens context further. See
  `src/checks/recognition/courtesy/model.py` for the full block-by-block
  derivation.
* **Vocabulary:** 13 classes from `CTCVocab`:
  * `0-9` digits
  * `10` decimal point
  * `11` fraction slash (rare; two checks in the gold tokenised set)
  * `12` CTC blank (the network's special "emit nothing" symbol). The
    blank id is **distinct from the tokenizer PAD id (10)** – PAD is
    stripped at dataset boundary, never reaches the model.
* **Preprocessing:** grayscale, resize to a fixed height of 32 px keeping
  aspect, right-pad to 256 px with white. The model emits `(W/4 - 1) =
  63` time steps per sample.
* **Augmentations** (training only): mild rotation (±2°), translation
  (±2 px), brightness / contrast jitter ±15%, a low-probability
  Gaussian blur. No shear, no horizontal flip.
* **Optimiser:** AdamW, `lr=1e-3`, weight-decay 0, cosine schedule with
  2-epoch warmup.
* **Stopping:** 80-epoch cap, patience 20 on val CTC loss. Grad-norm
  clip at 5.0 to stabilise the early epochs.
* **Seed:** 42.

## Configuration table

| Knob | Real run | Smoke override |
| --- | --- | --- |
| Manifest | `train.txt` + `val.txt` | `smoke.txt` (×2, GT-cropped) |
| Epochs | 80 | 2 |
| Batch | 32 | 2 |
| Image height | 32 | 32 |
| Max width | 256 | 256 |
| Augment | true | false |
| Device | `cuda` (vast.ai) | `cpu` |

## Metrics

The Part-B grading metrics are implemented from scratch in
`src/checks/recognition/courtesy/evaluate.py` and re-validated against
`jiwer.process_characters` on 50 random pairs in the test suite:

* `Digit accuracy = (1 − (I + D + S) / N) × 100`
* `% amounts with 0 errors`
* `% amounts with exactly 1 error`
* `% amounts with ≥ 2 errors`

The eval module also persists per-sample `{reference, hypothesis}` so
that error analysis (which digit positions fail most often, whether
mistakes cluster around the decimal point, etc.) can be done from the
JSON without re-running inference.

## Results

**TBD after the cloud training run.** The smoke pipeline produces a
2-epoch CRNN whose metrics are not informative – its eval JSON is
committed only to verify the script writes the expected schema.

The cloud run will produce:

* `runs/courtesy/full/best.pt` – final checkpoint.
* `runs/courtesy/full/eval_report.json` – grading metric table + per-
  sample reference / hypothesis pairs.

## Reproduction

```bash
# Smoke (CPU, ≤ 3 minutes)
bash scripts/smoke_part_b.sh

# Real run (vast.ai)
uv run python scripts/train_courtesy.py
uv run python -m checks.recognition.courtesy.evaluate \
    --checkpoint runs/courtesy/full/best.pt \
    --manifest data/manifests/val.txt \
    --out runs/courtesy/full

# Once Part A is trained, swap to predicted crops:
uv run python -m checks.recognition.courtesy.evaluate \
    --checkpoint runs/courtesy/full/best.pt \
    --manifest data/manifests/val.txt \
    --crops-dir data/crops/full/courtesy \
    --out runs/courtesy/full_predicted_crops
```
