# Part A – Detection Results

Localising the legal and courtesy regions on each check image. Class IDs
are fixed by the cohort: ``0 = legal_amount``, ``1 = courtesy_amount``.

## Methodology

* **Architecture:** Ultralytics YOLOv8s (≈11 M parameters) initialised
  from the public COCO-pretrained `yolov8s.pt`.
* **Data:** 1,341 train / 149 val from `data/manifests/{train,val}.txt`
  (clean fully-labelled set – see `docs/DATA_AUDIT.md`).
* **Image size:** 1280 px (typical check is ~1152×420 pixels; 1280 gives
  a small upscale that helps the courtesy patch's small digits without
  blowing up VRAM).
* **Augmentations:** photometric only (`hsv_v=0.20`), light translate
  (5%) and scale (30%). Mosaic, mixup, copy-paste, all flips, all
  rotations and shear are disabled. Arabic script is RTL so horizontal
  flip would invert the meaning of the legal region; mosaic produces
  multi-check composites that the class-1 detector would mis-learn.
* **Optimiser:** SGD, `lr0=0.01`, cosine to `lr*0.01`, weight-decay
  `5e-4`, warmup 3 epochs.
* **Stopping:** 100 epoch cap, patience 30 on val mAP.
* **Seed:** 42.

## Configuration table

| Knob | Real run | Smoke override |
| --- | --- | --- |
| Model | `yolov8s.pt` | `yolov8n.pt` |
| Manifest | `train.txt` + `val.txt` | `smoke.txt` (×2) |
| Epochs | 100 | 2 |
| Batch | 16 | 2 |
| imgsz | 1280 | 320 |
| Device | GPU 0 (vast.ai) | `cpu` |
| Patience | 30 | 0 |

The smoke run uses `yolov8n.pt` rather than `yolov8s.pt` because the
nano weights download is roughly 6 MB vs. 22 MB and CPU inference is
≈3× faster while exercising the exact same training / eval / cropping
code path.

## Metrics

The course grading metrics are implemented from scratch in
`src/checks/detection/evaluate.py`:

* `Accuracy@t = #(GT boxes whose best-matching prediction has IoU ≥ t) / N_gt`
  evaluated at `t ∈ {0.50, 0.75, 0.90}`.
* `Mean IoU = (1/N_gt) · Σ best_IoU(GT_i)`.

Both are reported per class and overall. A GT with no overlapping
prediction contributes IoU 0.0.

## Results

**TBD after the cloud training run.** The smoke pipeline produces a
fitted-but-untrained checkpoint (2 epochs, 16 samples) whose metrics are
not informative – the file is committed only to verify the eval and
crop scripts load and run cleanly.

The cloud run will produce:

* `runs/detection/full/eval_report.json` – the JSON dump of the metric
  table (per class + overall, accuracy at three thresholds, mean IoU).
* `runs/detection/full/eval_per_image.csv` – per-image, per-class IoU
  for error analysis.
* `data/crops/full/{legal,courtesy}/` – cropped patches consumed by
  Parts B and C.

## Reproduction

```bash
# Smoke (CPU, ≤ 5 minutes)
bash scripts/smoke_part_a.sh

# Real run (vast.ai)
uv run python -m checks.detection.prepare_yolo \
    --train-manifest data/manifests/train.txt \
    --val-manifest data/manifests/val.txt \
    --name full
uv run python scripts/train_detection.py
uv run python -m checks.detection.evaluate \
    --checkpoint runs/detection/full/weights/best.pt \
    --manifest data/manifests/val.txt \
    --out runs/detection/full
uv run python scripts/extract_crops.py \
    --checkpoint runs/detection/full/weights/best.pt \
    --manifest data/manifests/val.txt \
    --out data/crops/full
```
