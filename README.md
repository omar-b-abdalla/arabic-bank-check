# Arabic bank check amount reader

Reads the amount on an Arabic bank check twice, once from the digits (the *courtesy* amount) and once from the words (the *legal* amount), and checks that the two agree.

ICS 472 Natural Language Processing, KFUPM, term 252 (spring 2026). A two-person project by Omar Abdalla and his colleague Rashed.

The course's project description is in [`docs/project-handout.pdf`](docs/project-handout.pdf).

![The pipeline](report/figures/fig_pipeline_diagram.png)

## What it does

1. **Find the two amounts (Part A).** A YOLOv8s detector draws a box around the legal amount and one around the courtesy amount.
2. **Read the digits (Part B).** A CRNN reads the courtesy crop character by character, decoded with CTC.
3. **Read the words (Part C).** A second CRNN reads the Arabic legal amount. A fuzzy matcher snaps the raw characters to the nearest known amount phrases, and `words_to_int` turns the words into a number (ثلاثة و ثلاثون becomes 33).
4. **Compare (Part D).** The verifier reports a match or a mismatch.

## Results

On the CENPARMI Arabic check corpus (1,800 training checks, split into train and validation):

| Part | Measure | Result |
|---|---|---|
| Detection | accuracy at IoU 0.5 | 0.953 |
| Detection | mean IoU | 0.808 |
| Courtesy amount | digit accuracy, on the detector's own crops | 0.940 |
| Legal amount | character error rate after phrase reconstruction | 0.177 |

Two findings take up most of the report:

- **A training collapse, and its cause.** The first courtesy model learned to emit the same output for every check. Padding made the input nearly constant, and the CTC blank symbol pulled the model into always predicting blanks. Five one-setting fixes each helped a little and none broke the pattern. Moving to the deeper CNN of the legal model, with pooling only along the height, did: digit accuracy rose from 0.331 to 0.940.
- **When "mutual improvement" hurts.** The original design corrects the digits using the number parsed from the words. At a legal error rate of 0.177 this does more harm than good: checked against the ground truth, most of the extra matches it produces are wrong. The report recommends using it only when the legal reading is confident.

The full report is [`report/arabic_check_recognition_report.md`](report/arabic_check_recognition_report.md). Part-by-part results are in [`docs/`](docs/).

## The data is not included

The check images come from the CENPARMI dataset, which is licensed for coursework and may not be redistributed. This repository holds only code, configuration, split lists of check ids and figures that show no check. To run it you need your own licensed copy, placed in `CheckImages/` (1,800 `.tif` files).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 (uv downloads it if needed).

```bash
uv sync --extra dev
uv run pytest                          # unit tests: tokenisers, words_to_int, verifier
uv run python scripts/check_dataset.py # checks that CheckImages/ matches the manifests
```

Every training script has a `--smoke` flag (8 to 16 checks, one or two epochs, CPU) that tests the plumbing before a real run:

```bash
bash scripts/smoke_part_a.sh   # detection
bash scripts/smoke_part_b.sh   # courtesy amount
bash scripts/smoke_part_c.sh   # legal amount
bash scripts/smoke_e2e.sh      # all four parts on the smoke set
```

Full training ran on a rented cloud GPU; see [`docs/CLOUD_TRAINING_RUNBOOK.md`](docs/CLOUD_TRAINING_RUNBOOK.md). End to end, once the three models are trained:

```bash
uv run python scripts/run_pipeline.py \
    --manifest data/manifests/val.txt \
    --checkpoint-detection runs/detection/full/weights/best.pt \
    --checkpoint-courtesy  runs/courtesy/full/best.pt \
    --checkpoint-legal     runs/legal/full/best.pt \
    --out runs/pipeline/val
```

## Layout

```
configs/           training settings, one YAML per run
data/manifests/    train / validation / smoke split lists (check ids only) and vocabularies
docs/              results of each part, data audit, cloud runbook
notebooks/         exploratory analysis (outputs cleared)
report/            the report (Markdown) and its figures
scripts/           command-line entry points
src/checks/
  data/            dataset, manifests, tokenisers
  detection/       Part A
  recognition/     Part B (courtesy) and Part C (legal)
  verification/    Part D: words_to_int, verifier, mutual improvement
  pipeline/        end-to-end glue
tests/             pytest suite
```
