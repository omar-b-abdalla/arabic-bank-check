# Part C – Arabic Legal Amount Recognition Results

Decoding the Arabic legal amount from the cropped legal patch produced
by Part A. Trained on GT bboxes; the cloud campaign will switch to
predicted crops once Part A is stable.

## Methodology

* **Architecture (default):** small CNN frontend + 4-layer Transformer
  encoder + 4-layer Transformer decoder, ``d_model=256``, 8 heads,
  ``dim_feedforward=1024``, dropout 0.10. Sub-token vocabulary of 240
  classes from ``data/manifests/legal_vocab.json`` (PAD=0, UNK=1, then
  238 sub-tokens) plus two special ids (BOS, EOS) reserved by the
  decoder. Training uses **teacher forcing**; inference uses
  **autoregressive greedy decode** (beam-4 beam search is wired but the
  smoke test runs greedy for speed).

  The reasoning for encoder-decoder over CRNN+CTC is in the module
  docstring of `src/checks/recognition/legal/model.py`. A CRNN+CTC
  ablation is shipped in `model_crnn.py` and selectable via the YAML
  `architecture` knob for ablation purposes.

* **Tokeniser source-of-truth:** training labels come **exclusively
  from the gold tokenised files** (`NLP-Project/LegalAmounts_tokenized/`,
  parsed once at audit time). The dataset never re-runs the rule-based
  `legal_subtokenize`; it does a pure vocab lookup. This is locked in
  by `tests/recognition/legal/test_legal.py::test_dataset_does_not_re_tokenize_raw`.

* **BiDi handling:** the gold tokenised lines on disk are wrapped in
  BiDi control characters (`U+202B`, `U+202C`, optionally `U+200E`,
  `U+200F`, `U+FEFF`). They are stripped at parse time in
  `parse_legal_tokenized_line`, never reach the vocab, never enter the
  model.

* **Image preprocessing:** grayscale, fixed height **64 px** (Arabic
  glyphs need more vertical space than digits because of dots and
  diacritised stems), aspect-preserving resize, right-pad to 512 px.
  The CNN frontend collapses height 64 → 1 over five 2× pools and a
  final 2×2 head conv; width keeps stride 4 so a 512-px patch yields
  127 visual tokens.

* **Augmentations** (training only): mild rotation (±1.5°), translation
  (±3 px / ±1.5 px), brightness / contrast jitter ±15%, low-probability
  Gaussian blur. **No shear, no horizontal flip** – Arabic ligatures
  rearrange under shear and the script is RTL.

* **Loss:** CrossEntropy with `ignore_index=PAD_ID` and
  `label_smoothing=0.10`.

* **Optimiser:** AdamW, `lr=3e-4`, weight-decay `1e-4`, 4-epoch
  warmup, cosine schedule (handled by patience-based early stop after
  warmup). Grad-norm clip at 1.0.

* **Stopping:** 100 epoch cap, patience 30 on val cross-entropy.

* **Seed:** 42.

## Configuration table

| Knob | Real run | Smoke override |
| --- | --- | --- |
| Architecture | transformer (4 enc + 4 dec, d_model 256, 8 head) | transformer (2 enc + 2 dec, d_model 128, 4 head) |
| Manifest | `train.txt` + `val.txt` | `smoke.txt` (×2, GT-cropped) |
| Epochs | 100 | 2 |
| Batch | 24 | 2 |
| Image height | 64 | 64 |
| Max width | 512 | 384 |
| `max_target_len` | 128 | 32 |
| Label smoothing | 0.10 | 0.0 |
| Augment | true | false |
| Device | `cuda` | `cpu` |

## Metrics

The Part-C grading metrics are CER and WER as **error-rate** form
`(I + D + S) / N × 100`. We report four flavours so the report can
keep the assignment metric and the diagnostic separate
(`src/checks/recognition/legal/evaluate.py`):

| Field | Definition | Notes |
| --- | --- | --- |
| `reconstructed_cer` | CER on the reconstructed Arabic string. Sub-tokens are joined back into words using a small rule-based reconstructor that handles `ون` suffixes, the `و` conjunction, and known continuation pieces. | **Assignment metric.** |
| `reconstructed_wer` | WER on whitespace-split words from the same reconstructed string. | Word-level grading. |
| `subtoken_cer` | (I + D + S) / N over the sub-token sequence. | Diagnostic; isolates the model's sub-token-level errors from the reconstructor. |
| `subtoken_wer` | Identical to `subtoken_cer` (sub-token-level WER == CER on a sub-token alphabet). | Reported for completeness. |

A worked example: gold `['ر', 'يا', 'ل']` reconstructs to `"ريال"` (4
characters). A prediction of `['ر', 'يا', 'ة']` reconstructs to
`"رياة"`. CER counts 1 substitution out of 4 (= 25%); sub-token CER
counts 1 out of 3 (≈ 33%). The split between the two is what would
tell us "the model errors come from this sub-token" vs "the model
errors come from how we reconstruct the string".

## Results

**TBD after the cloud training run.** The smoke pipeline produces a
2-epoch transformer overlay whose metrics are not informative – its
eval JSON is committed only to verify the schema and the auto-
regressive decode path.

## Reproduction

```bash
# Smoke (CPU, ≤ 5 minutes)
bash scripts/smoke_part_c.sh

# Real run (vast.ai)
uv run python scripts/train_legal.py
uv run python -m checks.recognition.legal.evaluate \
    --checkpoint runs/legal/full/best.pt \
    --manifest data/manifests/val.txt \
    --out runs/legal/full

# Once Part A is trained, swap to predicted crops:
uv run python -m checks.recognition.legal.evaluate \
    --checkpoint runs/legal/full/best.pt \
    --manifest data/manifests/val.txt \
    --crops-dir data/crops/full/legal \
    --out runs/legal/full_predicted_crops
```
