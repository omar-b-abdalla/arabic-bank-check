# ICS 472 Term Project – Arabic Bank Check Amount Extraction and Processing

Concise summary of the term-project specification and annotation guidelines.
The full PDFs (`Term Project-ICS472.pdf`, `Bank Check Annotation Guidelines (NLP Project).pdf`) live at the repository root.

---

## Hard constraints

- **Dataset is licensed.** Do not share, push to a public remote, or upload anywhere outside coursework. `CheckImages/` and `CheckImages-Test/` are excluded from git.
- **Class IDs are fixed and shared across the cohort.** `0 = legal_amount`, `1 = courtesy_amount`. Any change breaks evaluation.
- **One bounding box per field.** Do not split numbers into per-digit boxes or sentences into per-character boxes. Slight rotation is OK – stay axis-aligned.
- **Bounding boxes are YOLO-format**: `<class_id> <x_center> <y_center> <width> <height>`, all normalised to `[0, 1]`, tight to the text, no cropping of glyphs.
- **Courtesy tokenisation is fixed.** Padding token = `10` placed at both start and end of every sequence. Digits `0-9` and the literal `.` are the only other tokens. Strip commas and currency symbols. No multi-digit grouping. Length is variable.
  - `5000`   → `[10, 5, 0, 0, 0, 10]`
  - `25000`  → `[10, 2, 5, 0, 0, 0, 10]`
  - `100000` → `[10, 1, 0, 0, 0, 0, 0, 10]`
  - `105.50` → `[10, 1, 0, 5, '.', 5, 0, 10]`
- **Legal amount uses full Arabic words** (no character-level splitting), spelled consistently across the cohort.
- **Code-first, train-once.** No real training in any session until smoke-tested locally and packaged for the cloud. Every training script must support `--smoke` (8–16 samples, 1–2 epochs, CPU only).

---

## Part A – Legal & Courtesy Region Detection [20 pts]

Train an object detector on the 1,800 check images using the provided YOLO bboxes.

- **Input**: full check image.
- **Output**: `{check_name} {bbox courtesy_amount} {bbox legal_amount}` per check.
- **Metrics**:
  - `Accuracy@t = #(samples with IoU ≥ t) / N`, evaluated at `t ∈ {0.50, 0.75, 0.90}`.
  - `Mean IoU = (1/N) · Σ IoU_i`.

## Part B – Courtesy Amount Recognition [35 pts]

Sequence model that decodes the digit string from the cropped courtesy patch produced by Part A.

- **Input**: courtesy amount image patch.
- **Output**: `{check_name} {digit sequence with no special characters}`.
- **Metrics**:
  1. Digit-level accuracy: `Accuracy(%) = (1 − (I + D + S) / N) × 100` where `I/D/S` are insertions/deletions/substitutions vs. ground truth and `N` is the total number of digits.
  2. % of amounts with **0** errors.
  3. % of amounts with **exactly 1** error.
  4. % of amounts with **≥ 2** errors.

## Part C – Legal Amount Recognition [35 pts]

Deep model that decodes the Arabic legal-amount text from the cropped legal patch produced by Part A.

- **Input**: legal amount image patch.
- **Output**: `{check_name} {sequence of characters/words}`.
- **Metrics**: `CER` and `WER`, both computed as `(I + D + S) / N × 100` (note: this is the **error rate** form, not the accuracy form used in Part B).

## Part D – Final Verification [10 pts]

Rule-based script that converts the recognised legal amount to digits and compares against the recognised courtesy amount.

- Match → verified.
- Mismatch → verification fails.
- **Bonus**: mutually refine courtesy and legal predictions to lift end-to-end accuracy.

---

## Submission

Code + project report. The report must cover:

- Problem definition
- Dataset
- Methodology
- Experiments and results
- Discussion (including error analysis)
- Conclusions (including limitations)

Section ordering is flexible.

---

## Inventory snapshot (recorded 2026-05-09)

| Folder | Count | Notes |
| --- | --- | --- |
| `CheckImages/` | 1,800 `.tif` | Train/val pool. Licensed. |
| `CheckImages-Test/` | 600 `.tif` | Hidden labels; final eval. |
| `NLP-Project/BoundingBoxes/` | 1,799 `.txt` | Missing label for `ac00048.tif`. |
| `NLP-Project/CourtesyAmounts_raw/` | 21 batch files | Missing `101-201`, `404-504`, `1010-1110`. |
| `NLP-Project/CourtesyAmounts/` | 24 batch files | Tokenised; full coverage. |
| `NLP-Project/LegalAmounts_raw_text/` | 24 batch files | Full coverage. |
| `NLP-Project/LegalAmounts_tokenized/` | 24 batch files | BiDi-wrapped. |

Inconsistencies above are flagged by `scripts/check_dataset.py`.
