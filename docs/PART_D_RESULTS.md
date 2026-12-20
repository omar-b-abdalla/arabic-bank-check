# Part D – Final Verification Results

Cross-check the courtesy and legal predictions to verify a cheque. The
courtesy side gives a digit string; the legal side gives an Arabic
sentence whose riyal value we must derive deterministically. Both are
converted to halalas (1 / 100 of a riyal) so a single integer equality
covers integer amounts, decimal courtesies, and X/100 fractional legals.

## Components

* `src/checks/verification/words_to_int.py` – pure-Python parser that
  converts a reconstructed Arabic legal string (output of
  `reconstruct_arabic`) to `ParsedAmount(value, fractional, …)`. Lookup
  tables live in `configs/verification/arabic_numerals.yaml`. No model
  inference, no I/O after the YAML loads, fully deterministic.
* `src/checks/verification/verify.py` – `verify(courtesy, legal) →
  VerificationResult` with `match`, `delta_halalas`, both raw values,
  and an `explanations` list the report can quote.
* `src/checks/verification/mutual_improvement.py` – bonus scaffolding
  that scores a candidate digit sequence under the courtesy CTC head
  via the standard CTC forward DP (Graves 2006 §7.1). The orchestration
  plug-in is in `pipeline/run.py`'s mismatch path; the constraint logic
  is unit-tested on synthetic logits.
* `src/checks/pipeline/run.py` – `process_check(image, models)` plus
  `LoadedModels` / `load_models`. Wraps Sessions 2-4 into a single call
  that never raises on a single check; failures degrade gracefully into
  warnings on the result.

## Parser design

The parser is a left-to-right sweep with one-token look-ahead. Three
state variables: `total` (committed multiples of 1000 / 1_000_000),
`segment` (the current 0..999 partial sum being built), and
`last_was_unit` (vestigial, used by older multiplier logic; now mostly
informational).

Token classes (in lookup order):

1. **Framing words** (`ريال`, `فقط`, `لا`, `غير`, `وقدره`, `هلله`, plus
   sub-token leftovers `ر`, `يا`, `ل`, `أ`, `لف`, `آ`) – skip silently.
2. **Conjunctions** (`و`) – skip.
3. **Hundreds** (`مائة`, `ثلاثمائة`, …) – `segment += value`.
4. **Tens** (`عشرون`, `ثلاثون`, …) – `segment += value`.
5. **Units** (`واحد`, `ثلاثة`, …) – `segment += value`.
6. **Thousands singular** (`ألف`, `ألفاً`) – `total += segment * 1000`
   when `segment > 0`, else `total += 1000`.
7. **Thousands dual** (`ألفان`, `ألفين`) – `total += segment + 2000`.
8. **Thousands plural** (`آلاف`) – `total += (segment or 1) * 1000`.
9. **Millions** – analogous.
10. **Bare integer** (digit fragment) – `segment += int(tok)`.

Anything else triggers a warning and a small confidence drop. A bare
`X/Y` token is split out before the sweep and surfaces as
`ParsedAmount.fractional`.

## Verifier design

Both sides convert to halalas:

* Courtesy `"1500"`    → `1500 * 100 = 150_000`.
* Courtesy `"1500.50"` → `150_050`.
* Legal `value=1500, fractional=None`     → `150_000`.
* Legal `value=1500, fractional=(50,100)` → `150_050`.

`match` ⇔ both halala counts are equal AND positive. Partial-empty
inputs are surfaced as `match=False, explanations=[..., UNDETERMINED]`
so the report can distinguish them from genuine mismatches.

## Tests

* **30+ hand-crafted parser cases** in
  `tests/verification/test_words_to_int.py` covering: leading `و`,
  framing combinations (`فقط ... لا غير`, `وقدره ...`), fractions
  (`X/100` and `٦٤⁄١٠٠`), missing units (`ألف فقط`), mixed forms
  (`ألف و خمسة هلله` keeps `هلله` as framing), hamza variants (`ألف`
  vs `الف` vs `ألفاً`), large amounts (`خمسون ألف`, `مائة ألف`).
* **Verifier round-trip** in `tests/verification/test_verify.py`
  including 6 hand-paired (courtesy, legal) tuples drawn from the
  Arabic tens/hundreds/thousands shapes.
* **Mutual improvement** in `tests/verification/test_mutual_improvement.py`
  exercising the CTC forward DP on synthetic peaked log-prob matrices:
  aligned target ⇒ near-zero log-prob, disagreeing target ⇒ large
  negative log-prob, too-short input ⇒ `-inf`, decimal/fraction targets
  reachable.

## Smoke

`bash scripts/smoke_e2e.sh` runs the full pipeline on the 16 smoke
checks using Sessions 2-4 smoke checkpoints. Quality is bad because the
checkpoints themselves are 2-epoch sanity runs; what we lock in is:

* `runs/pipeline/smoke/predictions.json` exists with **16 entries**.
* Each entry has `detection`, `courtesy`, `legal`, `verification` keys
  (the last is `null` only when both sides are empty).
* Per-check PNGs land in `runs/pipeline/smoke/viz/`.

## Real run

```bash
uv run python scripts/run_pipeline.py \
    --manifest data/manifests/val.txt \
    --checkpoint-detection runs/detection/full/weights/best.pt \
    --checkpoint-courtesy  runs/courtesy/full/best.pt \
    --checkpoint-legal     runs/legal/full/best.pt \
    --out runs/pipeline/val
```

## Results

**TBD after the cloud campaign.** The cloud script will run the
pipeline twice: once with predicted crops (the assignment metric) and
once with GT crops (the recogniser ceiling). The gap between them is
itself the diagnostic the report's discussion section will lean on.
