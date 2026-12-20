# Courtesy CRNN Failure Analysis

## Symptom

The 80-epoch cloud-trained courtesy CRNN (`runs/courtesy/full/best.pt`)
emits the constant string `"1000"` for every input regardless of image
content. On the 149-sample validation set the digit-level error rate
is 0.669 (digit accuracy 0.331), with 81.9% of samples scoring ≥2
edit-distance errors and only 2 samples scoring zero – those two being
the val records whose ground-truth amount happens to be `"1000"`. The
`eval_val_gt` and `eval_val_predicted` reports under `runs/courtesy/full/`
are byte-identical, confirming the failure is not a crop-pipeline
artefact: GT-cropped and detector-cropped patches both produce the same
constant output.

Reproducing locally on CPU against the 16-sample smoke manifest
yielded `"1000"` × 16 from the cloud checkpoint, ruling out the cloud
environment as the cause.

## Diagnostic methodology

- Forward-pass input invariance check on two contrasting samples
  (`ac00065`, ref `"28445"`, real width 140 px; `ac01598`, ref `"400"`,
  real width 46 px). Per-layer L2 distance between the two samples'
  activations.
- CNN feature-map variance over content vs padding regions on a
  sample with real_width 82 padded to 512.
- LSTM weight-norm comparison: trained checkpoint vs fresh init,
  per-layer `weight_ih` and `weight_hh` Frobenius norms.
- Training-trajectory comparison against the working
  `legal_crnn_character` model from the same campaign.
- Padding-distribution comparison: real_width quartiles for the
  courtesy training set vs the legal-character training set.
- CTC plumbing review: side-by-side of `train_courtesy.py` and
  `train_legal.py` (CRNN-character path).
- Hypothesis-driven 10-epoch CPU smoke retrains testing four
  candidate fixes in sequence:
  1. `weight_decay` 0 → 1e-4
  2. Geometry bump (H 32 → 64, W 256 → 512) via adaptive max-pool
     in the CRNN head
  3. Per-sample CTC `input_lengths` derived from `image_widths`
  4. Classifier `bias[BLANK]` initialised to −2.0 to suppress the
     all-blank attractor

## Findings

**1. The collapse is at the LSTM, not the CNN.** With
non-trivially-different inputs the CNN feature-maps differed (per-step
L2 mean 6.42, max 48.6 over the (T,1,512) feature map), but the LSTM
output was bit-identical (per-step L2 mean ≈ 1×10⁻⁶, cosine similarity
1.000). The LSTM has converged to an input-independent emission. The
weight signature confirms it: `weight_ih_l0` ended +1.4% over fresh
init while `weight_hh_l1` grew +54% (18.47 → 28.44). The LSTM's
recurrent dynamics dominated over its input pathway during training.

**2. Padding is a strong amplifier.** The courtesy training set has
median real-content width 221 px out of a 512 padded width – 57%
padding by frame count, vs only 4% for the working `legal_crnn_character`
training set (median real width 1283 of 1340). On a representative
courtesy sample (real width 82 padded to 512), the CNN produces 95
consecutive bit-identical 512-dim feature vectors over the padding
region – frame-to-frame L2 of literal 0.000000 from t=27 to t=121.
For 84% of the LSTM's input timesteps, the input is the same vector;
the only winning strategy under CTC's blank-friendly objective is to
emit blank everywhere except a few canonical positions, which yields
a constant-string output.

**3. Each individual fix moves the trajectory but does not break the
attractor.** Across the four 10-epoch smoke retrains, the train-loss
ep2→ep10 drop improved monotonically from −0.033 (cloud baseline)
through −0.050 (WD), −0.064 (geometry), −0.081 (input_lengths) to
−0.082 (blank-bias). None crossed the −0.1 threshold a working model
would clear in 10 epochs; `weight_ih_l0` growth was +1.4-1.5% in every
run. Inference on the 16-sample smoke set: `"1000"` × 16 (cloud),
`"100"` × 16 (input_lengths fix shrinks the canonical string by one
digit because per-sample CTC discounts shorter samples' loss
contribution from the padded tail), `"1000"` × 16 again (blank-bias
forces one extra non-blank emission). The model robustly finds a
content-independent fixed point.

## What was ruled out

- **Architectural disconnect.** `forward()` is clean: no `.detach()`,
  no `no_grad()`, no shape mis-permutation. Tensor flow from CNN
  through LSTM is gradient-connected. The LSTM convention
  (`batch_first=False`, input shape `(T, B, C)`) matches the data.
- **Data imbalance toward `"1000"`.** Only 25/1341 (1.86%) of training
  labels are exactly `"1000"`; it is the third most common label, not
  dominant. The model picks `"1000"` because its modal length (4
  digits) and digit content (heavy on `0`) minimise CTC loss when
  emission is content-free, not because the dataset oversamples it.
- **CTC plumbing parity.** `nn.CTCLoss(blank=…, zero_infinity=True)`,
  `log_softmax(dim=-1)`, target packing and grad-clip all match
  bit-for-bit between `train_courtesy.py` and `train_legal.py`'s
  CRNN-character path. The working legal model uses identical
  primitives.
- **Optimizer / LR / grad-clip differences.** Both models use AdamW,
  `lr=1e-3`, `grad_clip=5.0`. Both training scripts silently ignore
  the `scheduler:` and `warmup_epochs:` config fields equally – a
  project-wide gap, but not a courtesy-specific differential.

## What we believe is happening

A unified mechanism explains every observation. At init the
classifier biases are zero, so blank has the same prior as any digit
class; under CTC the trivial all-blank emission has the lowest
expected loss because it incurs only deletion penalties (vs the
mixed I+D+S of any digit emission that is not perfectly aligned).
The optimiser's first move is to drive blank confidence up everywhere,
which it accomplishes within one epoch – explaining the ~1.0 drop in
train_loss between epoch 1 and epoch 2 across every run. From there
the model is in a basin where digit emission must be input-conditioned
to lower the loss further. But over 84% of the LSTM's input timesteps
the CNN feature is bit-identical (the padded tail), so the
input-dependent gradient signal is starved; the LSTM consolidates its
own recurrence (weight_hh growth) to traverse the constant-input
region, and the output settles on a content-free canonical short
string at fixed positions over the content frames. The result is a
locally optimal degenerate solution that no single isolated
intervention escapes.

`legal_crnn_character` is in the same architectural family but does
not collapse, because it has 12.8% mean padding (vs 54.9% for
courtesy), 335-frame T axis (vs 63), and a richer character vocab
that makes the all-blank prior less attractive.

## Defensive changes shipped

Three small commits live on `session/courtesy-defensive-fixes` for
review. None on their own resolves the collapse; together they bring
courtesy in line with the working `legal_crnn_character` baseline and
remove geometry brittleness.

- `fix(part-b): use per-sample CTC input_lengths in courtesy training`
  – derive `input_lengths` from `image_widths` via the CNN's 4× width
  stride, so CTC ignores the uniform-white padded tail. Largest
  trajectory improvement of the four interventions (ep2→ep10 drop
  from −0.033 to −0.081).
- `refactor(part-b): replace H=1 assert with adaptive_max_pool in CRNN`
  – courtesy CRNN was hard-locked to H=32 by the post-CNN H==1 assert.
  Adaptive max-pool over the residual height channel makes it accept
  any H ≥ 32 without changing numerics for the H=32 case (existing
  checkpoints load and produce bit-identical outputs).
- `chore(part-b): add CTC-stability defaults (weight_decay, blank-bias)`
  – `weight_decay` 0 → 1e-4 matches `legal_crnn_character`. Classifier
  `bias[BLANK]` init to −2.0 suppresses the all-blank attractor at
  epoch 0 (~1% prior vs ~7% uniform).

## Open paths not pursued

- **Port to the `legal_crnn_character` architecture.** The legal-char
  CNN has 6 height-halvings (vs courtesy's 4), 4 height-only pooling
  stages, and BatchNorm after every conv; combined with a higher
  `image_height` it produces richer features at the LSTM input. Path
  to fix: subclass / parameterise the existing courtesy CRNN to
  accept the deeper backbone, retrain. ~2-4 hours adapting tokenizer
  and dataset edges; the recipe itself is proven.
- **Curriculum / strong augmentation** to disrupt the early
  blank-attractor. CutMix or width-jittering would force input
  variation across timesteps in ways aspect-preserving augmentations
  do not.
- **Aspect-preserving resize** so digit content fills `max_width`
  rather than averaging 43% of the frame budget. Either change the
  preprocessing to scale by width (with fixed aspect) or pre-bucket
  the dataset by width and use bucket-batched training.
- **Per-batch bucket batching.** Group samples by similar real_width
  so each batch shares a tight T-axis usage, eliminating
  inter-sample padding variance and letting CTC see consistent
  timestep semantics.
- **Longer smoke** (40-80 epochs) of the full fix stack
  (WD + input_lengths + blank-bias) to test whether 10 epochs is
  genuinely too short for the LSTM to escape, vs the attractor being
  permanent under these settings.

## Impact on report

The legal pipeline carries forward via `legal_crnn_character` (CER
0.18 on predicted crops, paper-aligned target met). The courtesy
pipeline is documented as a known issue with a complete diagnostic
record: symptom, mechanism, attempted mitigations and their
quantitative outcomes, and an ordered list of unpursued paths. The
defensive changes on `session/courtesy-defensive-fixes` align the
courtesy training pipeline with the working baseline and fix the
geometry brittleness, but are not enough on their own to recover
courtesy accuracy. Part B grading depends on how the rubric weighs a
documented non-working component with a complete failure analysis vs
an undiagnosed failure.

## Resolution

After documenting the failure analysis above, we ported the working
`CRNN-character` architecture from the legal recognizer to courtesy as a
final intervention (commits `5aa2d5f`–`71f67d3` on
`session/courtesy-character-port`). The port mirrors
`LegalCRNNCharacter`'s six-stage CNN at H=140 input, swaps in a 14-class
`CharacterCourtesyTokenizer` (digits 0–9 plus `.` and `/`), and inherits the
defensive fixes from `session/courtesy-defensive-fixes`: per-sample CTC
`input_lengths`, classifier blank-logit bias initialized to −2.0, and
weight decay `1e-4`.

A 10-epoch CPU smoke retrain produced varied content-dependent output
(5/5 unique hypotheses, 2/5 exact match) and broke the
constant-emission attractor decisively: `|W_ih_l0|` grew +18% from
fresh-init vs the +1.4% seen in all five prior interventions. The
trajectory shape changed from "plateau at train_loss ≈ 2.29" to "smooth
descent past 0.30 by epoch 10."

A second cloud campaign (vast.ai, single GPU, ~1 hour, $0.50) trained
the architecture for 100 epochs and re-ran the pipeline against the
new courtesy checkpoint and the existing `legal_crnn_character`
checkpoint. Final metrics on the 149-sample validation set:

| Metric              | Cloud baseline (collapsed) | CRNN-character (resolution) |
| ------------------- | -------------------------- | --------------------------- |
| digit_accuracy (GT) | 0.331                      | **0.947**                   |
| digit_accuracy (predicted) | 0.331               | **0.940**                   |
| sequence_accuracy (GT) | 0.013                   | **0.839**                   |
| sequence_accuracy (predicted) | 0.013            | **0.799**                   |
| unique hypotheses   | 1                          | 133 (out of 149)            |

## What the diagnostic process taught

Three structural observations from the five intervention attempts that
preceded the architecture port:

1. **Padding-induced mode collapse is real and amplifies CTC's
   blank-emission attractor**, but is not the *sole* cause of
   collapse. Per-sample `input_lengths` (Step 5d) and blank-bias
   initialization (Step 5e) each marginally improved the trajectory but
   never broke the attractor on their own – and the geometry change
   (H=64) helped by less than expected.
2. **CNN feature richness at the LSTM input matters more than
   regularisation choices.** The four-stage CNN at H=32 produced
   identical-to-six-decimal-places features over 95+ consecutive
   timesteps of white padding. The six-stage CNN at H=140 with
   max_width=768 produces ~120 informative frames and ~70 padding
   frames per sample, and the LSTM actually consumes its input
   (`|W_ih_l0|` growth: from +1.4% to +18% over 10 epochs).
3. **Cross-architecture transfer of a working recipe beats incremental
   fixes once the architecture is the bottleneck.** Each of the five
   single-knob fixes showed real but insufficient progress; switching
   to the architecture proven to work on the harder version of the same
   task (Arabic phrase recognition → digit recognition) resolved the
   failure in one experiment.
