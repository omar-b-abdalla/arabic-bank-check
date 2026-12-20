---
title: "Arabic Bank Check Amount Extraction and Processing"
subtitle: "ICS 472 – Natural Language Processing – Term Project"
author:
  - "Omar Abdalla"
  - "Rashed"
date: "May 2026"
institute: "Information and Computer Science Department, KFUPM"
course-instructor: "Dr. Irfan Ahmad"
course-section: "ICS 472 – Section 01/F11 – Term 252"
abstract: |
  We present an end-to-end pipeline for Arabic bank check amount
  verification on the CENPARMI corpus, covering detection,
  courtesy and legal amount recognition, and rule-based numeric
  verification. The pipeline reaches accuracy@0.5 of 0.953 and
  mean IoU of 0.808 for detection, digit accuracy of 0.940 for
  courtesy recognition on detector-predicted crops, and a
  reconstructed CER of 0.177 for legal recognition. Beyond the
  headline metrics, two engineering findings carry the report's
  substance. First, the original courtesy CRNN exhibited a
  constant-emission training collapse driven by padding-induced
  input invariance interacting with the CTC blank-emission
  attractor; five single-knob interventions improved the
  trajectory without breaking the attractor, and a sixth
  intervention (a port to a deeper CNN with height-only pooling
  stages, transferred from the working legal CRNN-character)
  resolved it, lifting digit accuracy from 0.331 to 0.940.
  Second, mutual improvement as designed treats the legal-parsed
  integer as authoritative; a true-positive vs. false-positive
  decomposition against ground truth on the validation set shows
  that at our legal CER of 0.177 mutual improvement is
  net-harmful, propagating legal errors into the courtesy
  prediction and inflating verifier match counts with values
  that disagree with ground truth. We document the finding as
  an engineering judgment and recommend a confidence-gated MI
  redesign as future work.
titlepage: true
toc: true
toc-own-page: true
number-sections: true
papersize: a4
fontsize: 11pt
linestretch: 1.15
geometry: "margin=1in"
mainfont: "Times New Roman"
figureTitle: "Figure"
tableTitle: "Table"
figPrefix: "Figure"
tblPrefix: "Table"
secPrefix: "Section"
header-includes: |
  \usepackage{polyglossia}
  \setmainlanguage{english}
  \setotherlanguage{arabic}
  \newfontfamily\arabicfont[Script=Arabic]{Amiri}
---

# Introduction

Arabic bank checks carry the payable amount in two redundant forms.
The legal amount is written in Arabic number words (e.g.
[خمسة آلاف ريال]{lang=ar}, 'five thousand riyals'). The courtesy amount is
written as digits in Arabic-Indic or ASCII script. The redundancy
exists to catch transcription errors at the source: a human teller
validates a check by reading both fields and confirming they encode
the same value. Automating this verification end to end requires
four coupled subsystems: localising the two amount regions on the
check image, recognising the digit sequence from the courtesy crop,
recognising the Arabic word sequence from the legal crop, and
converting the recognised legal phrase to an integer for numeric
comparison against the courtesy.

![End-to-end system overview. A YOLOv8s detector locates the legal
and courtesy regions. A CRNN-character recogniser decodes each.
The legal character stream is snapped to canonical Arabic number
tokens via fuzzy phrase reconstruction and then converted to an
integer by the `words_to_int` parser. The verifier compares the
two amounts. The mutual-improvement loop (dashed) was evaluated
and disabled by default; see Section 6.4.](figures/fig_pipeline_diagram.png){#fig:pipeline width=78%}

We address this problem on the CENPARMI Arabic check corpus
introduced by [@al_ohali_2003]. We frame the work as four coupled
subsystems (detection, courtesy recognition, legal recognition,
and verification), with evaluation against the metrics specified
in the project requirements. Our reference for system shape is
[@check_paper_2024], who propose a CNN+BiLSTM pipeline for the
same end-to-end task on the same dataset. We diverge from that
work in two material ways. First, our legal recogniser is
character-level rather than word-level, paired with a downstream
fuzzy phrase reconstructor that snaps the character output back to
canonical Arabic number words before the verifier consumes it; we
adopt this design after a transformer trained on a sub-token
vocabulary underperforms the character-level recogniser on this
corpus (Section 6.2). Second, we implement and evaluate the bonus
mutual-improvement (MI) task, and find that under the legal
character error rate produced by our system (CER ≈ 0.18) MI is
structurally net-harmful: it propagates the weaker of the two
signals to overwrite the stronger one. The empirical decomposition
is in Section 6.4.

Our contributions are practical and diagnostic rather than novel.
We deliver a working end-to-end pipeline that meets the metric
targets on Parts A and B and reaches a usable error rate on Part C.
Beyond the headline numbers, two engineering narratives carry the
report's substance. First, the courtesy recogniser exhibited a
constant-emission training collapse in its initial form. The
diagnostic process we ran on this failure (Section 6.1) traced it
to a padding-induced attractor in the CTC objective and resolved
it by porting the architecture from the working legal recogniser,
lifting digit accuracy from 0.33 to 0.94 on the validation set.
Second, the verifier integration revealed a structural failure
mode in mutual improvement under non-trivial legal character error
rate. We document this with a true-positive vs. false-positive
decomposition against ground truth (Section 6.4), and present the
finding as an engineering judgment rather than a claimed bonus.

The remainder of the report proceeds as follows. Section 2
describes the dataset and our preprocessing pipeline. Section 3
specifies the end-to-end system and how its four subsystems
compose. Section 4 covers methodology for each subsystem in a
reproducible form. Section 5 presents quantitative results against
the metrics defined in the project requirements. Section 6 is
where the engineering content concentrates: the two diagnostic
narratives above, the legal transformer's underperformance and the
structural argument for its sub-token vocabulary mismatch, and the
verifier and MI evaluation. Section 7 concludes with limitations
and unpursued paths. The full failure analyses underlying Sections
6.1 and 6.4 are also versioned in the source tree under
`docs/COURTESY_FAILURE_ANALYSIS.md` for reproducibility.

# Dataset

We use the CENPARMI Arabic check corpus [@al_ohali_2003], sourced
from real personal checks issued through Alrajhi Bank in Riyadh
between 1998 and 2003. The corpus captures the handwriting
variability that arises in production banking: pen-stain noise,
bank-stamp overlap, ASCII versus Arabic-Indic digits within the
same field, fractional amounts written with a forward slash (e.g.
`64/100` for halalas), and the routine framing words ([ريال]{lang=ar}, [لا غير]{lang=ar})
that appear around the legal phrase. The dataset is
licensed; the raw `.tif` files and their associated ground-truth
annotations are excluded from the public repository.

The corpus is distributed in two halves: a training-and-validation
pool of 1,800 check images (`CheckImages/`, ids `ac00000`
through `ac01010` with gaps) and a held-out test set of 600 check
images (`CheckImages-Test/`, ids `ac03000` through `ac03599`)
whose ground-truth labels are not released to students. We further
split the training pool into 1,341 training ids and 149 validation
ids via deterministic random sampling with a fixed seed. The
manifests for each tier live under `data/manifests/`; the split
counts and their source annotations are summarised in @tbl:splits.

Table: Dataset splits and annotation coverage. The bounding-box gap
and the three missing courtesy-raw batches are documented and
handled by `scripts/check_dataset.py`. {#tbl:splits}

  Tier        Ids   Bbox    Courtesy raw   Courtesy tokenised   Legal raw   Legal tokenised
  ---------  -----  -----   ------------   ------------------   ---------   ----------------
  Train      1,341  1,340          1,123                1,341       1,341             1,341
  Val          149    149            142                  149         149               149
  Test         600    n/a            n/a                  n/a         n/a               n/a
  Total      2,090  1,489          1,265                1,490       1,490             1,490

The bounding-box annotations used for Part A are not part of the
original CENPARMI release; CENPARMI ships only the check images
and their amount transcriptions. The cohort produced the
bounding-box annotations as a class-wide effort using CVAT
(cvat.ai), with each student labelling an assigned portion of
the training pool and performing a second pass of manual
verification on their own crops. The authors of this report
contributed annotations to that effort.

For Part A (detection), each check carries a YOLO-format
bounding-box annotation listing the legal- and courtesy-amount
regions: `<class_id> <x_center> <y_center> <width> <height>`, all
four geometry values normalised to $[0, 1]$. Class ids are fixed
across the cohort: `0` for `legal_amount`, `1` for
`courtesy_amount`. One image (`ac00048.tif`) has no bounding-box
file and is dropped from the detection training set. For Part B
(courtesy recognition), the ground-truth amount is a digit string
with optional decimal point (e.g. `5573.75`) and an optional
fractional component written as `X/Y` for sub-riyal halalas. The
courtesy tokenisation is fixed: a padding token `10` at both ends
of the sequence, digits `0` through `9`, and the literal `.`. For
Part C (legal recognition), the ground truth is the legal amount
transcribed in full Arabic words (no per-character or
per-grapheme splitting); the tokenised legal vocabulary contains
around 130 distinct entries (digit names, multiplier names such as
[ألف]{lang=ar} and [آلاف]{lang=ar}, and currency framing words such as [ريال]{lang=ar} and [لا غير]{lang=ar}).

*(The figure of a sample check with the detected regions is left out of this public copy: the check images belong to the licensed CENPARMI dataset.)*

Annotation coverage is not uniform across the pool. The courtesy
`_raw` text files, which provide the source-of-truth integer
strings used to derive the tokenised courtesy sequences, cover
1,497 of 1,800 check ids; three batches (`101`–`201`, `404`–`504`,
`1010`–`1110`) are absent. The corresponding tokenised courtesy
file covers 1,799 of 1,800 (only `ac00048` missing). For check ids
in the raw-coverage gaps, we derive the courtesy ground truth at
runtime from the tokenised stream rather than the raw digit
string, which suffices for Part B's CTC training. Legal
annotations (both raw text and tokenised forms) cover 1,799 of
1,800. The full coverage matrix is generated by
`scripts/check_dataset.py` and stored at
`data/manifests/audit_report.csv`; the row totals in @tbl:splits reflect that file.

The preprocessing pipeline diverges between the three tasks. For
detection, we use YOLOv8s [@varghese_2024] with input size 1,280
and modest aspect-preserving augmentation: HSV-value jitter
(0.2), translation jitter (0.05), and scale jitter (0.3). We
disable mosaic, mixup, flip, and rotation augmentations, because
the spatial layout of the check carries a class signal (the
courtesy field is consistently to the right of the legal field in
this corpus) and flips would corrupt that prior. For recognition
(Parts B and C), each detected crop is converted to grayscale,
resized with aspect preserved to a target height of 140 pixels
(matching the six-stage CNN's pool chain; see Section 4.2 and
4.3), then right-padded with white (pixel value 1.0) to a fixed
maximum width: 768 for courtesy crops and 1,340 for legal crops.
The maximum widths are chosen so the 99th-percentile training
crop fits without horizontal squeeze. Augmentation is light:
small affine perturbations that preserve digit and word order, no
rotation beyond two degrees.

# System Architecture

The end-to-end pipeline composes four subsystems that the report's
remaining methodology and analysis sections discuss individually
(@fig:pipeline). At inference time the four subsystems run
sequentially over a single check image and emit a verifier verdict
plus enough intermediate state for downstream auditing. The
sequential structure is dictated by the data dependencies: every
later subsystem consumes the previous subsystem's output, and the
verifier's parse depends on both recognition outputs.

Inputs and outputs at each interface are concrete and serialisable.
The detector accepts a single 1280-pixel-wide RGB check image and
emits two bounding-box predictions (one per amount class) with
confidence scores. The crop extractor consumes these boxes and
emits two grayscale image patches, resized and padded according
to the geometry described in Section 2. The courtesy recogniser
consumes the courtesy crop and emits a digit string with optional
decimal and fractional components. The legal recogniser consumes
the legal crop and emits a stream of Arabic characters that the
fuzzy phrase reconstructor (Section 4.4) snaps to a sequence of
canonical Arabic number tokens. The verifier consumes the courtesy
digit string and the canonical legal token sequence, parses both
into integer riyal values, and emits a match/mismatch verdict with
a halalas-resolution delta and an explanation trace.

Three design decisions shape the system and warrant brief
justification here. First, both recognisers share the same
CRNN-character architecture. The original Part B design used a
shallower CRNN and the original Part C design used a transformer
encoder-decoder over a sub-token vocabulary; both were replaced by
the CRNN-character architecture during the course of the project,
courtesy because of an outright training collapse (Section 6.1)
and legal because the transformer underperformed its CRNN-character
ablation on this corpus (Section 6.2). Reusing one architecture
across both recognition tasks simplifies the codebase, sharing
loaders, training scripts, and CTC plumbing. Second, fuzzy phrase
reconstruction is a separate post-processing layer between the
legal recogniser and the verifier rather than a learned component
integrated into the recogniser itself. Keeping it separate
preserves the verifier as the canonical, well-tested arbitration
component: changes to fuzzy matching cannot accidentally alter the
verification semantics. Third, mutual improvement is implemented
and benchmarked but disabled by default in the headline pipeline
run. The empirical reasoning behind this choice is presented in
Section 6.4.

The full implementation lives under `src/checks/` with one Python
subpackage per subsystem and a thin pipeline driver
(`scripts/run_pipeline.py`) that wires the four together. Each
subsystem also has its own training driver, evaluation driver, and
unit-test suite. The per-part design notes are versioned in
`docs/PART_A_RESULTS.md`, `docs/PART_B_RESULTS.md`,
`docs/PART_C_RESULTS.md`, and `docs/PART_D_RESULTS.md`.

# Methods

## Detection

We fine-tune the YOLOv8s [@varghese_2024] pretrained checkpoint
shipped by Ultralytics for the two-class detection task. The choice
of the small `s` variant balances inference cost against the
detection task's modest difficulty (the two amount fields are
spatially well-separated and visually distinct from check
background) and tracks the reference paper's pipeline shape.

Training uses SGD with `lr0=0.01`, momentum 0.937, weight decay
$5 \times 10^{-4}$, and 100 epochs at batch size 16 on a single
NVIDIA RTX 4090. Inputs are resized to 1280 pixels. Augmentation
follows the rationale outlined in Section 2: HSV-value jitter
(0.2), translation jitter (0.05), and scale jitter (0.3); no
mosaic, mixup, flip, or rotation. The full Ultralytics
configuration is reproduced in `runs/detection/full/args.yaml` on
the cloud-results branch. Total training wall-clock was 30
minutes.

Inference is single-image and produces, for each class, the
highest-confidence box at default IoU thresholds (`conf=0.25`,
`iou=0.7`). Down-stream consumers receive the full set of
predicted boxes including their confidence scores; the pipeline
driver selects the per-class top-1 prediction for crop extraction.

## Courtesy Amount Recognition

The final courtesy recogniser is a character-level CRNN with a CTC
output head (@fig:courtesy_arch). The architecture is the
result of porting the working legal CRNN-character design back to
the courtesy task after the original courtesy CRNN exhibited a
training collapse; the diagnostic story leading to this choice is
in Section 6.1. This subsection specifies the production
architecture as a reproducible build.

![Courtesy CRNN-character architecture. Six convolutional stages
reduce the input height from 140 to 2, growing channels 1 → 64 →
128 → 256 → 256 → 512 → 512. The first two MaxPool stages halve
both height and width; stages 3 through 6 halve only height,
preserving the time axis the CTC head will sweep over. A final
2×2 unpadded conv compresses height to 1. The feature map is then
reshaped to (T, B, 512) and fed to a two-layer BiLSTM with hidden
size 256. The linear classifier emits 15 classes (14 vocab plus
one CTC blank).](figures/fig_courtesy_crnn_char_arch.png){#fig:courtesy_arch width=68%}

The CNN backbone follows the channel-and-pool schedule shown in
@fig:courtesy_arch. Every conv is followed by BatchNorm and
ReLU. The first two pooling stages use a $2 \times 2$ kernel to
halve both height and width; stages 3 through 6 use a $2 \times 1$
kernel, halving height while preserving the width axis. After six
pool stages the feature map height has reduced from 140 to 2, and
a final $2 \times 2$ conv with no padding squeezes the height to 1.
The feature map is then squeezed and permuted to shape $(T, B, C)$
with $T = W/4 - 1$ and $C = 512$, ready for the recurrent head.

The recurrent head is a two-layer BiLSTM with hidden size 256 and
dropout 0.1 between the LSTM layers, followed by a linear
classifier that projects the $512$-dimensional bidirectional
output to the 15-class output space. The classifier's blank-logit
bias is initialised to $-2.0$ rather than zero, which suppresses
the all-blank emission attractor at the first epoch and was one
of the defensive interventions retained from the diagnostic
process (Section 6.1).

The vocabulary contains 14 entries: digits `0` through `9`, the
literal `.`, the literal `/`, and the two special tokens `<pad>`
and `<unk>`. The CTC blank is appended as a 15th class on the
output head only (it does not appear in the tokenised target
sequence). The CTC loss uses per-sample `input_lengths` derived
from the input crop's real width before padding, so CTC ignores
the uniform-white padded tail of short samples; this avoids the
inflated effective context length that drove the collapse in the
baseline (Section 6.1).

Training uses AdamW with `lr=1e-3`, weight decay $10^{-4}$, batch
size 32, gradient clipping at norm 5.0, and 100 epochs with
early-stopping patience 30. The same NVIDIA RTX 4090 produces a
trained checkpoint in approximately ten minutes. Augmentation is
light: aspect-preserving resize and right-padding to width 768,
with small affine perturbations (translation up to two pixels,
no rotation beyond two degrees) that do not reorder digit
content.

## Legal Amount Recognition

We trained three architectures for the Part C task: a
transformer encoder-decoder over a sub-token vocabulary
(the brief's primary recommendation), a CRNN encoder paired with
the same sub-token decoder (an ablation that isolates the
recurrent-vs-attentional question while holding the target
vocabulary fixed), and a character-level CRNN with a CTC head
(structurally identical to the courtesy recogniser of Section
4.2 with a wider input and a larger character vocabulary). The
character-level model serves as the production component in the
end-to-end pipeline; the other two carry the comparative
analysis in Section 6.2.

The transformer follows the standard encoder-decoder shape from
[@vaswani_2017]: an image-feature CNN encoder produces a sequence
of patch embeddings consumed by a transformer encoder (4 layers,
8 heads, model dimension 256, feed-forward dimension 1024,
dropout 0.10), followed by a transformer decoder of the same
depth that autoregressively generates a sequence of Arabic
sub-token ids. The sub-token vocabulary contains 132 entries
covering digit names ([واحد]{lang=ar}, [اثنان]{lang=ar}, ..., [عشرة]{lang=ar}), tens ([عشرون]{lang=ar}, ...,
[تسعون]{lang=ar}), hundreds ([مائة]{lang=ar}, ...), thousands and millions multipliers
([ألف]{lang=ar}, [آلاف]{lang=ar}, [مليون]{lang=ar}, ...), and the framing words ([ريال]{lang=ar}, [فقط]{lang=ar}, [لا غير]{lang=ar}).
Training preprocesses each legal crop to 64 pixels of
height and 512 pixels of maximum width, with no horizontal flip.
Optimisation uses AdamW with `lr=3e-4`, weight decay $10^{-4}$,
batch size 24, 4 warmup epochs, label smoothing 0.1, gradient
clipping at norm 1.0, and 100 epochs total.

The CRNN-subword ablation replaces the transformer decoder with
a CTC head over the same 132-entry sub-token vocabulary; the
encoder is the same image-feature backbone followed by a
two-layer BiLSTM (hidden size 256) rather than the transformer
encoder. Training hyperparameters mirror the transformer
configuration above, with the same input height of 64. This
ablation isolates the contribution of the transformer's attention
mechanism by holding the target vocabulary constant: the only
difference from the primary transformer model is the decoder
type.

The CRNN-character production component mirrors Section 4.2's
courtesy architecture verbatim, with three differences. First,
the input crop is 1340 pixels wide rather than 768, because the
median legal crop is substantially wider than the median courtesy
crop. Second, each crop is horizontally flipped before resize and
pad. Arabic naturally reads right-to-left, but the CRNN's CTC
head scans the feature map left-to-right; we flip the crop so the
temporal axis the CTC sweeps over corresponds to natural Arabic
reading order. The flip is a deterministic relabelling that does
not alter visual content; bounding-box conventions on this corpus
are unaffected. Third, the character vocabulary contains 79 entries
spanning the Arabic letter set that appears in the legal phrases,
the conjunction [و]{lang=ar}, and the special tokens. All other
hyperparameters and training details match Section 4.2.

## Verification and Mutual Improvement

The verifier is a pure-Python rule-based parser that converts the
recognised legal phrase to an integer riyal amount and compares
it against the courtesy digit string. The parser
(`src/checks/verification/words_to_int.py`) maintains nine
lookup tables (units, tens, hundreds, thousands singular, dual,
plural, millions singular, dual, plural) loaded from
`configs/verification/arabic_numerals.yaml`, plus a small set of
framing words ([ريال]{lang=ar}, [فقط]{lang=ar}, [لا]{lang=ar}, [غير]{lang=ar}, [وقدره]{lang=ar}, halalas variants) and
conjunctions ([و]{lang=ar}). Input legal phrases are normalised by stripping
BiDi control characters, mapping Arabic-Indic digits to ASCII, and
folding hamza variants ([أ]{lang=ar}, [إ]{lang=ar}, [آ]{lang=ar} → [ا]{lang=ar}). The parser sweeps left to
right over the whitespace-tokenised phrase, accumulating a running
segment for tens-and-hundreds composition, and multiplying out
the segment whenever it hits a thousands or millions
multiplier. The output is a `ParsedAmount` dataclass containing
the integer riyal total, an optional fractional component
parsed from `X/Y` halalas notation, a confidence score that
decays with each unknown token encountered, and lists of
consumed and skipped tokens for downstream auditing.

The fuzzy phrase reconstruction layer
(`src/checks/recognition/legal/phrase_reconstruction.py`) bridges
the CRNN-character output to the verifier's input expectations.
The character recogniser produces a free-form Arabic character
stream that often contains off-by-one substitutions or
deletions; the parser, by design, requires whitespace-tokenised
words drawn from the canonical vocabulary. Reconstruction
operates on each whitespace-separated token in the recogniser's
output: it computes the Levenshtein distance to every entry in
the canonical vocabulary (104 entries, after filtering tokens of
length less than 2 from the YAML source), and snaps the input
token to the closest match if the distance-to-length ratio is at
most $0.34$. Tokens with no close match are dropped. A per-pair
gate skips matches when either the input token or the candidate
vocabulary entry has length less than 2; this prevents single-
character noise from snapping to short canonical tokens. The
canonical vocabulary is read once per process via `lru_cache`.

Mutual improvement (MI) is implemented as an optional post-
processing pass on the verifier output. When the verifier reports
a mismatch, MI re-runs the courtesy CTC decoder with the
legal-parsed integer as a constraint: the decoder selects, among
alignments that produce the legal-parsed digit string, the most
plausible one given the courtesy CTC log-probabilities. If the
constrained alignment's average log-probability is within a
fixed tolerance of the unconstrained greedy alignment, the
constrained output replaces the courtesy text. This procedure
treats the legal phrase as the authoritative signal and uses
the verifier disagreement as a trigger to revisit the courtesy
prediction. The empirical evaluation of this design in Section
6.4 shows that the treatment of legal as authoritative is the
load-bearing assumption and the place where the procedure breaks
down at non-trivial legal CER.

# Experiments and Results

This section reports the quantitative results required by the
project brief: detection accuracy at three IoU thresholds (Part
A), digit-level accuracy and error histograms for courtesy
recognition (Part B), and character/word error rates for legal
recognition (Part C). End-to-end pipeline results and the
mutual-improvement analysis are deferred to Section 6.4, where
the story carries enough engineering nuance to need
side-by-side discussion of the v2 (without phrase
reconstruction) and v3 (with phrase reconstruction) pipelines.

## Detection

Detection performance on the 149-sample validation set is
summarised in @tbl:detection. Both classes are detected
with high precision; the legal-amount class is easier
(`AP=0.991`, `mean IoU=0.84`) than courtesy
(`AP=0.885`, `mean IoU=0.78`), consistent with courtesy boxes
being smaller and therefore more sensitive to small localisation
errors when measured at high IoU thresholds. The overall
`mAP@0.5` is $0.938$ and `acc@0.5` is $0.953$, both well above
the brief's implicit bar for downstream usability.

Table: Detection metrics on the 149-sample validation set.
`acc@t` is the fraction of samples whose predicted box has IoU
at least $t$ with the ground-truth box. `mean IoU` is averaged
over all matched samples. {#tbl:detection}

  Class             mean IoU   acc@0.50   acc@0.75   acc@0.90
  ----------------- --------   --------   --------   --------
  legal_amount         0.84       0.98       0.83       0.33
  courtesy_amount      0.78       0.93       0.69       0.23
  overall              0.81       0.95       0.76       0.28

The precision-recall curve (@fig:detection_pr) is
characteristic of a well-trained two-class detector on this
dataset: both classes maintain precision above 0.9 up to recall
0.9, with the courtesy class falling off slightly earlier than
legal in the high-recall regime. The confusion matrix (@fig:detection_cm) shows diagonal entries of 0.99 (legal) and
0.95 (courtesy) on the per-prediction-normalised view. The
background row shows large normalised values (0.15 for legal,
0.85 for courtesy) that warrant a note: Ultralytics normalises
the confusion matrix per *prediction class* rather than per
*ground-truth class*, so a small absolute count of false-
positive background detections (which produces no class-label
output but does generate boxes) inflates the normalised
fraction for the rarer prediction class. The
load-bearing detection metrics are the per-class AP and overall
mAP, not the background row of the confusion matrix.

![Precision-recall curve for the 149-sample validation set,
generated by Ultralytics. Legal-amount AP $= 0.991$,
courtesy-amount AP $= 0.885$, overall mAP@0.5 $= 0.938$.](figures/fig_detection_pr_curve.png){#fig:detection_pr width=82%}

![Normalised confusion matrix on the validation set. Diagonal
entries (0.99 legal, 0.95 courtesy) reflect per-class detection
accuracy. The background row's large normalised values are an
artifact of Ultralytics' per-prediction normalisation
convention; the load-bearing metric is the per-class AP shown in
@fig:detection_pr.](figures/fig_detection_confusion_matrix.png){#fig:detection_cm width=75%}

## Courtesy Amount Recognition

Courtesy recognition is evaluated on the 149-sample validation
set in two configurations: against ground-truth (GT) cropped
patches (which isolates the recogniser from any detection
error), and against the detector's predicted (PRED) crops
(which captures the realistic end-to-end accuracy a downstream
verifier sees). Results for both the original collapsed baseline
and the final CRNN-character resolution are reported side by
side in @tbl:courtesy. The headline number is
`digit_accuracy = 0.940` on predicted crops post-port, against
a baseline of $0.331$. The brief-mandated error histograms (% of
amounts with 0, 1, or 2-or-more errors) are reported on the
same scale.

Table: Courtesy recognition metrics, baseline vs. resolution,
on GT and predicted crops. The baseline emitted the constant
string `"1000"` for all 149 samples (one distinct hypothesis);
the resolution produces 133 distinct hypotheses. {#tbl:courtesy}

  Metric                  Baseline GT   Baseline PRED   Resolution GT   Resolution PRED
  --------------------    -----------   -------------   -------------   ---------------
  digit_accuracy             0.331          0.331          **0.947**       **0.940**
  sequence_accuracy          0.013          0.013          0.839           0.799
  % with 0 errors            1.3%           1.3%           83.9%           79.9%
  % with exactly 1 error    16.8%          16.8%            9.4%           14.1%
  % with $\geq$ 2 errors    81.9%          81.9%            6.7%            6.0%
  unique hypotheses             1              1            133             133

The collapsed baseline is identical on GT and predicted crops
because the model's emission is content-free: it produces
`"1000"` regardless of the input crop, so the detection-side
crop variation is invisible. The resolution model produces a
tight spread between GT and predicted accuracy (0.947 vs 0.940
digit accuracy), confirming that the upstream detector's crop
quality is good enough that recognition is the bottleneck on
this corpus. The full diagnostic narrative behind the baseline
collapse and the architecture port is in Section 6.1.

## Legal Amount Recognition

Legal recognition is evaluated on the 149-sample validation set
using character error rate (CER) and word error rate (WER) on
the reconstructed Arabic phrase (the model's output after CTC
collapse or autoregressive sub-token decoding, joined with
spaces). Results for all three architectures are reported in
@tbl:legal. The headline number is `reconstructed_cer
= 0.177` for the CRNN-character architecture on GT crops, with a
modest degradation to $0.183$ on predicted crops. The transformer
encoder-decoder achieves a substantially worse $0.739$ CER on the
same evaluation; the CRNN-subword ablation falls between at
$0.537$. The transformer's GT and predicted-crop metrics are
bit-identical to four decimal places (same insertions, deletions,
substitutions, total characters), which is itself a small
diagnostic signal: the transformer's output is effectively
decoupled from its input by the end of training, so cropping
variation produces no measurable change in its predictions.

Table: Legal recognition metrics on the 149-sample validation
set. CER and WER are computed on the reconstructed Arabic
string. All three architectures are trained for 100 epochs with
matched optimisation settings (see Section 4.3). {#tbl:legal}

  Architecture              GT CER   GT WER   PRED CER   PRED WER
  ----------------------    ------   ------   --------   --------
  Transformer (sub-token)    0.739    0.879      0.739      0.879
  CRNN (sub-token)           0.537    0.610      0.526      0.607
  CRNN-character             0.177    0.344      0.183      0.362

The pattern across the three architectures isolates one variable
at a time and produces a clean ordering. The transformer and
CRNN-subword share the same 132-entry sub-token vocabulary and
the same input geometry ($64 \times 512$); they differ only in
the decoder. The transformer's higher CER (0.739 vs 0.537)
indicates that, at this dataset size, the attentional decoder
does not generalise better than the recurrent one on this
target distribution. The CRNN-subword and CRNN-character share
the recurrent decoder and the same training duration; they
differ in target vocabulary (132 sub-tokens vs 79 characters)
and input geometry (64×512 vs 140×1340). The CRNN-character's
substantially lower CER (0.177 vs 0.537) indicates that the
character-level target distribution, with its much denser
per-sample supervision signal, is the load-bearing change. The
structural argument behind both observations is developed in
Section 6.2.

# Error Analysis and Discussion

This section carries the report's substantive engineering content.
Three of the four subsections describe negative-result trajectories
that the headline metrics in Section 5 do not surface: a training
collapse in the original courtesy recogniser that took five
interventions to characterise and a sixth to resolve (Section
6.1), a structural mismatch between the legal CRNN-character's
output format and the verifier's input expectations (Section 6.3),
and a failure mode in mutual improvement that propagates the
weaker of the two recognition signals (Section 6.4). Section 6.2
compares the three legal architectures and develops the
sub-token-vocabulary-mismatch argument that we previewed in
Section 5.3.

## Courtesy Mode Collapse and Architecture Port

The 80-epoch cloud-trained baseline courtesy CRNN emitted the
constant string `"1000"` for every input, producing the
content-free 0.331 digit accuracy reported in @tbl:courtesy
under "Baseline". The `eval_val_gt` and `eval_val_predicted`
reports for the baseline checkpoint are byte-identical,
confirming the failure is not a crop-pipeline artefact:
GT-cropped and detector-cropped patches both produce the same
constant output. Reproducing the baseline locally on CPU
against the 16-sample smoke manifest yielded `"1000"` × 16,
ruling out the cloud environment as the cause.

We approached this by separating the symptom (constant emission)
from possible mechanisms (LSTM weight collapse, CTC blank
attractor, padding-induced input invariance, CNN feature
saturation). Forward-pass diagnostics on two contrasting
samples (one wide, one narrow) showed that the CNN feature-maps
differed substantially between the two inputs (per-step L2
mean 6.4 over a (T, 1, 512) feature map), but the LSTM output
was bit-identical (per-step L2 mean $\approx 10^{-6}$, cosine
similarity 1.000). The collapse was at the LSTM, not the CNN.
The weight-norm signature confirmed it: $|W_{ih,l0}|$ ended
+1.4% over fresh initialisation while $|W_{hh,l1}|$ grew +54%
(18.47 → 28.44), meaning the LSTM's recurrent dynamics dominated
over its input pathway during training.

A structural reason emerged from the data side. The courtesy
training set has a median real-content width of 221 pixels at a
padded width of 512, so 57% of each input crop is uniform white
padding. On a representative sample with real width 82 padded
to 512, the CNN produces 95 consecutive bit-identical 512-
dimensional feature vectors over the padding region: the
frame-to-frame L2 distance is literal $0.000000$ from $t=27$ to
$t=121$. For 84% of the LSTM's input timesteps the input is the
same vector, and CTC's blank-friendly objective gives the model
a straightforward way to minimise loss: emit blank everywhere
except a few canonical positions, which produces a
content-independent fixed point. The legal CRNN-character
trained in the same campaign does not collapse, and the
comparison is informative: legal has only 4.3% median padding
(median real width 1283 of 1340), a 334-frame T axis (vs 63 for
the baseline courtesy CRNN at max_width 256), and a richer 79-class
character vocabulary that makes the all-blank prior less
attractive.

We tested four single-knob fixes in 10-epoch CPU smoke retrains
against the cloud baseline. Each was motivated by a specific
candidate mechanism above. Setting `weight_decay` from 0 to
$10^{-4}$ improved the epoch-2-to-epoch-10 train-loss drop from
$-0.033$ to $-0.050$. Increasing input height from 32 to 64 with
adaptive max-pool improved the drop to $-0.064$. Switching to
per-sample CTC `input_lengths` derived from real crop widths
(so CTC ignores the padded tail) improved the drop to $-0.081$.
Initialising the classifier's blank-logit bias to $-2.0$ to
suppress the all-blank attractor at epoch 0 improved it to
$-0.082$. None crossed the $-0.1$ threshold a working model
would clear in 10 epochs; $|W_{ih,l0}|$ growth was +1.4 to +1.5%
in every run; inference produced `"1000"` × 16 in three of the
four cases and `"100"` × 16 in the fourth (the `input_lengths`
fix shrank the canonical string by one digit because per-sample
CTC discounted shorter samples' contribution from the padded
tail). The model robustly found a content-independent fixed
point regardless of which single knob we turned.

The sixth intervention was an architecture port. The legal
CRNN-character, trained in the same campaign on the same Arabic
character recognition task at a wider input, was not collapsing
and reached `reconstructed_cer = 0.177` on its validation set.
Its CNN backbone is six stages deep with four height-only
pooling stages at H=140 input rather than the courtesy
baseline's four stages at H=32; this produces a feature map
that is richer at the LSTM input and reduces the padding
fraction by widening the time axis. We ported this backbone to
the courtesy task verbatim, keeping the recurrent head, blank
bias, and per-sample input lengths from the prior defensive
fixes, and re-trained on the same 1,341-sample training set for
100 epochs. The 10-epoch CPU smoke produced varied
content-dependent output (5 of 5 unique hypotheses on the smoke
set, 2 of 5 exact match), and the weight signature changed
decisively: $|W_{ih,l0}|$ grew +18% over fresh initialisation
versus +1.4% in every prior run. The training trajectory shape
changed from "plateau at $\text{train\_loss} \approx 2.29$" to
"smooth descent past 0.30 by epoch 10" (@fig:courtesy_trajectory).

![Courtesy recogniser training trajectory, collapsed baseline
(red) vs. CRNN-character resolution (blue). Top: training loss.
Bottom: validation loss. Both axes are log-scaled to keep the
two-orders-of-magnitude difference between the baseline plateau
($\sim 2.2$) and the resolution descent (to $\sim 0.01$) legible
on the same plot.](figures/fig_courtesy_training_trajectory.png){#fig:courtesy_trajectory width=82%}

The final 100-epoch cloud retrain produced the @tbl:courtesy resolution metrics: `digit_accuracy = 0.947` on
GT crops, $0.940$ on predicted, and 133 distinct hypotheses
out of 149 (against the baseline's one). The full diagnostic
record, including the per-intervention quantitative outcomes
and the unpursued paths we identified along the way, is
versioned at `docs/COURTESY_FAILURE_ANALYSIS.md`.

Three structural observations from this process generalise
beyond the immediate task. First, padding-induced mode collapse
is a real phenomenon that amplifies CTC's blank-emission
attractor, but is not its sole cause: every single-knob fix we
tried produced quantitative improvement in the training
trajectory without breaking the attractor. Second, CNN feature
richness at the LSTM input matters more than regularisation
choices on this corpus. The four-stage CNN at H=32 produced
identical-to-six-decimal-places features over 95+ consecutive
timesteps of white padding; the six-stage CNN at H=140 with
max_width=768 produces $\sim 120$ informative frames and
$\sim 70$ padding frames per sample, and the LSTM actually
consumes its input. Third, cross-architecture transfer of a
working recipe beats incremental fixes once the architecture
is the bottleneck. Each of the five single-knob interventions
showed real but insufficient progress; switching to the
architecture proven to work on the harder version of the same
task (Arabic phrase recognition → digit recognition) resolved
the failure in one experiment.

## Legal Transformer Underperformance and Sub-token Vocabulary Mismatch

The legal transformer is the brief's primary recommendation for
Part C, but it underperformed both the CRNN-subword ablation and
the CRNN-character production model on this corpus (@tbl:legal). The training trajectory clarifies the failure mode
(@fig:legal_trajectory): the transformer's training loss
drops from 2.85 to 1.14 over 100 epochs, indicating that it is
learning, but its validation loss starts near 2.0 and climbs
slowly to 2.3 by epoch 100, characteristic of overfitting
against a target distribution where the model can memorise
training patterns that do not generalise. The CRNN-character
shown alongside it on the same plot shows a substantially lower
training-loss floor (0.08 at epoch 100) and a validation loss
that descends to roughly 0.6 and remains stable through to
epoch 100.

![Legal recogniser training trajectory, transformer (red) vs.
CRNN-character (blue). Top: training loss. Bottom: validation
loss. Log-scaled. The transformer's validation loss rises
slowly throughout training; the CRNN-character's converges and
remains stable.](figures/fig_legal_training_trajectory.png){#fig:legal_trajectory width=82%}

The failure mode is not a collapse in the sense of Section 6.1.
The transformer learns the training distribution and produces
varied output; it simply produces the wrong output more often
than the alternatives. We argue this is a sub-token vocabulary
mismatch. The brief specifies word-level legal-amount labels
("no character-level splitting"), and the natural tokenisation
of the resulting target distribution is a 132-entry vocabulary
of digit names, multipliers, and framing words. With 1,341
training samples and a mean of $\sim 6$ sub-tokens per legal
amount, the training set contains roughly $8 \times 10^3$ total
sub-token instances, distributed across 132 classes for a mean of
$\sim 60$ supervision signals per class. The distribution is
highly skewed (the framing words [ريال]{lang=ar} and [لا غير]{lang=ar} appear in
essentially every label, while many of the high-value digit names
like "[تسعمائة]{lang=ar}" appear only a handful of times). The transformer
decoder's autoregressive conditioning on previous tokens
amplifies the data sparsity at the long tail of this
distribution: rare sub-tokens are predicted in contexts seen
only a few times in training, and the model defaults to common
sub-tokens during inference.

The CRNN-character avoids this failure mode by predicting at the
character level (79 classes covering the Arabic letter set, the
conjunction [و]{lang=ar}, and special tokens) and reconstructing the
canonical phrase post-hoc via the fuzzy phrase matcher of
Section 6.3. The per-character target distribution is denser
than the sub-token distribution by roughly an order of
magnitude: each Arabic letter appears in hundreds to thousands
of training samples, so the CTC objective has substantially
more per-class supervision. The CRNN-subword ablation, which
holds the recurrent decoder constant and varies only the target
vocabulary, also suffers from the same sparse-target problem
(`CER = 0.537`), less severe than the transformer because the
CTC objective does not autoregressively condition on previous
sub-tokens, but materially worse than the CRNN-character.

The structural observation here is that target vocabulary
choice carries more of the model's effective inductive bias on
this corpus than the encoder-decoder choice. At our training
set size (1,341 samples), the recurrent vs. attentional decision
is dominated by the dense-vs-sparse target supervision decision.
A larger training set would shift this balance; on a 10$\times$
larger corpus the transformer's overfitting against sparse
sub-tokens would likely resolve, and the comparison would tilt
toward whichever decoder is better suited to long-range
dependencies.

## Phrase Reconstruction: Structural Mismatch Identification

The legal CRNN-character recogniser, despite its strong
`reconstructed_cer = 0.177`, cannot be consumed by the verifier
in its raw form. The verifier's `words_to_int` parser expects
whitespace-tokenised words drawn from the canonical Arabic
numeral vocabulary; the recogniser produces a free-form
character stream that contains off-by-one substitutions,
deletions, and stray punctuation. A representative recogniser
output for a check whose ground-truth legal phrase is
"[ثلاثة آلاف ريال]{lang=ar}" might be "[اثلاثة ألو ن لال]{lang=ar}". Three of four words are
recognisable in some form, but no word matches a canonical
vocabulary entry exactly, so `words_to_int` skips all four as
unknown tokens and emits `legal_value = 0`. This produced
verifier `n_match = 0` for the entire 149-sample validation set
in the first pipeline run (`pipeline_v2` in Section 6.4) and
the entire 600-sample test set.

The structural mismatch is between the recogniser's training
objective and the verifier's parsing semantics. The recogniser
optimises CER, which is forgiving of character-level errors that
cumulatively shift the output away from any canonical phrase.
The verifier requires exact-match lookup against the canonical
vocabulary, which has no graceful-degradation behaviour for
near-misses. We need a layer between them that converts
near-canonical recogniser output into exactly-canonical
verifier input.

The layer is the fuzzy phrase reconstructor described in Section
4.4. Each whitespace-tokenised word in the recogniser's output
is compared against the 104 canonical vocabulary entries (the
113 entries in `configs/verification/arabic_numerals.yaml` after
filtering those shorter than 2 characters). The matcher uses
Levenshtein distance with a cutoff-based early-exit, returning
the closest match if the distance-to-length ratio is at most
$0.34$. Tokens with no close match are dropped. The threshold
$0.34$ was chosen so that a token with one error per three
characters still matches; this is the natural granularity for
Arabic word recognition where character-level errors are
typically isolated. A per-pair length gate (`min(len_a, len_b)
>= 2`) prevents single-character noise from snapping to short
canonical entries like the conjunction [و]{lang=ar}.

The implementation is covered by 17 unit tests
(`tests/recognition/legal/test_phrase_reconstruction.py`) and
two loader-integration tests
(`tests/recognition/legal/test_loader.py`) that exercise the
full path from a CTC-decoded string to a canonical-vocabulary
output. Test cases include exact match (no change), single-
character substitution, drop-on-no-close-match (Latin garbage,
short noise), multi-token mixed corrections, empty and
whitespace-only input, the per-pair length gate ('[ل]{lang=ar}' should
not snap to '[لا]{lang=ar}'), the threshold boundary, an explicit vocab
override path, and a vocab-order-independence check. The
canonical vocabulary is read once per process via `lru_cache`,
verified by a test that calls `cache_info()` before and after
a sequence of reconstructions.

The reconstructor enables the verifier to parse a substantial
fraction of recogniser outputs, lifting `n_match` from zero on
both val tiers without MI in the v2 baseline to non-zero values
in the v3 pipeline (Section 6.4). The first-order effect is
clean: legal output that previously produced `legal_value = 0`
now produces a numerical value. The second-order effect, and
the subject of Section 6.4, is that this numerical value is
often wrong, and when downstream consumers (in particular,
mutual improvement) trust it, the value-wrongness propagates.

## End-to-End Pipeline and Mutual Improvement Analysis

We ran the end-to-end pipeline in two configurations: `v2`
without fuzzy phrase reconstruction (the legal CRNN-character
output flows directly to the verifier), and `v3` with fuzzy
phrase reconstruction in place. Each configuration was run with
and without mutual improvement enabled, producing four tiers per
configuration: val (149 samples, has ground truth), val + MI
(149 samples, has ground truth), test (600 samples, hidden
labels), and test + MI (600 samples, hidden labels). Headline
verifier-match counts are summarised in @tbl:pipeline_v2_v3
and visualised in @fig:pipeline_v2_v3.

Table: Verifier match counts (`n_match` from the pipeline
summary) for pipeline v2 (no phrase reconstruction) and v3
(with phrase reconstruction), with and without mutual
improvement. {#tbl:pipeline_v2_v3}

  Tier              v2 n_match   v3 n_match   $\Delta$
  ----------------  -----------  -----------  --------
  val                       0            1        +1
  val + MI                 34           86       +52
  test                      0            1        +1
  test + MI               173          374      +201

![Pipeline v2 vs. v3 verifier outcomes. Left: total
verifier-match count per tier, v2 (grey) vs. v3 (blue). v3
produces more matches on every tier, dramatically more on the
MI tiers. Right: decomposition of the v3-only "wins" (matches
that v3 produces but v2 does not) into true positives (solid
green, matches that agree with ground truth) and false
positives (red, hatched, matches that disagree). On val + MI,
58 of the v3-only wins decompose into 1 TP and 57
FP.](figures/fig_pipeline_v2_v3_comparison.png){#fig:pipeline_v2_v3 width=92%}

The surface story is encouraging: v3 produces more verifier
matches on every tier, and the MI tiers show the largest deltas
($+52$ on val + MI, $+201$ on test + MI). A reader stopping at
@tbl:pipeline_v2_v3 would conclude that fuzzy phrase
reconstruction and mutual improvement together substantially
improve end-to-end performance. The decomposition in the right
panel of @fig:pipeline_v2_v3 tells a different story.
Of the 58 v3-only wins on val + MI (entries where v3's verifier
reports a match but v2's does not), 57 are false positives:
the predicted courtesy and predicted legal-parsed integer agree
with each other, but neither agrees with ground truth. Only 1
is a true positive in which the matched value is also correct.
The non-MI val tier shows 1 win, all true positive.

The failure mode is mutual improvement, not phrase
reconstruction. The v3 non-MI gain of $+1$ on val is a clean
true positive: the legal recogniser produces "[ثلاثة ألف لا]{lang=ar}"
which the reconstructor snaps to a parse-able phrase that
resolves to $3000$, matching the courtesy-side $3000$ and the
ground-truth $3000$. The v3 MI gain of $+52$ on val + MI is
dominated by cases like `ac00050` (ground truth $200000$):
the legal recogniser produces output that the reconstructor
snaps to "[خمس ريال لا غير]{lang=ar}" parsing to $5$; MI takes the
verifier mismatch as a trigger to revisit the courtesy decode,
finds a constrained alignment producing the courtesy string
$5$, and overwrites the original courtesy prediction ($200000$
in this case) with the constrained version. The verifier then
reports a match between courtesy $= 5$ and legal $= 5$ even
though both are wrong against the true value of $200000$.

The structural reading is that mutual improvement, as designed,
treats the legal-parsed integer as authoritative. This is
defensible when the legal recogniser's CER is low enough that
the parsed integer is reliably correct; at our `CER = 0.177`,
it is not. We computed an independent baseline on the same val
+ MI tier using the v2 pipeline (which does not do fuzzy
reconstruction, so legal_value is almost always 0): MI made 0
courtesy predictions correct that were not already correct in
the non-MI version, and broke 26 predictions that had been
correct. The v3 pipeline amplifies this failure mode by giving
MI more parse-able legal values to trust: the same evaluation
on v3 val + MI shows 0 fixed and 66 broken. MI does not improve
mutual accuracy on this corpus; it propagates the weaker of the
two recognition signals to overwrite the stronger one.

We report this as a structural finding rather than a tuning
problem. Lowering the fuzzy-reconstruction threshold below 0.34
reduces the number of cases where the legal value parses to
anything at all, but the cases where MI then mis-applies a
parsed legal value to overwrite a correct courtesy do not
disappear; they merely become rarer in proportion to all
verifier matches. The structural fix is a confidence gate on
mutual improvement: MI should be triggered only when the
verifier reports a mismatch *and* one side carries
substantially more confidence than the other. Implementing
this gate requires confidence signals that the current
recognisers do not surface in a calibrated form. We do not
claim the brief's MI bonus, and we recommend MI as a future-
work item gated on this calibration step.

# Conclusions and Limitations

We built an end-to-end Arabic bank check verification pipeline
covering all four parts of the project brief: detection,
courtesy recognition, legal recognition, and verification. The
detector reaches `acc@0.5 = 0.953` and `mean IoU = 0.808` on the
149-sample validation set, well above the threshold a downstream
verifier needs. The courtesy recogniser, after a cross-
architecture port forced by a training collapse in its initial
form, reaches `digit_accuracy = 0.940` on predicted crops with
`sequence_accuracy = 0.799` and a clean 4× shrink in the
fraction of multi-error amounts. The legal recogniser reaches
`reconstructed_cer = 0.177` and `reconstructed_wer = 0.342` on
its character-level production architecture, decisively better
than the brief's primary recommendation (a transformer over
sub-token vocabulary, which reached `CER = 0.739`). The verifier
parses the resulting amounts and produces a halalas-resolution
match-or-mismatch verdict on every input.

The bottleneck on this corpus is legal CER. At $\text{CER} =
0.177$ the recogniser produces value-correct legal parses on
only a small fraction of the validation set; this directly
limits the verifier's usable match rate to a small absolute
number, regardless of how well detection and courtesy
recognition perform. A practical deployment of this pipeline
would need legal CER below approximately $0.05$ to produce
verifier match rates that justify automating the decision; at
the current CER the system is best understood as an assistive
flagging tool rather than an authoritative verifier.

The mutual-improvement task requires structural redesign before
it can be safely shipped. The current design treats the legal-
parsed integer as authoritative when the verifier reports a
mismatch; at non-trivial legal CER this propagates legal errors
into the courtesy prediction, degrading mutual accuracy. The
empirical decomposition in Section 6.4 shows MI fixing 0 and
breaking 66 predictions on the val + MI tier of the v3
pipeline. A safe MI implementation would gate the
legal-overwrites-courtesy direction on a calibrated confidence
signal, and would treat the two directions (legal informs
courtesy, courtesy informs legal) asymmetrically based on
which recogniser is locally more reliable.

Three concrete future-work items follow from these findings. A
phrase-level legal recogniser, trained against the canonical
vocabulary directly rather than at the character level, would
remove the need for the fuzzy phrase reconstruction layer of
Section 6.3 and likely reduce the legal CER below the verifier-
usability threshold. The 132-entry sub-token vocabulary used by
the transformer in Section 4.3 is the right target shape for
this approach, but with denser supervision per class via either
a larger training pool or curriculum-style data augmentation that
oversamples rare digit names. A confidence-gated MI design, as
outlined
above, is the second item. The third is a larger annotated
training pool: the CENPARMI corpus is small at $1{,}490$ labelled
samples for recognition, and several of the diagnostic findings
in Section 6.2 are partly attributable to data sparsity rather
than purely structural factors.

A short reflection on methodology. Two practices were
load-bearing in the diagnostic work behind Sections 6.1 and
6.4. The first is comparative diagnostics: comparing a failing
model against a structurally similar working model on the same
data ran throughout the courtesy-collapse work and was the
mechanism by which we identified padding-induced collapse,
sub-token vocabulary mismatch, and MI signal-propagation as
the load-bearing structural factors. The second is watchfulness
around metric Goodharting: the v3 pipeline produced impressive
verifier-match counts ($+201$ on test + MI) that decomposed
into nearly all false positives. Without the val-tier ground
truth available for the TP/FP decomposition, we would have
shipped a worse pipeline while believing we had improved it.
The TP/FP decomposition was technically optional for the
brief's requirements; it was practically essential for honest
reporting.

# References {.unnumbered}

References are managed via `report/references.bib` and rendered
by `pandoc-citeproc` during the build. The full BibTeX entries
live in the bib file; the works cited in the body are summarised
below.

- **Al-Ohali, Cheriet, and Suen (2003).** "Databases for
  recognition of handwritten Arabic cheques."
  *Pattern Recognition*, 36(1), 111–121.
  [@al_ohali_2003]
- **Varghese and M. (2024).** "YOLOv8: A Novel Object Detection
  Algorithm with Enhanced Performance and Robustness."
  [@varghese_2024] Venue pending verification (citation
  attributed via the project's reference paper).
- **Course-provided reference paper (2024).** "Arabic Bank Check
  Amount Extraction and Processing." Unpublished manuscript
  distributed by the ICS 472 course staff at KFUPM. The copy
  provided to students is an excerpt beginning at Section 4 of
  the source and does not carry the title page or author block;
  we cite the work without those details. [@check_paper_2024]
- **Vaswani et al. (2017).** "Attention Is All You Need."
  *Advances in Neural Information Processing Systems*, 30.
  [@vaswani_2017]

# Appendix {.unnumbered}

## Hyperparameter summary

Per-subsystem training hyperparameters are listed in @tbl:hyperparams. Full configurations are versioned in
`configs/` and reproduced verbatim in
`runs/<task>/<run>/args.yaml` on the `session/cloud-results`
branch.

Table: Training hyperparameters across the four production
training runs. Detection uses the Ultralytics-default SGD
configuration; all three recognition models use AdamW with
matched optimisation settings. {#tbl:hyperparams}

  Subsystem               Optimiser   lr        WD       Batch   Epochs   Other
  --------------------    ---------   ------    ------   ------- ------   --------------------
  Detection (YOLOv8s)     SGD         0.01      5e-4     16      100      momentum=0.937, warmup=3
  Courtesy CRNN-char      AdamW       1e-3      1e-4     32      100      grad_clip=5.0, blank_bias=-2.0
  Legal transformer       AdamW       3e-4      1e-4     24      100      warmup=4, label_smooth=0.1, grad_clip=1.0
  Legal CRNN-char         AdamW       1e-3      1e-4     32      100      grad_clip=5.0, flip_horizontal=True

## Verifier vocabulary

The canonical Arabic numeral vocabulary used by both
`words_to_int` (Section 4.4) and the fuzzy phrase reconstructor
(Section 6.3) is loaded from
`configs/verification/arabic_numerals.yaml` and contains 113
entries before length filtering, 104 after (filter: $\text{len}
\geq 2$, removes 9 short salvage tokens). Categories: units
(35 entries covering all hamza and taa-marbuta variants of
digit names 0–10), tens (18 entries, 20 through 90), hundreds
(25 entries, 100 through 900), thousands singular/dual/plural
(6 / 4 / 3 entries), millions singular/dual/plural (1 / 2 / 1),
framing words (17 entries: [ريال]{lang=ar}, [فقط]{lang=ar}, [لا غير]{lang=ar}, [وقدره]{lang=ar}, halalas
variants, plus salvage sub-fragments for graceful partial
parsing), and the conjunction [و]{lang=ar}.

## Source tree pointers

The full implementation is at
[github.com/omar-b-abdalla/arabic-bank-check](https://github.com/omar-b-abdalla/arabic-bank-check).
The end-to-end pipeline driver is `scripts/run_pipeline.py`;
per-subsystem training drivers are `scripts/train_detection.py`,
`scripts/train_courtesy.py`, and `scripts/train_legal.py`. The
diagnostic record for Section 6.1 is at
`docs/COURTESY_FAILURE_ANALYSIS.md`; the per-part design notes
are at `docs/PART_A_RESULTS.md` through `docs/PART_D_RESULTS.md`.
Training artefacts (checkpoints, evaluation reports, pipeline
predictions) live on the `session/cloud-results` branch under
`runs/`. Figure scripts under `scripts/report/` read these
artefacts via `git show session/cloud-results:<path>` so the
report builds from the `main` branch without branch switching.
