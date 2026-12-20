# Reference Paper – Part C / Legal Amount Recognition

**Source**: `Arabic_Check_Processing_Report.pdf` at the repo root (LuaTeX,
created 2026-04-04, marked CONFIDENTIAL on every page).

This file captures what the paper actually does for legal-amount
recognition so we can decide whether our 238-sub-token approach
diverges in any meaningful way. **No code was changed during this
investigation.**

---

## TL;DR

* Architecture: **CNN (15 layers) → 2 × BiLSTM → FC + softmax → CTC**
  (i.e., a CRNN with CTC loss, not an encoder-decoder transformer).
* Final tokenisation: **character-level**, vocab = **24 classes**
  (23 Arabic letters + 1 space). They explored 5 tokenisations
  (sub-word, enhanced sub-word, word, enhanced word, character) and
  picked character-level for the headline numbers.
* Input: greyscale legal crop, **resized to 1340 × 140 px**, pixel
  values normalised to **[−1, 1]**, **flipped horizontally** to align
  Arabic RTL with the LTR label sequence.
* Output: a fixed-length sequence of **84 timesteps × 24 classes**.
* Reported on the test set: **CER = 5.9%, WER = 12%, 400/719 amounts
  correct (55.6%)** — Table 6, page 29. After post-processing the
  paper's "Final results" summary (Table 12, p.43) revises these to
  **CER 5.4%, WER 12%, 83% legal amount recognition accuracy**.

---

## 1. Input to the model

> "All images were resized to (1340, 140) to ensure uniform dimensions,
> and pixel values were normalized to the range [-1, 1] to facilitate
> smoother convergence during training. Since Arabic is written right
> to left and the labels follow this orientation, images were also
> flipped horizontally to align correctly with the target label
> sequences." — **§7.3, p.25**

> "Label sequences were standardized to a uniform length of 84
> characters using padding, given a maximum original length of 71." —
> **§7.2, p.24**

So the input is a **single greyscale legal crop, fixed at 1340 × 140**,
horizontally flipped, scaled to `[-1, 1]`. They pad labels to length 84.

Compare to ours: GT-cropped legal patch, fixed height **64 px**,
right-padded to **512 px**, scaled to `[0, 1]`, **no horizontal flip**.

---

## 2. What the model outputs

The output is a sequence over **single Arabic characters** (the
character-tokenisation variant they ended up promoting):

> "the output of this layer is a sequence that is 84 characters long,
> and each element in the sequence corresponds to one of the 24
> potential classes that describe the characters and space. On the top
> of fully connected layer we added a CTC layer to handle the alignment
> between the input sequence and the predicted output…" — **§7.2, p.23**

Concrete:

* **Character-level** (the chosen one), not sub-token, not word.
* Each timestep emits a probability over **24 classes = 23 Arabic
  letters + space**.
* CTC blank is implicit (handled by the CTC layer).

---

## 3. Vocabulary size and construction

Five tokenisation strategies were considered (§7.4, pp. 25–26):

> "the following tokenization procedures were experimented in this work:
>
> * **Subword tokenization**: The original tokenization method used in
>   the CENPARMI dataset, where connected character sequences form
>   sub-word units.
> * **Enhanced sub-word tokenization**: Sub-words that share the same
>   shape and differ only in diacritical marks or surrounding dots are
>   merged into a single class.
> * **Word-level tokenization**: Subwords were merged into complete
>   words corresponding to the written amounts in the dataset.
> * **Enhanced word-level tokenization**: Words sharing the same value
>   are merged into a single class.
> * **Character-level tokenization**: word labels were split into
>   individual character labels, reducing the number of labels while
>   increasing the number of samples per class."
>
> — **§7.4, p.26**

The size of each vocab:

| Tokenisation | Vocab size | Note |
| --- | --- | --- |
| Sub-word (CENPARMI raw) | **101** | "Each image is labeled with one or more of 101 Arabic subword classes, representing connected character segments within words." (**§7.1, p.22**) |
| Enhanced sub-word | **89** | "we merged labels that did not impact the final value. Consequently, the number of labels was reduced from 101 to 89." (**§7.4, p.25**) |
| Word | **89** | "resulting in 89 distinct words." (**§7.4, p.26**) |
| Enhanced word | **45** | "we reduced the total number of labels from 89 to 45." (**§7.4, p.26**) |
| **Character (chosen)** | **24** | "character-based tokenization results in only 24 labels ( 23 Arabic letters plus a space) compared to the 101 subword tokens." (**§7.4, p.26**) |

The headline numbers (Table 6, Table 9, Table 12) are produced by the
**character-level** vocab (24 classes).

---

## 4. Tokenizer (rule-based / learned / etc.)

The paper's tokenisation is **rule-based / dictionary-based**, not
learned. Specifically:

* **Sub-word** is taken directly from the CENPARMI dataset's annotation
  convention:
  > "the labels are based on subword tokenization, where each sequence
  > of connected characters is treated as a single subword. For
  > example, the word 'ريال' is assigned three labels: the isolated
  > character 'ر' as the first label, the connected characters 'يا'
  > as the second label, and the letter 'ل' as the third label."
  > — **§7.4, p.25**
* **Enhanced sub-word** is hand-coded merging of visually-identical
  sub-tokens that don't change the numerical value:
  > "the letters 'ة' and 'ه' in the word 'ثلاثة' are sometimes written
  > interchangeably, leading to variations in labeling. In the CENPARMI
  > dataset, this results in two different labels, 'ة' and 'ه', both
  > of which represent the same part of the word without affecting its
  > numerical value." — **§7.4, p.25**
* **Word-level** uses a manual dictionary of Arabic numerals and
  currency words.
* **Character-level** is the trivial split (one class per Arabic
  glyph + space).

There is no SentencePiece / BPE / learned sub-word vocabulary — every
strategy is hand-built, frozen ahead of training.

---

## 5. Model architecture

> "in this work, we employ the CNN-BiLSTM-CTC model for the recognition
> of Arabic legal amounts." — **§7.2, p.23**

Block-by-block (§7.2, p.23, plus Fig. 11 on p.24):

* **15-layer CNN** producing a `(84, 512)` feature map.
* **2 × BiLSTM** layers on top of the CNN time axis.
* **FC + softmax** producing 84 timesteps × 24 classes.
* **CTC** loss over those.

Optimisation:

> "trained for 500 epochs with early stopping based on validation loss,
> halting training after 20 epochs without improvement to prevent
> overfitting. A learning rate decay schedule was applied, starting at
> 1 × 10⁻⁴ and reduced by a factor of 0.9 every 10,000 steps." —
> **§7.2, p.24**

Optimiser unspecified (RMSprop is named for the courtesy CRNN on p.19;
the legal training section names only the LR schedule).

Notably **not** an encoder-decoder transformer.

---

## 6. Reported test-set CER / WER

Three numbers exist in the paper depending on which table you read:

### Pre-postprocessing (raw legal recogniser only)

| Metric | Value | Source |
| --- | --- | --- |
| CER | **5.9%** | Table 6, **p.29** |
| WER | **12%** | Table 6, **p.29** |
| Exact-amount correct | **400 / 719 (55.6%)** | Table 6, **p.29** |

> "The CNN-BiLSTM-CTC model was applied on the test set for legal
> amount which consists of 719 extracted samples. In table 6 we present
> the model results on the testing dataset." — **§7.5.2, p.28**

### After data augmentation (validation only)

| Metric | Before aug. | After aug. |
| --- | --- | --- |
| CER | 5.5% | **4%** |
| WER | 12% | **9.3%** |
| Correct | 139 (52%) | **164 (61%)** |

> Table 7, **p.33**.

### Final (post-processing applied)

| Metric | Value |
| --- | --- |
| CER | **5.4%** |
| WER | **12%** |
| Legal amount recognition accuracy | **83%** |

> Table 12, **p.43**.

The "94.1% character-level" and "88% word-level" figures repeated in
Table 9 (p.36) and §7.5.2 (p.31) are accuracies, i.e. `1 − CER` and
`1 − WER` respectively, computed on validation.

---

## How our 238-sub-token approach diverges

Our setup vs. the paper, side by side:

| Knob | Paper (their final choice) | Ours |
| --- | --- | --- |
| Architecture | CRNN + CTC | Transformer encoder-decoder (default), CRNN+CTC kept as ablation |
| Tokenisation | Character (24 classes) | Sub-word (gold from `LegalAmounts_tokenized/`, 238 classes incl. PAD/UNK) |
| Output classes | 24 | 240 (transformer: vocab + BOS + EOS) / 239 (CRNN: vocab + blank) |
| Image height | 140 px | 64 px |
| Image width | 1340 px | 512 px (max, padded) |
| Horizontal flip for RTL | Yes | No |
| Pixel normalisation | `[-1, 1]` | `[0, 1]` |
| Decoder strategy | CTC greedy / argmax | Autoregressive transformer with BOS/EOS, beam optional |
| Dictionary post-processing | Min-edit-distance against word dictionary | None (parser handles word-to-int directly) |

**The substantive divergences**:

1. **Vocab is ~10× larger** (238 vs 24). With 1,341 training samples,
   24 classes gives ≈ 56 examples per class; 238 classes gives ≈ 5.6
   per class. The paper's choice trades vocab size against per-class
   data — at our sample budget, character-level would have far better
   data efficiency.
2. **Different unit of decoding**. The paper outputs an Arabic
   character sequence and reconstructs words by concatenation; we
   output sub-tokens and reconstruct via a rule-based joiner (`ون`
   suffix, `لا` look-back, etc.). Our reconstructor adds complexity
   that the paper avoids entirely.
3. **Different architecture family**. The paper's CRNN+CTC is what we
   chose for the *ablation*; our default is the transformer, which has
   substantially more parameters than the paper's model and may
   overfit harder on 1.3K samples.
4. **Image dimensions**. 64×512 has roughly the same aspect ratio as
   1340×140 (≈9.6 vs ≈1340/140≈9.6, actually equal!), so the spatial
   sampling isn't fundamentally different. But the paper's much taller
   image gives the CNN more vertical receptive field for diacritic
   resolution.
5. **No horizontal flip**. Arabic is RTL and the gold label list is
   left-to-right (post-BiDi-strip). The paper deliberately flips the
   image so visual order matches label order; we don't. Whether this
   helps a transformer (which can attend non-sequentially) the same
   way it helps a CRNN is an open question.
6. **No dictionary post-processing on the legal side**. The paper
   improves CER 5.5% → 5.4% with min-edit-distance against a known
   word dictionary, plus mutual improvement with the courtesy. We do
   the second (mutual improvement) but not the first.

**Bottom line for the report's discussion section**: our default
(transformer + 238-class sub-word) is *fundamentally a different
choice* from the paper. Whether that choice is justified depends on
the cloud-run results — if our transformer gets sub-token CER below
~6%, we're at parity; if not, the character-level CRNN ablation may
beat it given how data-starved the 238-class vocab is at 1.3K samples.

---

## What I'd consider doing (NOT changing yet)

Listed here for the operator to decide; **no code touched yet** per
the investigation-only instruction.

1. Add a **character-level tokenisation path** under
   `src/checks/recognition/legal/` as a third architecture (alongside
   transformer and CRNN sub-word). Cost: a few hours; it reuses 90%
   of the existing dataset / training plumbing and gives us a direct
   comparison to the paper.
2. Apply **horizontal flip** during legal preprocessing. Cost: one
   line in `LegalDataset._load_crop`; need to flip both images and
   verify the gold token order is still LTR after our BiDi strip
   (sanity test on 5 samples).
3. Use **paper-style 1340×140 image dimensions** for the CRNN
   ablation. Cost: a config-only change; the existing pad / resize
   helpers handle arbitrary dimensions.
4. Add **dictionary-based post-processing** to the legal pipeline,
   using min-edit-distance against the union of known Arabic numeral
   words from `configs/verification/arabic_numerals.yaml`. Cost: 30
   lines, fits cleanly into `_decode_legal` in `pipeline/run.py`.

Decide on these AFTER the cloud campaign produces our default
numbers, so we can quantify the gain from each change instead of
guessing.
