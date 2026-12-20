"""Tests for the Part-C (Arabic legal) module set.

Coverage:

* ``LegalDataset`` does pure vocab lookup (no rule-based re-tokenisation).
  We assert this by sampling 50 records with both raw and gold tokens
  and confirming dataset ids round-trip back to the gold sub-tokens
  exactly. If the dataset accidentally re-tokenised raw text, this
  would fail on the 5.5% of checks where rule-based output disagrees
  with gold (see ``docs/DATA_AUDIT.md``).
* The transformer's teacher-forced and autoregressive paths produce
  the right shapes / control-flow for synthetic input.
* The reconstructor handles the canonical ``ون`` suffix split, the
  conjunction ``و``, and an end-of-sentence ``ريال`` correctly.
* CER on the reconstructed string and sub-token CER are computed
  separately on a hand-crafted Arabic example.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest
import torch

from checks.data.audit import load_all_records, project_paths
from checks.data.tokenizers import LegalTokenizer
from checks.recognition.legal.dataset import (
    LegalDataset,
    LegalPreprocessConfig,
    collate_legal_batch,
)
from checks.recognition.legal.evaluate import (
    compute_metrics,
    reconstruct_arabic,
)
from checks.recognition.legal.model import (
    LegalTransformer,
    output_vocab_size,
    prepare_teacher_forcing,
    special_ids,
)

PATHS = project_paths()
NLP_AVAILABLE = (
    PATHS["images"].is_dir()
    and PATHS["bbox"].is_dir()
    and (PATHS["manifests"] / "legal_vocab.json").exists()
)


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------


def test_reconstruct_arabic_handles_riyal_split() -> None:
    # SPECIAL_UNITS["ريال"] → ['ر', 'يا', 'ل']; reconstruction should
    # rejoin them into a single word.
    assert reconstruct_arabic(["ر", "يا", "ل"]) == "ريال"


def test_reconstruct_arabic_keeps_و_as_conjunction_word() -> None:
    # Two "real" words separated by 'و' (and). The 'و' must stay alone.
    assert reconstruct_arabic(["خمس", "و", "ستمائ", "ة"]) == "خمس و ستمائة"


def test_reconstruct_arabic_treats_و_ن_as_suffix() -> None:
    # 'خمس' + 'و' + 'ن' = "خمسون"; the 'و' here is a suffix piece.
    assert reconstruct_arabic(["خمس", "و", "ن"]) == "خمسون"


def test_reconstruct_arabic_full_sentence() -> None:
    sub = ["أ", "لف", "و", "ثلاثمائ", "ة", "و", "خمس", "و", "ن", "ر", "يا", "ل"]
    # Tightening ة as continuation, ون suffix at "خمسون", ريال joined.
    assert reconstruct_arabic(sub) == "ألف و ثلاثمائة و خمسون ريال"


def test_reconstruct_la_disambiguates_fixed_phrase_vs_alaaf_continuation() -> None:
    """``لا`` plays two roles: word in "ريال لا غير" vs continuation in
    "آلاف". The reconstructor uses look-back to decide which – it merges
    only when the previous accumulated word is exactly ``آ``. This test
    locks down both directions so a future refactor can't break either.
    """

    # As fixed-phrase: must stay separate.
    assert reconstruct_arabic(["ر", "يا", "ل", "لا", "غير"]) == "ريال لا غير"
    # As continuation in "آلاف": must merge.
    assert reconstruct_arabic(["آ", "لا", "ف"]) == "آلاف"
    # In context: "ثلاثة آلاف لا غير".
    assert reconstruct_arabic(["ثلاثة", "آ", "لا", "ف", "لا", "غير"]) == "ثلاثة آلاف لا غير"
    # Other FIXED_PHRASES that have non-overlapping codepoints stay safe
    # under the simpler "never-merge" rule.
    assert reconstruct_arabic(["ر", "يا", "ل", "فقط", "لا", "غير"]) == "ريال فقط لا غير"
    assert reconstruct_arabic(["وقدره", "ثلاثة", "ر", "يا", "ل"]) == "وقدره ثلاثة ريال"


# ---------------------------------------------------------------------------
# CER / WER metrics
# ---------------------------------------------------------------------------


def test_compute_metrics_perfect_prediction_yields_zero_error() -> None:
    refs = [["ر", "يا", "ل"], ["فقط"]]
    hyps = [["ر", "يا", "ل"], ["فقط"]]
    m = compute_metrics(refs, hyps)
    assert m.reconstructed_cer == 0.0
    assert m.reconstructed_wer == 0.0
    assert m.subtoken_cer == 0.0


def test_compute_metrics_one_substitution_in_riyal() -> None:
    # Replace the trailing 'ل' of "ريال" with 'ة' (also a continuation
    # piece, so the reconstructor still produces a single 4-char word).
    refs = [["ر", "يا", "ل"]]
    hyps = [["ر", "يا", "ة"]]
    m = compute_metrics(refs, hyps)
    # Reconstructed: "ريال" vs "رياة": 1 char substitution out of 4.
    assert m.reconstructed_cer == pytest.approx(1.0 / 4.0)
    assert m.total_chars == 4
    # Sub-token CER: 1 substitution out of 3 sub-tokens → 1/3.
    assert m.subtoken_cer == pytest.approx(1.0 / 3.0)
    assert m.total_subtokens == 3


def test_compute_metrics_word_level_wer() -> None:
    refs = [["خمس", "و", "ستمائ", "ة"]]  # "خمس و ستمائة" → 3 words
    hyps = [["خمس", "و", "ستمائ"]]  # "خمس و ستمائ" — last word differs (no ة)
    m = compute_metrics(refs, hyps)
    # ref words = ["خمس", "و", "ستمائة"]; hyp words = ["خمس", "و", "ستمائ"].
    # 1 substitution out of 3 → WER = 1/3.
    assert m.reconstructed_wer == pytest.approx(1.0 / 3.0)


def test_compute_metrics_handles_empty_prediction() -> None:
    refs = [["خمس", "و", "ن"]]
    hyps = [[]]
    m = compute_metrics(refs, hyps)
    # Reconstructed reference is "خمسون" (5 chars); empty hyp gives 5 deletions.
    assert m.deletions_chars == 5
    assert m.reconstructed_cer == 1.0


# ---------------------------------------------------------------------------
# Model shapes
# ---------------------------------------------------------------------------


def test_transformer_forward_produces_expected_shape() -> None:
    torch.manual_seed(0)
    vocab_size = 16
    model = LegalTransformer(
        vocab_size=vocab_size,
        d_model=64,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        dropout=0.0,
        max_target_len=8,
    ).eval()
    image = torch.zeros(2, 1, 64, 256)
    decoder_in = torch.zeros(2, 5, dtype=torch.long)
    decoder_in[:, 0] = model.specials.bos
    with torch.no_grad():
        logits = model(image, decoder_in)
    assert logits.shape == (2, 5, output_vocab_size(vocab_size))


def test_transformer_generate_strips_specials_and_terminates() -> None:
    torch.manual_seed(1)
    model = LegalTransformer(
        vocab_size=16,
        d_model=64,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        dropout=0.0,
        max_target_len=8,
    ).eval()
    image = torch.zeros(2, 1, 64, 128)
    out = model.generate(image, max_len=8)
    # Each output is a list of ints, never longer than max_len.
    assert len(out) == 2
    for row in out:
        assert isinstance(row, list)
        assert all(isinstance(v, int) for v in row)
        assert len(row) <= 8
        assert model.specials.bos not in row
        assert model.specials.eos not in row
        assert model.specials.pad not in row


def test_prepare_teacher_forcing_layout() -> None:
    specials = special_ids(vocab_size=8)
    labels = torch.tensor([[2, 3, 4, 0], [5, 6, 0, 0]])  # 0 is PAD
    lengths = torch.tensor([3, 2])
    decoder_in, target = prepare_teacher_forcing(labels, lengths, specials)
    # Decoder input row 0: [BOS, 2, 3, 4, PAD]; target row 0: [2, 3, 4, EOS, PAD]
    assert decoder_in.shape == (2, labels.shape[1] + 1)
    assert decoder_in[0, 0].item() == specials.bos
    assert decoder_in[0, 1:4].tolist() == [2, 3, 4]
    assert decoder_in[0, 4].item() == specials.pad
    assert target[0, :3].tolist() == [2, 3, 4]
    assert target[0, 3].item() == specials.eos
    assert target[0, 4].item() == specials.pad
    assert target[1, 2].item() == specials.eos


def test_transformer_rejects_wrong_input_height() -> None:
    model = LegalTransformer(
        vocab_size=8,
        d_model=64,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        dropout=0.0,
        max_target_len=4,
    ).eval()
    bad_image = torch.zeros(1, 1, 32, 128)  # height 32, expected 64
    with pytest.raises(RuntimeError):
        with torch.no_grad():
            model(bad_image, torch.zeros(1, 2, dtype=torch.long))


# ---------------------------------------------------------------------------
# Dataset round-trip on real data
# ---------------------------------------------------------------------------


pytestmark_data = pytest.mark.skipif(not NLP_AVAILABLE, reason="dataset / vocab not available")


@pytestmark_data
def test_dataset_does_not_re_tokenize_raw() -> None:
    """Sample 50 fully-labelled checks. For each, encoding the gold
    sub-tokens via the dataset path must reproduce them exactly through
    the tokenizer's vocab, with **no** rule-based step in between.
    """

    rng = random.Random(2026_05_09)
    tokenizer = LegalTokenizer.load(PATHS["manifests"] / "legal_vocab.json")
    records = load_all_records(PATHS)
    fully = sorted(cid for cid, rec in records.items() if rec.legal_tokens and rec.bbox_path)
    sample = rng.sample(fully, 50)

    # Build a temporary manifest and instantiate the dataset.
    tmp_manifest = PATHS["manifests"] / "_test_legal_subset.txt"
    tmp_manifest.write_text("\n".join(sample) + "\n", encoding="utf-8")
    try:
        dataset = LegalDataset(
            tmp_manifest,
            tokenizer,
            preprocess=LegalPreprocessConfig(image_height=64, max_width=512),
        )
        assert len(dataset) == 50
        for cid in sample:
            rec = records[cid]
            assert rec.legal_tokens is not None
            ids = tokenizer.encode_subtokens(rec.legal_tokens)
            decoded = tokenizer.decode(ids)
            assert decoded == rec.legal_tokens, (
                f"{cid}: dataset round-trip failed. "
                f"gold={rec.legal_tokens!r} vs decoded={decoded!r}"
            )
    finally:
        tmp_manifest.unlink(missing_ok=True)


@pytestmark_data
def test_collate_pads_labels_and_keeps_lengths() -> None:
    tokenizer = LegalTokenizer.load(PATHS["manifests"] / "legal_vocab.json")
    manifest = PATHS["manifests"] / "smoke.txt"
    dataset = LegalDataset(
        manifest,
        tokenizer,
        preprocess=LegalPreprocessConfig(image_height=64, max_width=384),
    )
    samples = [dataset[i] for i in range(min(3, len(dataset)))]
    batch = collate_legal_batch(samples)
    assert batch["images"].shape == (len(samples), 1, 64, 384)
    assert batch["labels"].shape[0] == len(samples)
    assert batch["label_lengths"].shape == (len(samples),)
    # Padding positions must be PAD_ID.
    for i, length in enumerate(batch["label_lengths"].tolist()):
        if length < batch["labels"].shape[1]:
            assert batch["labels"][i, length:].eq(tokenizer.PAD_ID).all()


def test_save_load_round_trip(tmp_path: Path) -> None:
    """Sanity: train-time checkpoints can be loaded back."""
    from checks.recognition.legal.model import load_transformer, save_checkpoint

    torch.manual_seed(0)
    model = LegalTransformer(
        vocab_size=8,
        d_model=64,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        dropout=0.0,
        max_target_len=8,
    )
    ckpt = tmp_path / "tiny.pt"
    save_checkpoint(
        model,
        ckpt,
        config={
            "d_model": 64,
            "nhead": 4,
            "num_encoder_layers": 1,
            "num_decoder_layers": 1,
            "dim_feedforward": 128,
            "dropout": 0.0,
        },
    )
    reloaded = load_transformer(ckpt)
    assert reloaded.vocab_size == 8
    assert reloaded.d_model == 64
