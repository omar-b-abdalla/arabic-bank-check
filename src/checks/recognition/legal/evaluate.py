"""Evaluation for the Arabic legal-amount recogniser.

The Part-C grading metrics are CER and WER, both as the *error rate*
form ``(I + D + S) / N × 100``. We report several flavours so the
report can keep the assignment metric and the diagnostic metric separate.

Field naming in :class:`LegalMetrics` (and in the eval JSON):

* ``reconstructed_cer``  – CER on the **reconstructed Arabic string**
  (sub-tokens joined back into Arabic words; spaces inserted at
  detected word boundaries). **This is the assignment metric.**
* ``subtoken_cer``       – CER computed at the sub-token level, treating
  each gold sub-token as one "character". Useful for diagnosing whether
  errors come from the model or from the reconstructor.
* ``reconstructed_wer``  – WER on whitespace-split words from the
  reconstructed string.
* ``subtoken_wer``       – Token-level WER treating each sub-token as a
  word (matches the literal "tokens" wording of the spec).

Sub-token reconstruction
------------------------
Re-joining sub-tokens with ``' '.join(...)`` would lose the morphological
boundaries that the gold tokeniser inserted; doing ``''.join(...)`` would
collapse legitimate word boundaries (``و`` conjunctions become attached
to whatever follows). We use a small rule-based reconstructor that:

* keeps any sub-token that is **not** a known continuation piece as a
  whole word;
* merges continuation pieces (the values of ``SPECIAL_UNITS`` /
  ``SUFFIX_RULES`` minus the first element) into the previous word;
* treats ``و`` as a continuation **only** when followed by ``ن``
  (forming the ``ون`` suffix), otherwise as a standalone conjunction
  word;
* falls back to ``ه`` as a continuation marker (the gold uses ``ه`` in
  places where our rules would emit ``ة``).

The reconstructor is the same code path for both gold and predicted
sequences, so any imperfections in the rule cancel out for the
comparison – reconstruction quality only matters for absolute-CER
*interpretation*, not for the *delta* between gold and prediction.

CLI usage::

    uv run python -m checks.recognition.legal.evaluate \\
        --checkpoint runs/legal/smoke/best.pt \\
        --manifest data/manifests/smoke.txt \\
        --out runs/legal/smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jiwer
import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[4]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from checks.data.audit import project_paths  # noqa: E402
from checks.data.tokenizers import (  # noqa: E402
    FIXED_PHRASES,
    SPECIAL_UNITS,
    SUFFIX_RULES,
    LegalTokenizer,
)
from checks.recognition.legal.dataset import (  # noqa: E402
    LegalDataset,
    LegalPreprocessConfig,
    collate_legal_batch,
)
from checks.recognition.legal.model import LegalTransformer, load_transformer  # noqa: E402
from checks.recognition.legal.model_crnn import LegalCRNN, load_crnn  # noqa: E402
from checks.recognition.legal.model_crnn_character import (  # noqa: E402
    load_crnn_character,
)

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sub-token reconstruction
# ---------------------------------------------------------------------------


def _build_continuation_set() -> frozenset[str]:
    """Sub-tokens that should be merged into the preceding word.

    Built from the value lists of ``SPECIAL_UNITS`` (excluding the first
    element of each, which is a word-starter) and ``SUFFIX_RULES`` (every
    element is a continuation by construction). ``ه`` is added to cover
    the gold's heh-suffix variant. ``و`` and ``لا`` are removed because
    both also appear as standalone Arabic words (the conjunction ``و``
    and the fixed-phrase ``لا``); merging them blindly mangles common
    sequences like ``ريال لا غير``.
    """

    cont: set[str] = set()
    for parts in SPECIAL_UNITS.values():
        cont.update(parts[1:])
    for parts in SUFFIX_RULES.values():
        cont.update(parts)
    cont.add("ه")
    cont.discard("و")  # handled with look-ahead (و+ن suffix)
    cont.discard("لا")  # handled with look-back (آ+لا only)
    cont -= FIXED_PHRASES
    return frozenset(cont)


CONTINUATION_PIECES = _build_continuation_set()


def reconstruct_arabic(subtokens: Sequence[str]) -> str:
    """Join sub-tokens back into a whitespace-separated Arabic string."""

    words: list[str] = []
    i = 0
    n = len(subtokens)
    while i < n:
        tok = subtokens[i]
        if tok == "و":
            if i + 1 < n and subtokens[i + 1] == "ن" and words:
                words[-1] = words[-1] + "و" + "ن"
                i += 2
                continue
            words.append("و")
            i += 1
            continue
        if tok == "لا":
            # Merges only when it follows the آ-starter of "آلاف";
            # otherwise it's the fixed-phrase word "لا" ("no other").
            if words and words[-1] == "آ":
                words[-1] = words[-1] + "لا"
                i += 1
                continue
            words.append("لا")
            i += 1
            continue
        if tok in CONTINUATION_PIECES and words:
            words[-1] = words[-1] + tok
            i += 1
            continue
        words.append(tok)
        i += 1
    return " ".join(words)


# ---------------------------------------------------------------------------
# Metric containers
# ---------------------------------------------------------------------------


@dataclass
class LegalMetrics:
    n_samples: int
    reconstructed_cer: float
    reconstructed_wer: float
    subtoken_cer: float
    subtoken_wer: float
    insertions_chars: int
    deletions_chars: int
    substitutions_chars: int
    total_chars: int
    insertions_subtokens: int
    deletions_subtokens: int
    substitutions_subtokens: int
    total_subtokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Edit-distance helpers
# ---------------------------------------------------------------------------


def _idsum(refs: Sequence[str], hyps: Sequence[str]) -> tuple[int, int, int, int]:
    """Aggregate I/D/S over a list of (ref, hyp) string pairs at character level."""

    ins = dels = subs = total = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        if not ref:
            ins += len(hyp)
            continue
        result = jiwer.process_characters([ref], [hyp])
        ins += int(result.insertions)
        dels += int(result.deletions)
        subs += int(result.substitutions)
        total += len(ref)
    return ins, dels, subs, total


def _idsum_words(
    refs: Sequence[Sequence[str]], hyps: Sequence[Sequence[str]]
) -> tuple[int, int, int, int]:
    """Aggregate I/D/S at the token level (words or sub-tokens)."""

    ins = dels = subs = total = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        if not ref:
            ins += len(hyp)
            continue
        # ``jiwer.process_words`` accepts pre-tokenised list-of-lists when
        # we pass through transforms; the simplest path is to join with a
        # space and let process_words do the splitting.
        ref_str = " ".join(ref)
        hyp_str = " ".join(hyp)
        result = jiwer.process_words([ref_str], [hyp_str])
        ins += int(result.insertions)
        dels += int(result.deletions)
        subs += int(result.substitutions)
        total += len(ref)
    return ins, dels, subs, total


def compute_metrics(
    references_subtokens: Sequence[Sequence[str]],
    hypotheses_subtokens: Sequence[Sequence[str]],
) -> LegalMetrics:
    if len(references_subtokens) != len(hypotheses_subtokens):
        raise ValueError("reference / hypothesis length mismatch")

    ref_strings = [reconstruct_arabic(s) for s in references_subtokens]
    hyp_strings = [reconstruct_arabic(s) for s in hypotheses_subtokens]

    ins_c, del_c, sub_c, total_c = _idsum(ref_strings, hyp_strings)

    ref_words = [s.split() for s in ref_strings]
    hyp_words = [s.split() for s in hyp_strings]
    ins_w, del_w, sub_w, total_w = _idsum_words(ref_words, hyp_words)

    # Sub-token CER: each sub-token is one unit. Reported alongside
    # character CER as a diagnostic so the report can attribute errors to
    # the model vs the reconstructor. Reuses ``_idsum_words`` because
    # I/D/S over a sub-token alphabet is exactly what jiwer's word-level
    # API computes.
    ins_st_w, del_st_w, sub_st_w, total_st_w = _idsum_words(
        references_subtokens, hypotheses_subtokens
    )
    subtoken_cer = (ins_st_w + del_st_w + sub_st_w) / total_st_w if total_st_w > 0 else 0.0

    reconstructed_cer = (ins_c + del_c + sub_c) / total_c if total_c > 0 else 0.0
    reconstructed_wer = (ins_w + del_w + sub_w) / total_w if total_w > 0 else 0.0
    subtoken_wer = subtoken_cer  # same quantity, different framing.

    return LegalMetrics(
        n_samples=len(references_subtokens),
        reconstructed_cer=reconstructed_cer,
        reconstructed_wer=reconstructed_wer,
        subtoken_cer=subtoken_cer,
        subtoken_wer=subtoken_wer,
        insertions_chars=ins_c,
        deletions_chars=del_c,
        substitutions_chars=sub_c,
        total_chars=total_c,
        insertions_subtokens=ins_st_w,
        deletions_subtokens=del_st_w,
        substitutions_subtokens=sub_st_w,
        total_subtokens=total_st_w,
    )


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------


def _ids_to_subtokens(tokenizer: LegalTokenizer, ids: Iterable[int]) -> list[str]:
    out: list[str] = []
    vocab = tokenizer.vocab
    for tok in ids:
        if 0 <= tok < len(vocab):
            sub = vocab[tok]
            if sub in (LegalTokenizer.PAD, LegalTokenizer.UNK):
                continue
            out.append(sub)
        # ids past vocab boundary (BOS / EOS) are dropped silently — the
        # decoder strips them already, but PAD-padded labels can leak in.
    return out


def _detect_architecture(checkpoint: Path) -> str:
    """Peek at a checkpoint payload to decide which model class to load.

    Both architectures stash an ``architecture`` field on save; transformer
    checkpoints predating that addition are detected as ``transformer`` by
    default. We pass ``weights_only=False`` because the payload contains
    Python dicts (config), and the checkpoints are produced by us.
    """

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    return str(payload.get("architecture", "transformer")).lower()


def predict_dataset(
    model: LegalTransformer | LegalCRNN,
    tokenizer: LegalTokenizer,
    dataset: LegalDataset,
    *,
    batch_size: int = 8,
    device: str = "cpu",
) -> tuple[list[str], list[list[str]], list[list[str]]]:
    """Return ``(check_ids, references_subtokens, hypotheses_subtokens)``.

    Dispatches between transformer (autoregressive ``generate``) and
    CRNN (CTC ``greedy_decode``) based on the model's class.
    """

    model = model.to(device)
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_legal_batch,
        num_workers=0,
    )

    check_ids: list[str] = []
    refs: list[list[str]] = []
    hyps: list[list[str]] = []
    for batch in loader:
        images = batch["images"].to(device)
        with torch.no_grad():
            if isinstance(model, LegalTransformer):
                decoded_id_lists = model.generate(images)
            else:
                logits = model(images)
                decoded_id_lists = model.greedy_decode(logits)

        labels = batch["labels"].cpu()
        lengths = batch["label_lengths"].cpu().tolist()
        for i, hyp_ids in enumerate(decoded_id_lists):
            length = int(lengths[i])
            ref_ids = labels[i, :length].tolist()
            check_ids.append(batch["check_ids"][i])
            refs.append(_ids_to_subtokens(tokenizer, ref_ids))
            hyps.append(_ids_to_subtokens(tokenizer, hyp_ids))

    return check_ids, refs, hyps


def _evaluate_character(
    checkpoint: Path,
    manifest: Path,
    *,
    crops_dir: Path | None,
    batch_size: int,
    device: str,
    image_height: int,
    max_width: int,
    flip_horizontal: bool,
) -> tuple[list[str], list[str], list[str], int]:
    """Run the character-level CRNN and return ``(ids, refs, hyps, vocab_size)``.

    Reference and hypothesis are full Arabic strings (no sub-tokens).
    """

    from checks.data.char_tokenizer import CharacterLegalTokenizer

    paths = project_paths()
    char_vocab_path = paths["manifests"] / "legal_char_vocab.json"
    if not char_vocab_path.exists():
        raise FileNotFoundError(f"missing {char_vocab_path}; run scripts/build_char_vocab.py first")
    char_tokenizer = CharacterLegalTokenizer.load(char_vocab_path)
    dataset = LegalDataset(
        manifest,
        char_tokenizer,
        crops_dir=crops_dir,
        augment=False,
        preprocess=LegalPreprocessConfig(
            image_height=image_height,
            max_width=max_width,
            flip_horizontal=flip_horizontal,
        ),
        label_format="character",
    )
    model = load_crnn_character(checkpoint, map_location=device)
    model.to(device).eval()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_legal_batch,
        num_workers=0,
    )

    check_ids: list[str] = []
    refs: list[str] = []
    hyps: list[str] = []
    for batch in loader:
        images = batch["images"].to(device)
        with torch.no_grad():
            logits = model(images)
        decoded_id_lists = model.greedy_decode(logits)

        labels = batch["labels"].cpu()
        lengths = batch["label_lengths"].cpu().tolist()
        for i, hyp_ids in enumerate(decoded_id_lists):
            length = int(lengths[i])
            ref_ids = labels[i, :length].tolist()
            check_ids.append(batch["check_ids"][i])
            refs.append(char_tokenizer.decode(ref_ids))
            hyps.append(char_tokenizer.decode(hyp_ids))

    return check_ids, refs, hyps, char_tokenizer.vocab_size


def _compute_metrics_from_strings(refs: list[str], hyps: list[str]) -> LegalMetrics:
    """Build a :class:`LegalMetrics` directly from full-string predictions.

    Used by the character-level path where there is no sub-token unit –
    the CER is computed on the decoded characters and the WER on the
    whitespace-split words. ``subtoken_*`` fields are set to ``-1`` to
    signal "not applicable" to downstream consumers.
    """

    ins_c, del_c, sub_c, total_c = _idsum(refs, hyps)
    ref_words = [s.split() for s in refs]
    hyp_words = [s.split() for s in hyps]
    ins_w, del_w, sub_w, total_w = _idsum_words(ref_words, hyp_words)
    return LegalMetrics(
        n_samples=len(refs),
        reconstructed_cer=(ins_c + del_c + sub_c) / total_c if total_c > 0 else 0.0,
        reconstructed_wer=(ins_w + del_w + sub_w) / total_w if total_w > 0 else 0.0,
        subtoken_cer=-1.0,
        subtoken_wer=-1.0,
        insertions_chars=ins_c,
        deletions_chars=del_c,
        substitutions_chars=sub_c,
        total_chars=total_c,
        insertions_subtokens=-1,
        deletions_subtokens=-1,
        substitutions_subtokens=-1,
        total_subtokens=-1,
    )


def evaluate_checkpoint(
    checkpoint: Path,
    manifest: Path,
    out_dir: Path,
    *,
    crops_dir: Path | None = None,
    batch_size: int = 8,
    device: str = "cpu",
    image_height: int = 64,
    max_width: int = 512,
    flip_horizontal: bool = False,
    vocab_path: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    arch = _detect_architecture(checkpoint)

    if arch == "crnn_character":
        check_ids, ref_strings, hyp_strings, vocab_size = _evaluate_character(
            checkpoint,
            manifest,
            crops_dir=crops_dir,
            batch_size=batch_size,
            device=device,
            image_height=image_height,
            max_width=max_width,
            flip_horizontal=flip_horizontal,
        )
        metrics = _compute_metrics_from_strings(ref_strings, hyp_strings)
        report = {
            "checkpoint": str(checkpoint),
            "manifest": str(manifest),
            "crops_dir": str(crops_dir) if crops_dir else None,
            "architecture": arch,
            "vocab_size": vocab_size,
            "metrics": metrics.to_dict(),
            "samples": [
                {
                    "check_id": cid,
                    "reference_string": ref,
                    "hypothesis_string": hyp,
                }
                for cid, ref, hyp in zip(check_ids, ref_strings, hyp_strings, strict=True)
            ],
        }
        json_path = out_dir / "eval_report.json"
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        LOGGER.info("wrote %s (character-level)", json_path)
        return report

    paths = project_paths()
    vocab_path = vocab_path or paths["manifests"] / "legal_vocab.json"
    tokenizer = LegalTokenizer.load(vocab_path)
    dataset = LegalDataset(
        manifest,
        tokenizer,
        crops_dir=crops_dir,
        augment=False,
        preprocess=LegalPreprocessConfig(
            image_height=image_height,
            max_width=max_width,
            flip_horizontal=flip_horizontal,
        ),
    )
    model: LegalTransformer | LegalCRNN
    if arch == "crnn":
        model = load_crnn(checkpoint, map_location=device)
    else:
        model = load_transformer(checkpoint, map_location=device)

    check_ids, refs, hyps = predict_dataset(
        model, tokenizer, dataset, batch_size=batch_size, device=device
    )
    metrics = compute_metrics(refs, hyps)

    samples: list[dict[str, Any]] = [
        {
            "check_id": cid,
            "reference_subtokens": ref,
            "hypothesis_subtokens": hyp,
            "reference_string": reconstruct_arabic(ref),
            "hypothesis_string": reconstruct_arabic(hyp),
        }
        for cid, ref, hyp in zip(check_ids, refs, hyps, strict=True)
    ]
    report = {
        "checkpoint": str(checkpoint),
        "manifest": str(manifest),
        "crops_dir": str(crops_dir) if crops_dir else None,
        "vocab_path": str(vocab_path),
        "metrics": metrics.to_dict(),
        "samples": samples,
    }
    json_path = out_dir / "eval_report.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("wrote %s", json_path)
    return report


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--crops-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--image-height", type=int, default=64)
    parser.add_argument("--max-width", type=int, default=512)
    parser.add_argument(
        "--flip-horizontal",
        action="store_true",
        help="mirror crops left-to-right (paper-aligned RTL → LTR for the " "character-level CRNN)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parse_args(argv)
    out_dir = args.out or args.checkpoint.parent
    report = evaluate_checkpoint(
        args.checkpoint,
        args.manifest,
        out_dir,
        crops_dir=args.crops_dir,
        batch_size=args.batch_size,
        device=args.device,
        image_height=args.image_height,
        max_width=args.max_width,
        flip_horizontal=args.flip_horizontal,
    )
    print(json.dumps(report["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
