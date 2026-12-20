"""Fit and persist the character-level legal vocab.

Walks every check id in ``data/manifests/train.txt``, reconstructs
the Arabic string from its gold sub-tokens, and collects the unique
characters into a vocabulary saved at
``data/manifests/legal_char_vocab.json``.

Run from the repo root::

    uv run python scripts/build_char_vocab.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from checks.data.audit import load_all_records, project_paths  # noqa: E402
from checks.data.char_tokenizer import CharacterLegalTokenizer  # noqa: E402
from checks.data.dataset import read_manifest  # noqa: E402
from checks.recognition.legal.evaluate import reconstruct_arabic  # noqa: E402

LOGGER = logging.getLogger(__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    paths = project_paths()
    manifest = paths["manifests"] / "train.txt"
    if not manifest.exists():
        raise SystemExit(f"missing {manifest}")

    records = load_all_records(paths)
    train_ids = read_manifest(manifest)

    strings: list[str] = []
    for cid in train_ids:
        rec = records.get(cid)
        if rec is None or rec.legal_tokens is None:
            continue
        strings.append(reconstruct_arabic(rec.legal_tokens))

    if not strings:
        raise SystemExit("no train strings reconstructed; aborting")

    tokenizer = CharacterLegalTokenizer.fit(strings)
    LOGGER.info(
        "fitted character vocab from %d train strings: vocab_size=%d",
        len(strings),
        tokenizer.vocab_size,
    )
    LOGGER.info("vocab characters (excl. specials): %s", tokenizer.vocab[2:])
    if tokenizer.vocab_size > 40:
        LOGGER.warning(
            "vocab size %d > 40; the paper reports 24 (23 Arabic letters + space). "
            "Inspect the printed vocab list above for unexpected characters "
            "(digits, diacritics, punctuation).",
            tokenizer.vocab_size,
        )

    out_path = paths["manifests"] / "legal_char_vocab.json"
    tokenizer.save(out_path)
    LOGGER.info("wrote %s", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
