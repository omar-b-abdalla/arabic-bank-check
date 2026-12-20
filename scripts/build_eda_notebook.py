"""Generate ``notebooks/01_eda.ipynb`` and execute it end-to-end.

Run from the repo root once data and manifests are in place::

    uv run python scripts/build_eda_notebook.py

The notebook explores the dataset (image sizes, bounding-box stats,
sequence-length distributions, sub-token frequency) and writes a 9-grid
figure with bounding-box overlays to ``reports/figures/eda_samples.png``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO / "notebooks" / "01_eda.ipynb"
FIGURE_PATH = REPO / "reports" / "figures" / "eda_samples.png"


# ---------------------------------------------------------------------------
# Cell sources — kept in plain text so they live in source control alongside
# the notebook itself.
# ---------------------------------------------------------------------------

INTRO_MD = """# 01 – Dataset Exploration

A first pass at the bank-check corpus to inform Sessions 2-5. Everything in
this notebook is read-only (no model fitting, no edits to the manifests).

Sections:

1. Image-size and aspect-ratio distribution.
2. Bounding-box width / height stats per class.
3. Sequence-length distributions (courtesy digits, legal sub-tokens).
4. Sub-token frequency for the legal vocabulary.
5. A 9-grid of random checks with bbox overlays and raw labels rendered
   in their region. Saved to `reports/figures/eda_samples.png`.

Run order assumes `scripts/build_manifests.py` has already produced
`data/manifests/{audit_report.csv,legal_vocab.json,train.txt,val.txt,smoke.txt}`.
"""

SETUP_PY = """import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

REPO = Path.cwd()
if REPO.name == "notebooks":
    REPO = REPO.parent
sys.path.insert(0, str(REPO / "src"))

from checks.data.audit import load_all_records, project_paths  # noqa: E402
from checks.data.dataset import BBox, parse_bbox_file  # noqa: E402
from checks.data.tokenizers import LegalTokenizer  # noqa: E402

PATHS = project_paths(REPO)
MANIFESTS = PATHS["manifests"]
FIG_DIR = REPO / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_FIG = FIG_DIR / "eda_samples.png"

records = load_all_records(PATHS)
print(f"Loaded {len(records)} records.")
"""

IMAGE_SIZE_PY = """train_ids = sorted(cid for cid, rec in records.items() if rec.has("bbox"))
sizes = []
for cid in train_ids:
    p = PATHS["images"] / f"{cid}.tif"
    if not p.exists():
        continue
    with Image.open(p) as im:
        sizes.append((cid, im.width, im.height))

df_sizes = pd.DataFrame(sizes, columns=["check_id", "width", "height"])
df_sizes["aspect"] = df_sizes["width"] / df_sizes["height"]
print(df_sizes.describe()[["width", "height", "aspect"]].round(2))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(df_sizes["width"], bins=40, color="steelblue")
ax[0].set_title("Image width (pixels)")
ax[1].hist(df_sizes["aspect"], bins=40, color="seagreen")
ax[1].set_title("Aspect ratio (W / H)")
for a in ax:
    a.set_ylabel("# checks")
plt.tight_layout()
plt.show()
"""

BBOX_STATS_PY = """rows = []
for cid in train_ids:
    bbox_path = records[cid].bbox_path
    if bbox_path is None:
        continue
    img_path = PATHS["images"] / f"{cid}.tif"
    if not img_path.exists():
        continue
    with Image.open(img_path) as im:
        w, h = im.width, im.height
    for box in parse_bbox_file(bbox_path):
        cls_name = "legal" if box.class_id == 0 else "courtesy"
        rows.append({
            "check_id": cid,
            "class": cls_name,
            "width_norm": box.width,
            "height_norm": box.height,
            "width_px": box.width * w,
            "height_px": box.height * h,
        })

df_boxes = pd.DataFrame(rows)
print(df_boxes.groupby("class")[["width_norm", "height_norm", "width_px", "height_px"]].agg(["mean", "std"]).round(3))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for cls, c in [("courtesy", "tab:orange"), ("legal", "tab:blue")]:
    sub = df_boxes[df_boxes["class"] == cls]
    ax[0].hist(sub["width_norm"], bins=40, alpha=0.6, color=c, label=cls)
    ax[1].hist(sub["height_norm"], bins=40, alpha=0.6, color=c, label=cls)
ax[0].set_title("Bbox width (normalised)")
ax[1].set_title("Bbox height (normalised)")
for a in ax:
    a.legend()
    a.set_ylabel("# boxes")
plt.tight_layout()
plt.show()
"""

SEQUENCE_LEN_PY = """courtesy_lens = [len(rec.courtesy_tokens) for rec in records.values() if rec.courtesy_tokens]
legal_lens = [len(rec.legal_tokens) for rec in records.values() if rec.legal_tokens]
print(f"courtesy len  mean={np.mean(courtesy_lens):.2f}  median={np.median(courtesy_lens):.0f}  max={max(courtesy_lens)}")
print(f"legal len     mean={np.mean(legal_lens):.2f}  median={np.median(legal_lens):.0f}  max={max(legal_lens)}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].hist(courtesy_lens, bins=range(min(courtesy_lens), max(courtesy_lens) + 2), color="tab:orange")
ax[0].set_title("Courtesy sequence length (incl. PAD)")
ax[0].set_xlabel("# tokens")
ax[1].hist(legal_lens, bins=30, color="tab:blue")
ax[1].set_title("Legal sub-token sequence length")
ax[1].set_xlabel("# sub-tokens")
plt.tight_layout()
plt.show()
"""

SUBTOKEN_FREQ_PY = """all_subtokens: list[str] = []
for rec in records.values():
    if rec.legal_tokens:
        all_subtokens.extend(rec.legal_tokens)

counts = Counter(all_subtokens)
total_unique = len(counts)
top30 = counts.most_common(30)
long_tail_count = sum(1 for _, c in counts.items() if c <= 5)
print(f"unique sub-tokens = {total_unique}, long tail (count ≤ 5) = {long_tail_count}")

fig, ax = plt.subplots(figsize=(11, 5))
labels = [tok for tok, _ in top30]
values = [n for _, n in top30]
ax.bar(range(len(top30)), values, color="tab:purple")
ax.set_xticks(range(len(top30)))
ax.set_xticklabels(labels, rotation=60, ha="right")
ax.set_title("Top-30 legal sub-tokens by frequency")
ax.set_ylabel("# occurrences")
plt.tight_layout()
plt.show()

vocab = LegalTokenizer.load(MANIFESTS / "legal_vocab.json").vocab
oov_in_vocab = [tok for tok in counts if tok not in set(vocab)]
print(f"sub-tokens absent from vocab: {len(oov_in_vocab)} (should be 0 by construction)")
"""

SAMPLE_GRID_PY = """rng = np.random.default_rng(seed=42)
fully_labelled = sorted(cid for cid, rec in records.items() if rec.fully_labelled())
sample_ids = list(rng.choice(fully_labelled, size=9, replace=False))

fig, axes = plt.subplots(3, 3, figsize=(14, 10))
for ax, cid in zip(axes.flat, sample_ids, strict=True):
    img_path = PATHS["images"] / f"{cid}.tif"
    rec = records[cid]
    with Image.open(img_path) as im:
        ax.imshow(im, cmap="gray")
        w, h = im.width, im.height
    if rec.bbox_path is not None:
        for box in parse_bbox_file(rec.bbox_path):
            x0, y0, x1, y1 = box.to_xyxy(w, h)
            color = "tab:orange" if box.class_id == 1 else "tab:cyan"
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, lw=2))
    ax.set_title(f"{cid}\\nC: {rec.courtesy_raw}    L: {(rec.legal_raw or '')[:32]}", fontsize=8)
    ax.axis("off")
plt.tight_layout()
fig.savefig(SAMPLE_FIG, dpi=110)
print(f"saved {SAMPLE_FIG}")
plt.show()
"""

CLOSING_MD = """## Notes

- All counts and figures are deterministic given the same dataset state and
  seed (42). Re-running this notebook from scratch reproduces the saved
  figure byte-for-byte (modulo matplotlib backend differences).
- See `docs/DATA_AUDIT.md` for the rationale behind which checks are kept
  in the splits and which are excluded as label-quality issues.
"""


def build_notebook() -> nbformat.NotebookNode:
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(INTRO_MD),
        new_markdown_cell("## Setup"),
        new_code_cell(SETUP_PY),
        new_markdown_cell("## 1. Image sizes"),
        new_code_cell(IMAGE_SIZE_PY),
        new_markdown_cell("## 2. Bounding-box stats"),
        new_code_cell(BBOX_STATS_PY),
        new_markdown_cell("## 3. Sequence-length distributions"),
        new_code_cell(SEQUENCE_LEN_PY),
        new_markdown_cell("## 4. Legal sub-token frequency"),
        new_code_cell(SUBTOKEN_FREQ_PY),
        new_markdown_cell("## 5. Random-sample grid (saved to disk)"),
        new_code_cell(SAMPLE_GRID_PY),
        new_markdown_cell(CLOSING_MD),
    ]
    nb.metadata = {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    return nb


def main() -> int:
    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)

    nb = build_notebook()
    print(f"executing notebook → {NOTEBOOK_PATH}")
    client = NotebookClient(
        nb,
        timeout=600,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK_PATH.parent)}},
    )
    client.execute()
    nbformat.write(nb, NOTEBOOK_PATH)
    print(f"wrote {NOTEBOOK_PATH}")
    if not FIGURE_PATH.exists():
        print(f"WARNING: expected figure missing at {FIGURE_PATH}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
