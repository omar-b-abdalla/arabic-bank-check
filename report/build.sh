#!/usr/bin/env bash
# Compile the report to PDF via pandoc + Eisvogel + xelatex.
#
# Requirements:
#   - pandoc >= 3.0
#   - xelatex (any TeX Live / MacTeX 2023+)
#   - pandoc-crossref filter (for {#fig:..} and {#tbl:..} cross-references)
#       brew install pandoc-crossref
#   - Eisvogel template installed at one of:
#       ~/.local/share/pandoc/templates/eisvogel.latex   (Linux)
#       ~/.pandoc/templates/eisvogel.latex                (macOS legacy)
#       /usr/local/share/pandoc/templates/eisvogel.latex (Homebrew system)
#   - An Arabic-capable mainfont. See report/README.md for install options.

set -euo pipefail
cd "$(dirname "$0")"

SRC="arabic_check_recognition_report.md"
OUT="arabic_check_recognition_report.pdf"

# Fonts are now controlled by YAML front matter and polyglossia
# header-includes: mainfont = Latin Modern Roman (covers full Latin + math
# symbols including → and ≈); arabicfont = Amiri (loaded via polyglossia's
# \setotherlanguage{arabic} + \newfontfamily\arabicfont). Body Arabic spans
# are tagged with [...]{lang=ar} in the markdown so polyglossia knows to
# apply RTL and switch to \arabicfont.

pandoc "$SRC" \
    --from markdown+yaml_metadata_block \
    --template eisvogel \
    --pdf-engine xelatex \
    --filter pandoc-crossref \
    --citeproc \
    --bibliography references.bib \
    --toc \
    -V monofont="Menlo" \
    -o "$OUT"

echo "wrote $OUT"
