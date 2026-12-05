#!/usr/bin/env bash
# Make fullbench-table.pdf, Table 1 of the article by itself, for the poster.
# It copies article/fullbench-table.tex (which `make article-plots` writes)
# and compiles it inside fullbench-table-wrapper.tex with pdflatex, in a
# temporary directory: only the PDF is left here, over the one that is here.
# Run it from anywhere.
#
# usage: make-table.sh [FONTSIZE]
#   FONTSIZE is the size of the text of the table on the poster, in points
#   (default 32, the one of the axes of the timeline figure): the page is the
#   table at its printed size, to place at 100%.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
fontsize=${1:-32}

build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
cp -v ../../article/fullbench-table.tex "$build/"
cp fullbench-table-wrapper.tex "$build/"

# the table has no references, so one run is enough; show the log only if it
# fails
if ! (cd "$build" && pdflatex -interaction=nonstopmode -halt-on-error \
    -jobname=fullbench-table \
    "\\def\\posterfontsize{$fontsize}\\input{fullbench-table-wrapper}" > pdflatex.out); then
    cat "$build/pdflatex.out"
    exit 1
fi
cp -v "$build/fullbench-table.pdf" .
