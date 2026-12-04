#!/usr/bin/env bash
# Copy the figures of the poster here from where they are made, over the
# copies that are here. Run it from anywhere. It only copies: the commands
# below make the figures again.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

figures=(
    # uv run python poster/barplot/plot.py
    poster/barplot/plots/barplot.pdf
    # uv run python poster/timeline/plot.py -n 10000000 \
    #     --out poster/timeline/plots/timeline-n10000000.pdf
    poster/timeline/plots/timeline-n10000000.pdf
    # a figure of the article, in git: make article-plots copy-plots
    article/time-single-1000.pdf
)
cp -v "${figures[@]}" poster/poster/
