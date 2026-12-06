#!/usr/bin/env bash
# Copy the figures of the poster here from where they are made, over the
# copies that are here. Run it from anywhere. It only copies: the commands
# below make the figures again.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# uv run python poster/barplot/plot.py
cp -v poster/barplot/plots/barplot.pdf poster/poster/

# uv run python poster/timeline/plot.py -n 10000000 \
#     --out poster/timeline/plots/timeline-n10000000.pdf
cp -v poster/timeline/plots/timeline-n10000000.pdf poster/poster/

# a figure of the article in its variant for the poster, which keeps the name
# of the one in article/:
# MPLBACKEND=agg uv run benchmark-plot --filter --factor 1000 --poster
cp -v plots/benchmark-plot-3-1000-poster.pdf poster/poster/time-single-1000.pdf
