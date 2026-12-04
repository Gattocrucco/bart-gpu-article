"""Draw the bar chart once per way of filling the bar of dbarts, to pick one.

All the figures are stacked in one page, each as `plot.py` draws it and under
the options of `plot.py` that select it.

Run in the repo environment: `uv run python poster/barplot/sampler.py`.
"""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

import matplotlib as mpl
import plot
import speedup
from matplotlib import pyplot as plt
from plot import Style

# every pattern of matplotlib, each with thin, medium and thick lines
SYMBOLS = ["/", "\\", "|", "-", "+", "x", ".", "o", "O", "*"]
WIDTHS = [1, 2, 3.2]
STYLES = [
    Style(""),
    Style("", fill="#ffcccc"),
    *(Style(symbol, width) for symbol in SYMBOLS for width in WIDTHS),
]


def main() -> None:
    """Entry point."""
    parser = ArgumentParser(
        description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter
    )
    plot.add_arguments(parser)
    parser.add_argument("--out", type=Path, default=plot.ROOT / "plots" / "sampler.pdf")
    args = parser.parse_args()

    result = speedup.from_arguments(args)
    with plt.rc_context(plot.magnified(args.fontsize)):
        # each figure gets the height it has alone, plus the one of its title
        title = (1.2 * args.fontsize + mpl.rcParams["axes.titlepad"]) / 72 * 2.54
        height = len(STYLES) * (args.height + title)
        fig, axs = plt.subplots(
            nrows=len(STYLES),
            figsize=(args.width * plot.CM, height * plot.CM),
            dpi=254,
            layout="constrained",
        )
        for ax, style in zip(axs, STYLES, strict=True):
            plot.draw(ax, result, args.iterations, style)
            ax.set_title(style.options, loc="left", family="monospace")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out)
    print(f"{len(STYLES)} figures, {args.width:g} x {height:.4g} cm")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
