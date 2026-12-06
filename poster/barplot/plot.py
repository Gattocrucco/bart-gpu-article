"""Draw the speed-up of bartz on GPU over dbarts as two bars in linear scale.

The figure is a strip to put across the poster, drawn at its printed size: a
plain horizontal bar chart of the running times, where the bar of bartz on GPU
is as many times shorter than the one of dbarts as bartz is faster, which makes
it a couple of millimeters. The times are the ones of `speedup.py`.

Run in the repo environment: `uv run python poster/barplot/plot.py`.
"""

from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl
import speedup
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.offsetbox import AnchoredText
from matplotlib.ticker import FuncFormatter, MultipleLocator
from matplotlib.transforms import ScaledTranslation

ROOT = Path(__file__).resolve().parent

# draw off screen: the backend of macOS, which is the default there, cuts the
# size of a figure down to whole pixels
mpl.use("agg")

# the color of BART in the timeline figure, for both bars
COLOR = "#ff0000"
# the article says 500x: the extrapolation does not deserve more digits
FACTOR_DIGITS = 1
TIME_DIGITS = 2
CM = 1 / 2.54  # in inches
# the settings of matplotlib that are lengths in points
LENGTHS = [
    "font.size",
    "axes.linewidth",
    "axes.labelpad",
    "axes.titlepad",
    "grid.linewidth",
    "patch.linewidth",
    *(
        f"{axis}tick.{which}.{what}"
        for axis in "xy"
        for which in ("major", "minor")
        for what in ("size", "width", "pad")
    ),
]
# durations that make round ticks, in seconds
STEPS = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800]
STEPS += [3600 * hours for hours in (1, 2, 3, 6, 12, 24, 48, 120, 240)]
MAX_TICKS = 8
# where the label of the long bar starts, from the start of the bar, in units
# of the font size: after enough of the bar to see what fills it
INSET = 3


class Style(NamedTuple):
    """What fills the bar of dbarts, which is too long to be a solid red.

    The bar is an outline in the color of the other one. The patterns of
    matplotlib repeat 6 times per inch whatever the size of the rest, so on
    the poster only the width of their lines can change.
    """

    hatch: str = "x"
    """A hatch pattern of matplotlib, empty for none."""
    hatch_width: float = 2.0
    """The width of the lines of the pattern, in points on the poster."""
    fill: str = "white"
    """The color under the pattern, which hides the grid as any bar does."""

    @property
    def options(self) -> str:
        """The command line options that select this style."""
        options = f"--hatch '{self.hatch}'"
        if self.hatch:
            options += f" --hatch-width {self.hatch_width:g}"
        if self.fill != Style().fill:
            options += f" --fill '{self.fill}'"
        return options


def magnified(fontsize: float) -> dict[str, float]:
    """The default style of matplotlib, enlarged as a whole to that font size.

    A figure at the size of a poster needs everything larger in proportion, the
    lines and the ticks as much as the text, to look like the usual plot.
    """
    scale = fontsize / mpl.rcParamsDefault["font.size"]
    return {name: scale * mpl.rcParamsDefault[name] for name in LENGTHS}


def tick_label(seconds: float, _pos=None) -> str:
    """Format a tick of the time axis."""
    return "0" if seconds == 0 else speedup.format_time(seconds)


def draw(
    ax: Axes,
    result: speedup.Speedup,
    iterations: int,
    style: Style,
) -> None:
    """Draw the bar chart, dbarts above bartz.

    Call within `plt.rc_context(magnified(fontsize))`, which is also where the
    axes must have been created.
    """
    fontsize = mpl.rcParams["font.size"]
    times = [iterations * result.bartz_s, iterations * result.dbarts_s]
    fast, slow = ax.barh([0, 1], times, color=COLOR)
    slow.set(facecolor=style.fill, edgecolor=COLOR, hatch=style.hatch)
    slow.set_hatch_linewidth(style.hatch_width)
    # the bars are named in their labels: the axis keeps only a tick for each,
    # to look like the axis of a plot
    ax.set_yticks([0, 1])
    ax.tick_params(axis="y", labelleft=False)

    step = next(s for s in STEPS if slow.get_width() / s <= MAX_TICKS)
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.xaxis.set_major_formatter(FuncFormatter(tick_label))
    ax.grid(axis="x", linestyle="--")
    ax.set_axisbelow(True)
    # the axis line is drawn over the start of the bars, centered on zero, and
    # half its width is a fifth of the short bar: start the bars at its edge
    inch = ax.spines["left"].get_linewidth() / 2 / 72
    shift = ScaledTranslation(inch, 0, ax.figure.dpi_scale_trans)
    for bar in (fast, slow):
        bar.set_transform(ax.transData + shift)

    # what the axis is, in the corner the bars leave free instead of below the
    # axis, to make the strip lower; on white like a legend, to hide the grid
    setting = result.dbarts.setting
    size = f"{result.n:,}".replace(",", " ")
    label = AnchoredText(
        f"Running time of {iterations} MCMC iterations"
        f" (n = {size}, p = {setting['p']}, {setting['ntree']} trees)",
        loc="lower right",
        pad=0.3,
        borderpad=0.3,
    )
    label.patch.set(edgecolor="none")
    ax.add_artist(label)

    def time(bar) -> str:
        return speedup.format_time(bar.get_width(), TIME_DIGITS)

    factor = speedup.round_digits(result.factor, FACTOR_DIGITS)
    pad = 0.5 * fontsize
    # the long bar has room for its label only inside: on a pattern, the label
    # is on a plate, with less margin above and below than on its sides for the
    # pattern to show there
    plate = {
        "boxstyle": "square,pad=0.3",
        "mutation_aspect": 1 / 3,
        "facecolor": style.fill,
        "edgecolor": "none",
    }
    ax.annotate(
        f"dbarts on CPU (previous SoTA), {time(slow)} (extrapolated)",
        (0, slow.get_y() + slow.get_height() / 2),
        (INSET * fontsize, 0),
        textcoords="offset points",
        ha="left",
        va="center",  # of the plate, descenders included
        bbox=plate if style.hatch else None,
    )
    ax.annotate(
        f"bartz on GPU (me), {time(fast)}, {factor:g}× faster",
        (fast.get_width(), fast.get_y() + fast.get_height() / 2),
        (pad, 0),
        textcoords="offset points",
        ha="left",
        va="center_baseline",
    )


def add_arguments(parser: ArgumentParser) -> None:
    """Add the options on what to compare and on the size of the figure."""
    speedup.add_arguments(parser)
    parser.add_argument("--width", type=float, default=135.2, help="of the figure, cm")
    parser.add_argument("--height", type=float, default=7, help="of the figure, cm")
    parser.add_argument("--fontsize", type=float, default=32, help="in points")


def main() -> None:
    """Entry point."""
    parser = ArgumentParser(
        description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter
    )
    add_arguments(parser)
    parser.add_argument("--out", type=Path, default=ROOT / "plots" / "barplot.pdf")
    default = Style()
    parser.add_argument(
        "--hatch",
        default=default.hatch,
        help="pattern of matplotlib that fills the bar of dbarts, empty for none",
    )
    parser.add_argument(
        "--hatch-width",
        type=float,
        default=default.hatch_width,
        help="width of the lines of the pattern, in points",
    )
    parser.add_argument(
        "--fill", default=default.fill, help="color of the bar of dbarts"
    )
    args = parser.parse_args()

    result = speedup.from_arguments(args)
    print(speedup.report(result, args.iterations))
    with plt.rc_context(magnified(args.fontsize)):
        # no background outside the axes, which stay white: the ticks and their
        # labels are on whatever is under the figure on the poster
        fig, ax = plt.subplots(
            figsize=(args.width * CM, args.height * CM),
            facecolor="none",
            layout="constrained",
        )
        style = Style(args.hatch, args.hatch_width, args.fill)
        draw(ax, result, args.iterations, style)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.out)

    # the lengths of the bars on the poster, now that the layout is done
    cm_per_second = ax.get_position().width * args.width / ax.get_xlim()[1]
    long, short = (
        cm_per_second * args.iterations * seconds
        for seconds in (result.dbarts_s, result.bartz_s)
    )
    print(f"\nfigure: {args.width:g} x {args.height:g} cm")
    print(f"bars: {long:.4g} cm and {10 * short:.2g} mm")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
