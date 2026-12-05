"""Plot the software timeline: running time against release date.

Reads the records written by `harness.py` and draws, for BART and for the
non-Bayesian tree ensembles separately, every timed release and the frontier
(the best time available at each date). The time is the one to build 200 trees
for boosting and random forests, and to run 1000 MCMC iterations of a 200-tree
ensemble for BART: the same arbitrary factor 1000 as in the article.

With `--forecast`, both frontiers are also extrapolated with the model of
`trend.py`, to the date at which the BART one first gets below the other. See
README.md.

Run in the repo environment: `uv run python poster/timeline/plot.py`.
"""

import json
import math
import random
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections import defaultdict
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl
from matplotlib import patheffects
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parent

# draw off screen: the backend of macOS, which is the default there, cuts the
# size of a figure down to whole pixels
mpl.use("agg")

COLORS = {"bart": "#ff0000", "other": "#000000"}
GROUP_NAMES = {"bart": "BART", "other": "boosting and random forests"}
# What makes one fit for the BART samplers that are not plain MCMC from an
# empty ensemble: sweeps of each config, from the package's own defaults.
# XBART grows the trees from the root at each sweep and needs few of them
# (num_sweeps=40); stochtree warm-starts its MCMC with such sweeps (num_gfr=5,
# num_mcmc=100). These do not scale with --bart-sweeps.
RECIPES = {
    "xbart": {"gfr": 40},
    "stochtree": {"gfr": 5, "mcmc": 100},
}
# all text is in the default black; this gray is for the marks that stand for
# both groups, in the legend
NEUTRAL = "#666666"
GRID = "#e7e7e7"
# the background of the axes; the figure has none around them
SURFACE = "#ffffff"
# a cpu config that runs on one thread has a marker of its own: threads came
# before the gpus as the way to do several things at once
MARKERS = {"serial": "^", "cpu": "o", "gpu": "D"}
# how the legend names the processors, where their full names are long
SHORT_NAMES = {
    "Apple M1 Pro": "M1 Pro",
    "NVIDIA RTX PRO 5000 Blackwell": "Nvidia RTX PRO 5000",
}
# how much faster than the best time before it a release must be to get a
# label, besides the two ends of a frontier
LABEL_STEP = 1.5
# code that has no version of its own: the one in the catalog is the year of its
# paper, which the label leaves out, since it would pass for the date of the
# code that was timed
UNVERSIONED = {"mpibart"}
# ticks at durations people read, rather than at powers of ten of a second
TIME_TICKS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 60, 600, 3600, 36000, 86400]
TIME_TICKS += [10 * 86400, 100 * 86400]
CM = 1 / 2.54  # in inches
# the settings of matplotlib that are lengths in points
LENGTHS = [
    "font.size",
    "axes.linewidth",
    "axes.labelpad",
    *(f"{axis}tick.major.{what}" for axis in "xy" for what in ("size", "width", "pad")),
]


class Point(NamedTuple):
    """One release on one device, at its fastest config."""

    group: str
    impl: str
    version: str
    device: str
    config: str
    year: float
    time_s: float
    extrapolated: bool
    # whether it ran on several threads or processes; on a gpu, true
    parallel: bool = True

    @property
    def marker(self) -> str:
        """The marker of the kind of processor use: one thread, more, a gpu."""
        return MARKERS[self.device if self.parallel else "serial"]


def magnified(fontsize: float) -> dict[str, float]:
    """The default style of matplotlib, enlarged as a whole to that font size.

    A figure at the size of a poster needs everything larger in proportion, the
    lines and the ticks as much as the text, to look like the usual plot.
    """
    scale = fontsize / mpl.rcParamsDefault["font.size"]
    return {name: scale * mpl.rcParamsDefault[name] for name in LENGTHS}


def decimal_year(iso: str) -> float:
    """Convert a YYYY-MM-DD date to a fractional year."""
    day = date.fromisoformat(iso)
    start = date(day.year, 1, 1)
    return day.year + (day - start).days / (date(day.year + 1, 1, 1) - start).days


def format_seconds(seconds: float, _pos=None) -> str:
    """Format a duration with the unit that keeps the number readable."""
    units = ((86400, "d"), (3600, "h"), (60, "m"), (1, "s"), (1e-3, "ms"), (1e-6, "μs"))
    for scale, unit in units:
        if seconds >= scale:
            return f"{seconds / scale:.3g} {unit}"
    return f"{seconds:.1g} s"


def load_parallel() -> dict[tuple[str, str, str], bool]:
    """Read from the catalogs which cpu configs run on more than one thread.

    The keys are (impl, version, config). The results do not say it: the
    harness offers the same threads to every driver, and whether a release
    uses them is a fact about the release, written in its catalog.
    """
    out = {}
    for path in sorted((ROOT / "impls").glob("*/releases.json")):
        for release in json.loads(path.read_text())["releases"]:
            for config in release["configs"]:
                if "parallel" in config:
                    key = (release["impl"], release["version"], config["name"])
                    out[key] = config["parallel"]
    return out


def load_points(
    path: Path | list[Path], n: int | None, bart_sweeps: int
) -> tuple[list[Point], int]:
    """Read the results and reduce them to one point per release and device.

    The time of a point is the one of a sweep of 200 trees, times `bart_sweeps`
    for BART, or the mix of sweeps in `RECIPES` for the samplers listed there.

    A release that was not timed at the requested `n` (it hit the timeout at a
    smaller one) is extrapolated linearly in `n` from the sizes it has.

    Raises `ValueError` if a timing is not of the release it is filed under,
    i.e., its driver reported another version, and `KeyError` if the catalog
    does not say whether a cpu config is parallel.
    """
    # the last record of each (unit, dataset) wins, so that reruns replace the
    # earlier timings. Several files are the parts of one benchmark timed on
    # different machines (say the cpu configs on one and the gpu ones on
    # another), so they should not time the same units: where they do, the
    # later file wins
    paths = [path] if isinstance(path, Path) else path
    records = {}
    for line in (line for path in paths for line in path.read_text().splitlines()):
        record = json.loads(line)
        # the "learned" flag is not a filter: with the few units of work a slow
        # release gets, the test error can still sit above the sd of y
        if record["status"] == "ok":
            records[record["key"], record["n"]] = record
    # the version check is a filter instead, and a loud one: such a timing is
    # of whatever else the driver loaded, and dropping it would leave the
    # release out of the figure without a word
    wrong = [
        f"{key} at n={size}: the driver reported {record.get('version_reported')}"
        for (key, size), record in sorted(records.items())
        if record.get("version_ok") is not True
    ]
    if wrong:
        msg = (
            "timings that are not of the release they are filed under; time them "
            "again with `harness.py --redo --only ...`:\n  " + "\n  ".join(wrong)
        )
        raise ValueError(msg)
    if n is None:
        n = max(size for _, size in records)

    by_unit: dict[str, dict[int, dict]] = defaultdict(dict)
    for (key, size), record in records.items():
        by_unit[key][size] = record

    # the time of a sweep of each config, per release and device
    slots: dict[tuple[str, str, str], dict[str, tuple[float, bool, dict]]] = (
        defaultdict(dict)
    )
    for sizes in by_unit.values():
        if n in sizes:
            record, sweep_s, extrapolated = sizes[n], sizes[n]["sweep_s"], False
        else:
            smaller = sorted(size for size in sizes if size < n)
            if not smaller:
                continue
            record = sizes[smaller[-1]]
            # proportional to n from the largest size timed; with two sizes, the
            # straight line through both. Past the cache sizes the cost per row
            # is constant, so a line with an intercept extrapolates better than
            # a power law, which would carry the cache transition forward.
            sweep_s = record["sweep_s"] * n / record["n"]
            if len(smaller) >= 2:
                a, b = sizes[smaller[-2]], sizes[smaller[-1]]
                slope = (b["sweep_s"] - a["sweep_s"]) / (b["n"] - a["n"])
                if slope > 0:
                    sweep_s = b["sweep_s"] + slope * (n - b["n"])
            extrapolated = True
        slot = (record["impl"], record["version"], record["device"])
        slots[slot][record["config"]] = (sweep_s, extrapolated, record)

    catalog = load_parallel()
    points = []
    for (impl, version, device), configs in slots.items():
        record = next(iter(configs.values()))[2]
        group = "bart" if record["method"] == "bart" else "other"
        if impl in RECIPES:
            # a fit is a fixed mix of sweeps of the configs
            recipe = RECIPES[impl]
            if not recipe.keys() <= configs.keys():
                continue
            time_s = sum(count * configs[name][0] for name, count in recipe.items())
            extrapolated = any(configs[name][1] for name in recipe)
            used = list(recipe)
            config = " + ".join(f"{count} {name}" for name, count in recipe.items())
        else:
            # a fit is that many sweeps of the fastest config, among those
            # timed at this size if any: a config that could not run here (for
            # lack of memory, say) does not win on an extrapolated time
            config = min(configs, key=lambda name: (configs[name][1], configs[name][0]))
            sweep_s, extrapolated, _ = configs[config]
            used = [config]
            time_s = sweep_s * (bart_sweeps if group == "bart" else 1)
        points.append(
            Point(
                group=group,
                impl=impl,
                version=version,
                device=device,
                config=config,
                year=decimal_year(record["date"]),
                time_s=time_s,
                extrapolated=extrapolated,
                parallel=device == "gpu"
                or any(catalog[impl, version, name] for name in used),
            )
        )
    return sorted(points, key=lambda point: point.year), n


def hardware(path: Path | list[Path]) -> tuple[dict[str, list[str]], int]:
    """List the processors the timings come from, and the most threads offered.

    Returns the names of the processors of each device kind (`cpu`, `gpu`),
    and the largest number of threads the harness gave to a cpu config.
    """
    paths = [path] if isinstance(path, Path) else path
    names: dict[str, set[str]] = {"cpu": set(), "gpu": set()}
    threads = 0
    for line in (line for path in paths for line in path.read_text().splitlines()):
        record = json.loads(line)
        if record["status"] == "ok":
            names[record["device"]].add(record["machine"][record["device"]])
            if record["device"] == "cpu":
                threads = max(threads, record["threads"])
    return {device: sorted(found) for device, found in names.items()}, threads


def machines(path: Path | list[Path]) -> str:
    """Name the processors the timings come from, e.g. for a caption."""
    return "; ".join(
        f"{device.upper()} configs on {' / '.join(found)}"
        for device, found in hardware(path)[0].items()
        if found
    )


def frontier(points: list[Point]) -> list[Point]:
    """The points that were the fastest of their group when released."""
    out: list[Point] = []
    # among points of the same date (the devices of one release), the fastest
    # goes first, so that the others are not counted as steps of the frontier
    for point in sorted(points, key=lambda point: (point.year, point.time_s)):
        if not out or point.time_s < out[-1].time_s:
            out.append(point)
    return out


def corners(front: list[Point], end: float) -> list[tuple[float, float]]:
    """The vertices of the line of a frontier, a step function, up to a date."""
    out = [(front[0].year, front[0].time_s)]
    for point in front[1:]:
        out += [(point.year, out[-1][1]), (point.year, point.time_s)]
    out.append((end, front[-1].time_s))
    return out


def level(front: list[Point], year: float) -> float:
    """The frontier at a date; before its first point, the level of that point."""
    past = [point for point in front if point.year <= year]
    return (past[-1] if past else front[0]).time_s


def place_labels(
    fig,
    ax,
    labels: list[tuple[Point, str]],
    fronts: dict[str, list[Point]],
    points: list[Point],
    end: float,
    obstacles: list,
    scale: float,
    **style,
) -> None:
    """Put each release label next to its point, away from the other frontier.

    A label goes above its point if the frontier of the other group is below
    the point at that date, and below it otherwise, so that no label sits
    between the two frontiers when it can sit outside. On that side it has a
    few candidate positions, each with a cost: for being far from the point,
    for leaving the axes, for covering a frontier line (drawn up to the year
    `end`), a point, or one of `obstacles` (artists, e.g. the legend). Two
    labels cost each other for overlapping, and for standing in the opposite
    order of their points: side by side, or, for two labels on the same side of
    the same frontier, one over the other with the later one on top.

    The distances are the ones of a plot with a 10 pt font, times `scale`.
    """
    renderer = fig.canvas.get_renderer()
    to_display = ax.transData.transform
    frame = ax.get_window_extent(renderer)
    fixed = [artist.get_window_extent(renderer) for artist in obstacles]
    pt = scale * fig.dpi / 72  # pixels per point of the plot before enlarging
    markers = [
        Bbox.from_bounds(*to_display((point.year, point.time_s)), 0, 0).padded(4 * pt)
        for point in points
    ]
    # the segments of the frontiers, which are all horizontal or vertical
    lines = []
    for front in fronts.values():
        path = [to_display(corner) for corner in corners(front, end)]
        lines += [
            Bbox([start, stop]).padded(1.5 * pt) for start, stop in pairwise(path)
        ]

    # the candidate positions of each label, with what each costs by itself
    labels = sorted(labels, key=lambda item: item[0].year)
    options: list[list[tuple[float, tuple[float, ...], dict]]] = []
    sides = []
    for point, label in labels:
        rivals = [front for group, front in fronts.items() if group != point.group]
        above = all(level(front, point.year) < point.time_s for front in rivals)
        sides.append((point.group, above))
        options.append([])
        for row, dy in enumerate((6, 17, 28, 39)):
            for column, (dx, ha) in enumerate(
                ((6, "left"), (-6, "right"), (0, "center"))
            ):
                where = {
                    "xytext": (scale * dx, scale * (dy if above else -dy)),
                    "ha": ha,
                    "va": "bottom" if above else "top",
                }
                text = ax.annotate(
                    label,
                    (point.year, point.time_s),
                    textcoords="offset points",
                    **where,
                    **style,
                )
                box = text.get_window_extent(renderer).expanded(1.03, 1.15)
                text.remove()
                inside = frame.contains(box.x0, box.y0) and frame.contains(
                    box.x1, box.y1
                )
                cost = (
                    100 * sum(box.overlaps(other) for other in fixed)
                    + 100 * (not inside)
                    + 20 * sum(box.overlaps(line) for line in lines)
                    + 5 * sum(box.overlaps(marker) for marker in markers)
                    + row
                    + 0.1 * column
                )
                options[-1].append((cost, tuple(box.extents), where))

    def clash(i: int, a: int, j: int, b: int) -> float:
        """What two labels cost each other at these positions."""
        left, bottom, right, top = options[i][a][1]
        left2, bottom2, right2, top2 = options[j][b][1]
        later = labels[i][0].year - labels[j][0].year
        beside = bottom < top2 and bottom2 < top
        stacked = left < right2 and left2 < right
        if beside and stacked:
            return 100
        if beside and later * (left + right - left2 - right2) < 0:
            return 50
        if stacked and sides[i] == sides[j] and later * (bottom - bottom2) > 0:
            return 10
        return 0

    def cheapest(i: int, chosen: dict[int, int]) -> tuple[float, int]:
        """The best position of a label given those of the others, and its cost."""
        return min(
            (cost + sum(clash(i, a, j, b) for j, b in chosen.items() if j != i), a)
            for a, (cost, _, _) in enumerate(options[i])
        )

    # Place the labels one at a time, each where it costs the least given the
    # ones already placed; do it in many orders and keep the best outcome,
    # since the first label of a cluster can not tell what the others need.
    shuffle = random.Random(0).shuffle
    order = list(range(len(labels)))
    best: tuple[float, dict[int, int]] | None = None
    for _ in range(300):
        chosen: dict[int, int] = {}
        total = 0.0
        for i in order:
            cost, chosen[i] = cheapest(i, chosen)
            total += cost
        if best is None or total < best[0]:
            best = (total, chosen)
        shuffle(order)

    for i, a in best[1].items():
        point, label = labels[i]
        ax.annotate(
            label,
            (point.year, point.time_s),
            textcoords="offset points",
            **options[i][a][2],
            **style,
        )


def main() -> None:
    """Entry point."""
    parser = ArgumentParser(
        description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--results",
        type=Path,
        nargs="+",
        default=[
            ROOT / "results" / "m1pro.jsonl",
            ROOT / "results" / "rtxpro5000.jsonl",
            ROOT / "results" / "rtxpro5000-2.jsonl",
        ],
        help="result files of the harness; the default is the cpu configs timed"
        " on the Apple M1 Pro and the gpu ones on the RTX PRO 5000, which are in"
        " two files",
    )
    parser.add_argument(
        "-n", type=int, default=None, help="training set size (default: the largest)"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "plots" / "timeline.pdf")
    parser.add_argument(
        "--until",
        type=float,
        default=None,
        help="right end of the time axis, as a year (default: 4 years after the"
        " last release, which is room for its label)",
    )
    parser.add_argument(
        "--mark",
        nargs=2,
        action="append",
        default=[],
        metavar=("DATE", "LABEL"),
        help="mark a date (YYYY-MM-DD) with a labelled vertical line",
    )
    parser.add_argument(
        "--bart-sweeps",
        type=int,
        default=1000,
        help="MCMC iterations that count as one BART fit",
    )
    parser.add_argument(
        "--forecast",
        action="store_true",
        help="extrapolate both frontiers with the model of trend.py",
    )
    parser.add_argument("--width", type=float, default=65.5, help="of the figure, cm")
    parser.add_argument("--height", type=float, default=51, help="of the figure, cm")
    parser.add_argument(
        "--fontsize", type=float, default=32, help="of the axes, in points"
    )
    args = parser.parse_args()

    points, n = load_points(args.results, args.n, args.bart_sweeps)
    # the figure is drawn at its printed size: the sizes in points below are
    # the ones of a plot with the default 10 pt font, enlarged with the font
    scale = args.fontsize / mpl.rcParamsDefault["font.size"]
    small = 8 * scale  # the font of what is written inside the axes
    mpl.rcParams.update(magnified(args.fontsize))
    # no background outside the axes: the ticks and the labels of the axes are
    # on whatever is under the figure on the poster
    fig, ax = plt.subplots(
        figsize=(args.width * CM, args.height * CM),
        facecolor="none",
        layout="constrained",
    )
    ax.set_facecolor(SURFACE)

    labels: list[tuple[Point, str]] = []
    fronts: dict[str, list[Point]] = {}
    last_year = max(point.year for point in points)
    # what the time of a group is the time of, beyond growing 200 trees
    names = {
        group: name
        + (f", {args.bart_sweeps} MCMC iterations" if group == "bart" else "")
        for group, name in GROUP_NAMES.items()
    }
    for group, color in COLORS.items():
        members = [point for point in points if point.group == group]
        if not members:
            continue
        front = fronts[group] = frontier(members)
        on_front = set(front)

        # every release, the ones off the frontier pushed back
        for point in members:
            emphasized = point in on_front
            ax.plot(
                point.year,
                point.time_s,
                point.marker,
                markersize=scale * (7.5 if emphasized else 4.5),
                markerfacecolor=SURFACE if point.extrapolated else color,
                markeredgecolor=color if point.extrapolated else SURFACE,
                markeredgewidth=scale
                * (1.5 if point.extrapolated else 1 if emphasized else 0.5),
                alpha=1.0 if emphasized else 0.35,
                zorder=3 if emphasized else 2,
            )

        # the frontier, as the best time available at each date
        ax.plot(
            *zip(*corners(front, last_year), strict=True),
            color=color,
            linewidth=2 * scale,
            solid_joinstyle="round",
            zorder=2.5,
        )

        # label the two ends of the frontier and, in between, the releases that
        # lowered it LABEL_STEP times or more by themselves: a staircase of
        # small steps, which is what a fast development looks like once enough
        # of its releases are timed, goes without names
        for i, point in enumerate(front):
            ends = i in (0, len(front) - 1)
            if ends or front[i - 1].time_s / point.time_s >= LABEL_STEP:
                bare = point.impl in UNVERSIONED
                label = point.impl if bare else f"{point.impl} {point.version}"
                labels.append((point, label))

        print(f"\n{names[group]} frontier at n = {n:_}, 200 trees:")
        for point in front:
            flag = " (extrapolated in n)" if point.extrapolated else ""
            print(
                f"  {point.year:8.2f}  {format_seconds(point.time_s):>9}  "
                f"{point.impl} {point.version} [{point.config}, {point.device}]{flag}"
            )

    # the forecast of both frontiers, and when BART first gets below the other
    forecast = None
    if args.forecast:
        import trend  # the plain figure does not need it

        forecast = trend.analyse(points)
    marks = [
        (decimal_year(day), label.replace("\\n", "\n"), NEUTRAL)
        for day, label in args.mark
    ]
    until = args.until or last_year + (25 if forecast is not None else 4)
    crossing = None
    if forecast is not None:
        print()
        trend.print_report(forecast)
        stats = trend.summary(forecast)

        def when(year: float) -> str:
            return f"{year:.0f}" if math.isfinite(year) else "never"

        crossing = (
            f"Next crossing\nmedian {when(stats['passage'])}, "
            f"90% from {when(stats['passage_lo'])} to {when(stats['passage_hi'])}\n"
            f"{stats['passage_by_2040']:.0%} by 2040, {stats['passage_by_2050']:.0%} by 2050"
        )
        if stats["passage"] <= until:
            marks.append((stats["passage"], crossing, "black"))
            crossing = None
    # a halo in the surface color keeps text readable where it crosses a line
    halo = [patheffects.withStroke(linewidth=2.5 * scale, foreground=SURFACE)]
    if forecast is not None:
        ahead = forecast.grid <= until
        for group, color in COLORS.items():
            low, median, high = 10 ** forecast.bands[group][:, ahead]
            ax.fill_between(
                forecast.grid[ahead],
                low,
                high,
                color=color,
                alpha=0.1,
                linewidth=0,
                zorder=1.5,
            )
            ax.plot(
                forecast.grid[ahead],
                median,
                color=color,
                linewidth=1.2 * scale,
                linestyle="--",
                zorder=2,
            )
    shown = sorted(mark for mark in marks if mark[0] <= until)
    notes = []
    if crossing is not None:
        # the median is off the axis, or never: say so at the right edge
        notes.append(None)
        notes[-1] = ax.annotate(
            crossing,
            (1, 1),
            xycoords="axes fraction",
            xytext=(-4 * scale, -4 * scale),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=small,
            path_effects=halo,
        )
    for i, (year, label, color) in enumerate(shown):
        ax.axvline(year, color=color, linewidth=scale, linestyle="--", zorder=1)
        # stagger downwards, since these dates can be close to each other
        notes.append(None)
        notes[-1] = ax.annotate(
            label,
            (year, 1),
            xycoords=("data", "axes fraction"),
            xytext=(-4 * scale, (-4 - 40 * i) * scale),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=small,
            path_effects=halo,
        )

    first_year = min(point.year for point in points) - 1

    # the vertical range follows the data, with room for the median forecasts
    times = [point.time_s for point in points]
    low = min(times) / 30
    if forecast is not None:
        ends = [10 ** forecast.bands[group][1, ahead][-1] for group in COLORS]
        low = max(min(low, min(ends) / 3), min(times) / 1e5)
    ax.set_yscale("log")
    ax.set_ylim(low, max(times) * 3)
    ax.set_xlim(first_year, until)
    ax.yaxis.set_major_locator(FixedLocator(TIME_TICKS))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(format_seconds))
    size = f"{n:,}".replace(",", " ")
    ax.set_ylabel(f"Running time (n = {size}, p = 100, 200 trees)")
    ax.set_xlabel("Release date")
    ax.grid(True, which="major", color=GRID, linewidth=0.8 * scale, linestyle="--")
    ax.set_axisbelow(True)

    handles = [
        Line2D(
            [],
            [],
            color=color,
            linewidth=2 * scale,
            label=f"{names[group]}: best available",
        )
        for group, color in COLORS.items()
    ]
    # the kinds of processor use that occur, with the machines they ran on
    processors, threads = hardware(args.results)
    on = {
        device: " / ".join(SHORT_NAMES.get(name, name) for name in found)
        for device, found in processors.items()
    }
    kinds = {
        "serial": f"CPU, 1 thread ({on['cpu']})",
        "cpu": f"CPU, up to {threads} threads ({on['cpu']})",
        "gpu": f"GPU ({on['gpu']})",
    }
    occurring = {point.marker for point in points}
    handles += [
        Line2D(
            [],
            [],
            color=NEUTRAL,
            marker=MARKERS[kind],
            linestyle="",
            markersize=7 * scale,
            label=label,
        )
        for kind, label in kinds.items()
        if MARKERS[kind] in occurring
    ]
    handles += [
        Line2D(
            [],
            [],
            color=NEUTRAL,
            marker="o",
            linestyle="",
            markersize=4.5 * scale,
            alpha=0.35,
            label="slower than an earlier release",
        ),
    ]
    if any(point.extrapolated for point in points):
        handles.append(
            Line2D(
                [],
                [],
                color=NEUTRAL,
                marker="o",
                linestyle="",
                markersize=7 * scale,
                markerfacecolor=SURFACE,
                label="extrapolated from smaller n",
            )
        )
    if forecast is not None:
        handles.append(
            Line2D(
                [],
                [],
                color=NEUTRAL,
                linewidth=1.2 * scale,
                linestyle="--",
                label="forecast: median and 90% interval",
            )
        )
    legend = ax.legend(
        handles=handles,
        loc="lower left",
        frameon=False,
        fontsize=small,
    )

    # the release labels last, once everything they must keep clear of is there
    # and the layout is done: keep it, since the labels are placed for these axes
    fig.canvas.draw()
    fig.set_layout_engine("none")
    place_labels(
        fig,
        ax,
        labels,
        fronts,
        points,
        last_year,
        [legend, *notes],
        scale,
        fontsize=small,
        path_effects=halo,
        zorder=4,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"\n{machines(args.results)}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
