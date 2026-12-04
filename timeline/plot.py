"""Plot the software timeline: running time against release date.

Reads the records written by `harness.py` and draws, for BART and for the
non-Bayesian tree ensembles separately, every timed release and the frontier
(the best time available at each date). The time is the one to build 200 trees
for boosting and random forests, and to run 1000 MCMC iterations of a 200-tree
ensemble for BART: the same arbitrary factor 1000 as in the article.

With `--forecast`, both frontiers are also extrapolated with the model of
`trend.py`, to the date at which the BART one first gets below the other. See
README.md.

Run in the repo environment: `uv run python timeline/plot.py`.
"""

import json
import math
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import NamedTuple

from matplotlib import patheffects
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parent

# light-mode values of the validated two-series palette and of the chart inks
COLORS = {"bart": "#257de0", "other": "#f47230"}
GROUP_NAMES = {"bart": "BART", "other": "boosting and random forests"}
WORK_NAMES = {"bart": "{} MCMC iterations", "other": "200 trees"}
# What makes one fit for the BART samplers that are not plain MCMC from an
# empty ensemble: sweeps of each config, from the package's own defaults.
# XBART grows the trees from the root at each sweep and needs few of them
# (num_sweeps=40); stochtree warm-starts its MCMC with such sweeps (num_gfr=5,
# num_mcmc=100). These do not scale with --bart-sweeps.
RECIPES = {
    "xbart": {"gfr": 40},
    "stochtree": {"gfr": 5, "mcmc": 100},
}
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
MARKERS = {"cpu": "o", "gpu": "D"}
# ticks at durations people read, rather than at powers of ten of a second
TIME_TICKS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 60, 600, 3600, 36000, 86400]
TIME_TICKS += [10 * 86400, 100 * 86400]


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


def decimal_year(iso: str) -> float:
    """Convert a YYYY-MM-DD date to a fractional year."""
    day = date.fromisoformat(iso)
    start = date(day.year, 1, 1)
    return day.year + (day - start).days / (date(day.year + 1, 1, 1) - start).days


def format_seconds(seconds: float, _pos=None) -> str:
    """Format a duration with the unit that keeps the number readable."""
    if seconds >= 2 * 86400:
        return f"{seconds / 86400:.3g} d"
    for scale, unit in ((3600, "h"), (60, "min"), (1, "s"), (1e-3, "ms"), (1e-6, "μs")):
        if seconds >= scale:
            return f"{seconds / scale:.3g} {unit}"
    return f"{seconds:.1g} s"


def load_points(
    path: Path | list[Path], n: int | None, bart_sweeps: int
) -> tuple[list[Point], int]:
    """Read the results and reduce them to one point per release and device.

    The time of a point is the one of a sweep of 200 trees, times `bart_sweeps`
    for BART, or the mix of sweeps in `RECIPES` for the samplers listed there.

    A release that was not timed at the requested `n` (it hit the timeout at a
    smaller one) is extrapolated linearly in `n` from the sizes it has.
    """
    # the last record of each (unit, dataset) wins, so that reruns replace
    # several files are the parts of one benchmark timed on different machines
    # (say the cpu configs on one and the gpu ones on another), so they should
    # not time the same units: where they do, the later file wins
    paths = [path] if isinstance(path, Path) else path
    records = {}
    for line in (line for path in paths for line in path.read_text().splitlines()):
        record = json.loads(line)
        # the "learned" flag is not a filter: with the few units of work a slow
        # release gets, the test error can still sit above the sd of y
        if record["status"] == "ok":
            records[record["key"], record["n"]] = record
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
            config = " + ".join(f"{count} {name}" for name, count in recipe.items())
        else:
            # a fit is that many sweeps of the fastest config, among those
            # timed at this size if any: a config that could not run here (for
            # lack of memory, say) does not win on an extrapolated time
            config = min(configs, key=lambda name: (configs[name][1], configs[name][0]))
            sweep_s, extrapolated, _ = configs[config]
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
            )
        )
    return sorted(points, key=lambda point: point.year), n


def machines(path: Path | list[Path]) -> str:
    """Name the processors the timings come from, e.g. for a caption."""
    paths = [path] if isinstance(path, Path) else path
    names: dict[str, set[str]] = {"cpu": set(), "gpu": set()}
    for line in (line for path in paths for line in path.read_text().splitlines()):
        record = json.loads(line)
        if record["status"] == "ok":
            names[record["device"]].add(record["machine"][record["device"]])
    return "; ".join(
        f"{device.upper()} configs on {' / '.join(sorted(found))}"
        for device, found in names.items()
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


def place_labels(
    fig, ax, labels: list[tuple[Point, str]], obstacles: list, **style
) -> None:
    """Put each release label next to its point, where it overlaps the least.

    Greedy: for each label in turn, try a few positions around the point and
    keep the one that overlaps the fewest labels already placed, other points
    and `obstacles` (artists, e.g. the legend).
    """
    renderer = fig.canvas.get_renderer()
    taken = [artist.get_window_extent(renderer) for artist in obstacles]
    anchors = [
        ax.transData.transform((point.year, point.time_s)) for point, _ in labels
    ]
    frame = ax.get_window_extent(renderer)
    positions = [
        (
            dx,
            dy,
            "left" if dx > 0 else "right" if dx < 0 else "center",
            "bottom" if dy > 0 else "top",
        )
        for dy in (6, -6, 17, -17, 28, -28)
        for dx in (6, -6, 0)
    ]
    for point, label in sorted(labels, key=lambda item: item[0].year):
        best = None
        for dx, dy, ha, va in positions:
            text = ax.annotate(
                label,
                (point.year, point.time_s),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                **style,
            )
            box = text.get_window_extent(renderer).expanded(1.03, 1.15)
            cost = (
                10 * sum(box.overlaps(other) for other in taken)
                + 4 * sum(box.contains(*anchor) for anchor in anchors)
                + 20
                * (
                    not frame.contains(box.x0, box.y0)
                    or not frame.contains(box.x1, box.y1)
                )
                + 0.01 * positions.index((dx, dy, ha, va))
            )
            if best is None or cost < best[0]:
                if best is not None:
                    best[1].remove()
                best = (cost, text, box)
            else:
                text.remove()
        taken.append(best[2])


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
        ],
        help="result files of the harness; the default is the cpu configs timed"
        " on the Apple M1 Pro and the gpu ones on the RTX PRO 5000",
    )
    parser.add_argument(
        "-n", type=int, default=None, help="training set size (default: the largest)"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "plots" / "timeline.pdf")
    parser.add_argument(
        "--until",
        type=float,
        default=None,
        help="right end of the time axis, as a year",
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
    args = parser.parse_args()

    points, n = load_points(args.results, args.n, args.bart_sweeps)
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)

    labels: list[tuple[Point, str]] = []
    last_year = max(point.year for point in points)
    for group, color in COLORS.items():
        members = [point for point in points if point.group == group]
        if not members:
            continue
        front = frontier(members)
        on_front = set(front)

        # every release, the ones off the frontier pushed back
        for point in members:
            emphasized = point in on_front
            ax.plot(
                point.year,
                point.time_s,
                MARKERS[point.device],
                markersize=7.5 if emphasized else 4.5,
                markerfacecolor=SURFACE if point.extrapolated else color,
                markeredgecolor=color if point.extrapolated else SURFACE,
                markeredgewidth=1.5 if emphasized or point.extrapolated else 0.5,
                alpha=1.0 if emphasized else 0.35,
                zorder=3 if emphasized else 2,
            )

        # the frontier, as the best time available at each date
        ax.step(
            [point.year for point in front] + [last_year],
            [point.time_s for point in front] + [front[-1].time_s],
            where="post",
            color=color,
            linewidth=2,
            solid_joinstyle="round",
            zorder=2.5,
        )

        # label where an implementation takes the frontier and where it leaves it
        for i, point in enumerate(front):
            first = i == 0 or front[i - 1].impl != point.impl
            last = i == len(front) - 1 or front[i + 1].impl != point.impl
            if first or last:
                label = f"{point.impl} {point.version}" + (
                    " (GPU)" if point.device == "gpu" else ""
                )
                labels.append((point, label))

        work = WORK_NAMES[group].format(args.bart_sweeps)
        print(f"\n{GROUP_NAMES[group]} frontier at n = {n:_}, time for {work}:")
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
        (decimal_year(day), label.replace("\\n", "\n"), INK_SECONDARY)
        for day, label in args.mark
    ]
    until = args.until or last_year + (25 if forecast is not None else 1)
    singularity = None
    if forecast is not None:
        print()
        trend.print_report(forecast)
        stats = trend.summary(forecast)

        def when(year: float) -> str:
            return f"{year:.0f}" if math.isfinite(year) else "never"

        singularity = (
            f"Bayesian singularity\nmedian {when(stats['passage'])}, "
            f"90% from {when(stats['passage_lo'])} to {when(stats['passage_hi'])}\n"
            f"{stats['passage_by_2040']:.0%} by 2040, {stats['passage_by_2050']:.0%} by 2050"
        )
        if stats["passage"] <= until:
            marks.append((stats["passage"], singularity, INK))
            singularity = None
    # a halo in the surface color keeps text readable where it crosses a line
    halo = [patheffects.withStroke(linewidth=2.5, foreground=SURFACE)]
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
                linewidth=1.2,
                linestyle="--",
                zorder=2,
            )
    shown = sorted(mark for mark in marks if mark[0] <= until)
    notes = []
    if singularity is not None:
        # the median is off the axis, or never: say so at the right edge
        notes.append(None)
        notes[-1] = ax.annotate(
            singularity,
            (1, 1),
            xycoords="axes fraction",
            xytext=(-4, -4),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=8,
            color=INK,
            path_effects=halo,
        )
    for i, (year, label, color) in enumerate(shown):
        ax.axvline(year, color=color, linewidth=1, linestyle="--", zorder=1)
        # stagger downwards, since these dates can be close to each other
        notes.append(None)
        notes[-1] = ax.annotate(
            label,
            (year, 1),
            xycoords=("data", "axes fraction"),
            xytext=(-4, -4 - 40 * i),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=8,
            color=INK_SECONDARY,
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
    ax.set_ylabel(
        f"running time (n = {n:,}, p = 100)".replace(",", " "),
        color=INK_SECONDARY,
    )
    ax.set_xlabel("release date", color=INK_SECONDARY)
    ax.annotate(
        machines(args.results),
        (1, 0),
        xycoords="axes fraction",
        xytext=(0, -30),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=7,
        color=INK_SECONDARY,
    )
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_SECONDARY, which="both", length=0)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(AXIS)

    handles = [
        Line2D(
            [],
            [],
            color=color,
            linewidth=2,
            label=f"{GROUP_NAMES[group]}, {WORK_NAMES[group].format(args.bart_sweeps)}: best available",
        )
        for group, color in COLORS.items()
    ]
    handles += [
        Line2D(
            [],
            [],
            color=INK_SECONDARY,
            marker=MARKERS["cpu"],
            linestyle="",
            markersize=7,
            label="CPU release",
        ),
        Line2D(
            [],
            [],
            color=INK_SECONDARY,
            marker=MARKERS["gpu"],
            linestyle="",
            markersize=7,
            label="GPU release",
        ),
        Line2D(
            [],
            [],
            color=INK_SECONDARY,
            marker="o",
            linestyle="",
            markersize=4.5,
            alpha=0.35,
            label="slower than an earlier release",
        ),
    ]
    if any(point.extrapolated for point in points):
        handles.append(
            Line2D(
                [],
                [],
                color=INK_SECONDARY,
                marker="o",
                linestyle="",
                markersize=7,
                markerfacecolor=SURFACE,
                label="extrapolated from smaller n",
            )
        )
    if forecast is not None:
        handles.append(
            Line2D(
                [],
                [],
                color=INK_SECONDARY,
                linewidth=1.2,
                linestyle="--",
                label="forecast: median and 90% interval",
            )
        )
    legend = ax.legend(
        handles=handles,
        loc="lower left",
        frameon=False,
        fontsize=8,
        labelcolor=INK_SECONDARY,
    )

    # the release labels last, once everything they must keep clear of is there
    fig.canvas.draw()
    place_labels(
        fig,
        ax,
        labels,
        [legend, *notes],
        fontsize=8,
        color=INK,
        path_effects=halo,
        zorder=4,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(args.out.with_suffix(".png"), bbox_inches="tight", dpi=200)
    print(f"\nwrote {args.out} and {args.out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
