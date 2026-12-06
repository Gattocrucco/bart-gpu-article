"""Plot the software timeline: running time against release date.

Reads the records written by `harness.py` and draws, for BART and for the
non-Bayesian tree ensembles separately, every timed release and the frontier
(the best time available at each date). The time is the one to build 200 trees
for boosting and bagging, and to run 1000 MCMC iterations of a 200-tree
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
from itertools import combinations, pairwise
from pathlib import Path
from typing import NamedTuple

import matplotlib as mpl
import numpy as np
from matplotlib import patheffects
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = Path(__file__).resolve().parent

# draw off screen: the backend of macOS, which is the default there, cuts the
# size of a figure down to whole pixels
mpl.use("agg")

COLORS = {"bart": "#ff0000", "other": "#000000"}
GROUP_NAMES = {"bart": "BART", "other": "tree boosting and bagging"}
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
# the outlines of the markers as matplotlib draws them, in units of the size of
# the marker: the triangle and the diamond (a square turned by 45 degrees) by
# their corners, the circle as a polygon of 16 sides
OUTLINES = {
    "^": np.array([(0, 1), (-1, -1), (1, -1)]) / 2,
    "D": np.array([(0, 1), (1, 0), (0, -1), (-1, 0)]) / math.sqrt(2),
    "o": np.array([(np.cos(t), np.sin(t)) for t in np.arange(16) * np.pi / 8]) / 2,
}
# how the legend names the processors, where their full names are long
SHORT_NAMES = {
    "Apple M1 Pro": "M1 Pro",
    "NVIDIA RTX PRO 5000 Blackwell": "Nvidia RTX PRO 5000",
}
# how much faster than the best time before it a release must be for its label
# to be one that can not be left out, like those of the two ends of a frontier
LABEL_STEP = 1.5
# The positions of a label around its marker: the direction, as the signs of x
# and y; for a label straight beside, above or below, how far it slides along
# that side, as a fraction of its own size; and a cost of taste. To the right
# of the marker reads first, then to its left and at its corners.
DIRECTIONS = [
    (1, 0, 0, 0.0),
    (-1, 0, 0, 0.3),
    (1, 1, 0, 0.4),
    (1, -1, 0, 0.4),
    (-1, 1, 0, 0.6),
    (-1, -1, 0, 0.6),
    *((1, 0, slide, 0.5) for slide in (0.35, -0.35)),
    *((-1, 0, slide, 0.7) for slide in (0.35, -0.35)),
    (0, 1, 0, 0.8),
    (0, -1, 0, 0.8),
    *((0, dy, slide, 1.0) for dy in (1, -1) for slide in (0.35, -0.35)),
]
# the gaps between a marker and its label, in points: next to it, and farther
# for a label tied to its marker by a line
GAPS = (2, 4.5, 8)
LEADER_GAPS = (14, 24, 36)
# a label names the marker nearest to it only if every other frontier marker is
# this many times as far from it or more, plus this many points (see
# `candidates` for the faded markers)
CLEAR_RATIO = 1.5
CLEAR_MARGIN = 2
# the part of its distance that counts for a frontier marker level with a
# label, or straight above or below it
ALIGNED = 0.6
# the space between a leader line and the label or the marker, in points
LEADER_SHRINK = 1.5
# the space that a label keeps on its left and right from other labels, in
# points; 1 point above and below
LABEL_SPACE = 3
# how many orders of the labels to try, and the cost of what must not happen
TRIALS = 40
BIG = 1e6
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
    # its name in the figure, where the catalog gives one
    label: str | None = None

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


class Release(NamedTuple):
    """What the figure takes from the catalog about a release."""

    date: str
    # its name in the figure, if not its package and version
    label: str | None
    # which cpu configs run on more than one thread, by name
    parallel: dict[str, bool]
    # whether its time at a size it was not timed at can be had from the
    # smaller ones: not if it is known to grow faster than n
    extrapolate: bool = True


def load_catalog() -> dict[tuple[str, str], Release]:
    """Read from the catalogs the facts about the releases, by (impl, version).

    The results do not say which configs are parallel: the harness offers the
    same threads to every driver, and whether a release uses them is a fact
    about the release. They do say the date, but as the catalog had it when
    the release was timed, and a date may be corrected afterwards.
    """
    out = {}
    for path in sorted((ROOT / "impls").glob("*/releases.json")):
        for release in json.loads(path.read_text())["releases"]:
            out[release["impl"], release["version"]] = Release(
                date=release["date"],
                label=release.get("label"),
                parallel={
                    config["name"]: config["parallel"]
                    for config in release["configs"]
                    if "parallel" in config
                },
                extrapolate=release.get("extrapolate", True),
            )
    return out


def load_points(
    path: Path | list[Path], n: int | None, bart_sweeps: int
) -> tuple[list[Point], int]:
    """Read the results and reduce them to one point per release and device.

    The time of a point is the one of a sweep of 200 trees, times `bart_sweeps`
    for BART, or the mix of sweeps in `RECIPES` for the samplers listed there.

    A release that was not timed at the requested `n` (it hit the timeout at a
    smaller one) is extrapolated linearly in `n` from the sizes it has, or left
    out if the catalog says `"extrapolate": false`.

    Raises `ValueError` if a timing is not of the release it is filed under,
    i.e., its driver reported another version, and `KeyError` if the catalog
    does not say whether a cpu config is parallel. The date of a release is
    the one in the catalog, if it is still there.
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

    catalog = load_catalog()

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
            release = catalog.get((record["impl"], record["version"]))
            if release and not release.extrapolate:
                continue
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
        release = catalog.get((impl, version))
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
                year=decimal_year(release.date if release else record["date"]),
                time_s=time_s,
                extrapolated=extrapolated,
                parallel=device == "gpu"
                or any(catalog[impl, version].parallel[name] for name in used),
                label=release.label if release else None,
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


def marker_size(point: Point, emphasized: bool) -> tuple[float, float]:
    """The size of the marker of a point and the width of its edge, in points.

    The points of a frontier stand out, the others are smaller; an
    extrapolated point is hollow, with a thicker edge to make up for it.
    """
    size = 7.5 if emphasized else 4.5
    edge = 1.5 if point.extrapolated else 1 if emphasized else 0.5
    return size, edge


def label_text(point: Point) -> str:
    """The name of a release in the figure: its package and version.

    The catalog gives another one where the version would mislead: for code
    that has none, and for code dated by its paper where what survives, and
    was timed, is a later release.
    """
    return point.label or f"{point.impl} {point.version}"


def cuts(starts: np.ndarray, stops: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Whether segments pass through boxes.

    The points of the ends of the segments end with an axis of (x, y), the
    boxes with one of (x0, y0, x1, y1); the other axes broadcast, here and in
    the other functions of geometry below.

    This is the clipping of Liang and Barsky: the part of the segment inside
    the box is the overlap of the intervals of its parameter between the two
    sides of the box in x, and in y.
    """
    low, high = 0.0, 1.0
    for axis in (0, 1):
        start = starts[..., axis]
        step = stops[..., axis] - start
        near = boxes[..., axis] - start
        far = boxes[..., axis + 2] - start
        # a segment parallel to the sides is between them all along, or never
        between = (near <= 0) & (far >= 0)
        flat = step == 0
        with np.errstate(divide="ignore", invalid="ignore"):
            enter = np.minimum(near / step, far / step)
            leave = np.maximum(near / step, far / step)
        low = np.maximum(low, np.where(flat, np.where(between, -np.inf, np.inf), enter))
        high = np.minimum(
            high, np.where(flat, np.where(between, np.inf, -np.inf), leave)
        )
    return low <= high


def crosses(
    starts: np.ndarray, stops: np.ndarray, starts2: np.ndarray, stops2: np.ndarray
) -> np.ndarray:
    """Whether segments cross other segments, more than touching them."""

    def side(a, b, c):
        ab, ac = b - a, c - a
        return np.sign(ab[..., 0] * ac[..., 1] - ab[..., 1] * ac[..., 0])

    return (side(starts, stops, starts2) * side(starts, stops, stops2) < 0) & (
        side(starts2, stops2, starts) * side(starts2, stops2, stops) < 0
    )


def segment_distance(
    starts: np.ndarray, stops: np.ndarray, xy: np.ndarray
) -> np.ndarray:
    """The distance of points from segments."""
    step = stops - starts
    along = np.sum((xy - starts) * step, axis=-1) / np.sum(step * step, axis=-1)
    nearest = starts + np.clip(along, 0, 1)[..., None] * step
    return np.hypot(*np.moveaxis(xy - nearest, -1, 0))


def overlaps(boxes: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Whether boxes overlap other boxes."""
    return (
        (boxes[..., 0] < boxes2[..., 2])
        & (boxes2[..., 0] < boxes[..., 2])
        & (boxes[..., 1] < boxes2[..., 3])
        & (boxes2[..., 1] < boxes[..., 3])
    )


def reach(outline: np.ndarray, ways: np.ndarray) -> np.ndarray:
    """How far an outline around the origin reaches in some directions.

    `outline` holds the vertices of a convex polygon along its last axis but
    one, and `ways` unit vectors along its last axis, broadcasting with the
    vertices; the result is the largest projection of a vertex on each.
    """
    return np.einsum("...kj,...j->...k", outline, ways).max(axis=-1)


class Scene(NamedTuple):
    """What the labels must keep clear of, in display units.

    The markers are given by their centres; their outlines, polygons around
    the centre, padded to one number of vertices by repeating one; half the
    width of their edges; and the radius of the circle that holds them. The
    lines are given by their segments, each with the clearance that a label
    keeps from it and the line that it is part of.
    """

    figure_pt: float  # display units in a point of the figure
    pt: float  # and in a point of the plot before enlarging
    frame: np.ndarray  # the axes, as x0, y0, x1, y1
    fixed: np.ndarray  # the boxes of the obstacles
    centres: np.ndarray
    outlines: np.ndarray
    edges: np.ndarray
    radii: np.ndarray
    emphasized: np.ndarray  # whether a marker is of a frontier point
    starts: np.ndarray  # the ends of the segments
    stops: np.ndarray
    clearances: np.ndarray
    areas: np.ndarray  # the box of each segment with its clearance
    directions: np.ndarray  # unit vectors along the segments
    parts: np.ndarray  # whether each segment is part of each line
    fronts: list[np.ndarray]  # the points of each frontier, by date


def make_scene(
    fig,
    ax,
    fronts: dict[str, list[Point]],
    points: list[Point],
    lines: list,
    obstacles: list,
    scale: float,
) -> Scene:
    """Measure the markers of `points`, `lines` and `obstacles` in the axes.

    `fronts` are the frontiers, `lines` and `obstacles` artists. The sizes in
    points are the ones of a plot with a 10 pt font, times `scale`.
    """
    renderer = fig.canvas.get_renderer()
    figure_pt = fig.dpi / 72
    pt = scale * figure_pt
    on_front = {point for front in fronts.values() for point in front}
    emphasized = np.array([point in on_front for point in points])
    vertices = max(len(outline) for outline in OUTLINES.values())
    outlines, edges = [], []
    for point, big in zip(points, emphasized, strict=True):
        size, edge = marker_size(point, big)
        outline = OUTLINES[point.marker]
        outline = np.r_[outline, outline[-1:].repeat(vertices - len(outline), 0)]
        outlines.append(outline * size * pt)
        edges.append(edge / 2 * pt)
    outlines, edges = np.array(outlines), np.array(edges)

    # the clearance of a line is half its width and a point
    segments, parts = [], []
    for k, line in enumerate(lines):
        path = line.get_transform().transform(line.get_xydata())
        clearance = line.get_linewidth() * figure_pt / 2 + pt
        for start, stop in pairwise(path):
            if any(start != stop):
                segments.append((*start, *stop, clearance))
                parts.append(k)
    segments = np.array(segments).reshape(-1, 5)
    starts, stops, clearances = segments[:, :2], segments[:, 2:4], segments[:, 4]
    areas = np.c_[np.minimum(starts, stops), np.maximum(starts, stops)]
    directions = (stops - starts) / np.hypot(*(stops - starts).T)[:, None]

    to_display = ax.transData.transform
    obstacles = [artist.get_window_extent(renderer).extents for artist in obstacles]
    return Scene(
        figure_pt=figure_pt,
        pt=pt,
        frame=np.array(ax.get_window_extent(renderer).extents),
        fixed=np.array(obstacles).reshape(-1, 4),
        centres=to_display([(point.year, point.time_s) for point in points]),
        outlines=outlines,
        edges=edges,
        radii=np.hypot(outlines[..., 0], outlines[..., 1]).max(axis=1) + edges,
        emphasized=emphasized,
        starts=starts,
        stops=stops,
        clearances=clearances,
        areas=areas + clearances[:, None] * [-1, -1, 1, 1],
        directions=directions,
        parts=np.equal.outer(parts, range(len(lines))),
        fronts=[
            to_display([(point.year, point.time_s) for point in front])
            for front in fronts.values()
        ],
    )


def count_lines(scene: Scene, hits: np.ndarray) -> np.ndarray:
    """How many lines are met, given whether each segment is.

    The segments run along the last axis of `hits`. A line counts once however
    many of its segments are met, as at a corner.
    """
    return (hits.astype(int) @ scene.parts > 0).sum(axis=-1)


def in_band(scene: Scene, xy: np.ndarray) -> np.ndarray:
    """Whether points are between the two frontiers, if there are two.

    The level of a frontier at a date is that of its last point by then, or
    of its first point before it.
    """
    if len(scene.fronts) != 2:
        return np.zeros(len(xy), dtype=bool)
    levels = []
    for front in scene.fronts:
        last = np.searchsorted(front[:, 0], xy[:, 0], side="right") - 1
        levels.append(front[np.maximum(last, 0), 1])
    return (np.minimum(*levels) < xy[:, 1]) & (xy[:, 1] < np.maximum(*levels))


def marker_gaps(scene: Scene, boxes: np.ndarray) -> np.ndarray:
    """The gap between each box and each marker, negative where they overlap.

    From the point of the box nearest to the centre of the marker, it is the
    distance to the centre less how far the outline of the marker, with its
    edge, reaches that way.
    """
    towards = np.clip(scene.centres, boxes[:, None, :2], boxes[:, None, 2:])
    towards -= scene.centres
    distances = np.hypot(towards[..., 0], towards[..., 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        ways = towards / distances[..., None]
    gaps = distances - reach(scene.outlines, ways) - scene.edges
    return np.where(distances > 0, gaps, -scene.radii)


def spots(
    centre: np.ndarray,
    outline: np.ndarray,
    edge: float,
    size: tuple[float, float],
    pt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The candidate positions of a label around its marker.

    Returns the boxes of the label, in display units, the cost of taste of
    each, and which of them stand off with a leader line. `outline` and `edge`
    are those of the marker, and `size` the width and height of the label, in
    display units; `pt` is the display units in a point.
    """
    width, height = size
    boxes, costs, leaders = [], [], []
    for gaps, leader in ((GAPS, False), (LEADER_GAPS, True)):
        for gap in gaps:
            for dx, dy, slide, taste in DIRECTIONS:
                # the corner, or the middle of the side, of the label that is
                # nearest to the marker is at the gap from its outline
                way = np.array([dx, dy]) / math.hypot(dx, dy)
                far = reach(outline, way) + edge + gap * pt
                x = centre[0] + way[0] * far - width * (dx < 0)
                y = centre[1] + way[1] * far - height * (dy < 0)
                if not dx:
                    x -= width * (0.5 - slide)
                if not dy:
                    y -= height * (0.5 - slide)
                boxes.append((x, y, x + width, y + height))
                costs.append(taste + 0.25 * gap + (20 if leader else 0))
                leaders.append(leader)
    return np.array(boxes), np.array(costs), np.array(leaders)


class Label(NamedTuple):
    """A label of a frontier point and its candidate positions.

    The arrays run over the positions, in display units; a label that may go
    without a place has, as its last position, none at all, with a box of NaNs.
    """

    point: Point
    marker: int  # the index of the point among the markers
    must: bool
    boxes: np.ndarray  # the text, as x0, y0, x1, y1
    spaced: np.ndarray  # the text with the space it keeps from other labels
    leaders: np.ndarray  # whether the label is tied to its point by a line
    starts: np.ndarray  # the ends of the line, where it has one
    stops: np.ndarray
    costs: np.ndarray  # what each position costs by itself


def candidates(
    scene: Scene,
    point: Point,
    marker: int,
    size: tuple[float, float],
    must: bool,
    step: float,
) -> Label:
    """The label of a frontier point, with what each of its positions costs.

    `marker` is the index of the point among the markers of `scene`, `size`
    the width and height of its text, and `step` how many times faster it
    made its frontier. A label that must be placed has all its positions; one
    that need not has only the clean ones, and that of being left out.
    """
    pt = scene.pt
    centre = scene.centres[marker]
    outline, edge = scene.outlines[marker], scene.edges[marker]
    boxes, costs, leaders = spots(centre, outline, edge, size, pt)
    if not must:
        boxes, costs, leaders = boxes[~leaders], costs[~leaders], leaders[~leaders]
    rows = (slice(None), None)
    padded = boxes + [-pt, -pt, pt, pt]
    # two labels on one line need about a word space between them, or they
    # read as one
    spaced = boxes + [-LABEL_SPACE * pt, -pt, LABEL_SPACE * pt, pt]

    # what the label covers
    outside = np.any(padded[:, :2] < scene.frame[:2], axis=1) | np.any(
        padded[:, 2:] > scene.frame[2:], axis=1
    )
    blocked = overlaps(padded[rows], scene.fixed).sum(axis=1)
    widened = boxes[rows] + scene.clearances[:, None] * [-1, -1, 1, 1]
    crossed = count_lines(scene, cuts(scene.starts, scene.stops, widened))
    gaps = marker_gaps(scene, boxes)
    covered = gaps < pt

    # Whether it is clear which marker the label names. Next to its marker,
    # the other markers must be farther by a wide margin; a faded marker, of
    # a release off the frontiers, by a smaller one, since only frontier
    # points have labels and it does not look like them, and by none if it
    # touches the marker, as it then reads as a part of it. A label with a
    # line must only keep away from the other markers. A frontier marker
    # level with the label, or straight above or below it, counts as nearer
    # than it is, since that is where a label usually is with respect to its
    # marker.
    level_with = (boxes[:, None, 1] <= scene.centres[:, 1]) & (
        scene.centres[:, 1] <= boxes[:, None, 3]
    )
    in_line = (boxes[:, None, 0] <= scene.centres[:, 0]) & (
        scene.centres[:, 0] <= boxes[:, None, 2]
    )
    gaps *= np.where((level_with | in_line) & scene.emphasized, ALIGNED, 1)
    needed = np.where(
        scene.emphasized,
        CLEAR_RATIO * gaps[:, marker, None] + CLEAR_MARGIN * pt,
        gaps[:, marker, None] + CLEAR_MARGIN * pt,
    )
    needed[leaders] = 2 * CLEAR_MARGIN * pt
    apart = np.hypot(*(scene.centres - centre).T)
    touching = apart < scene.radii + scene.radii[marker] + CLEAR_MARGIN * pt
    needed[:, touching & ~scene.emphasized] = -math.inf
    needed[:, marker] = -math.inf
    clear = np.all(gaps >= needed, axis=1)
    # Nor must anything be in the way from the marker to the label: a line,
    # which would put them on two sides of a frontier, or the body of another
    # marker, more than its edge. The way to a line starts halfway out of the
    # marker, so that a line through its middle, such as its own frontier, is
    # not in the way, but one along its edge is.
    nearest = np.clip(centre, boxes[:, :2], boxes[:, 2:])
    way = (nearest - centre) / np.hypot(*(nearest - centre).T)[:, None]
    rim = centre + (reach(outline, way) + edge)[:, None] * way
    inner = (centre + rim) / 2
    across = crosses(inner[rows], nearest[rows], scene.starts, scene.stops)
    between = segment_distance(rim[rows], nearest[rows], scene.centres)
    between = between < scene.radii / 2
    between[:, marker] = False
    clear &= leaders | ~(across.any(axis=1) | between.any(axis=1))

    # A leader is the shortest line from the label to its marker, as
    # matplotlib draws it: clipped by the label padded by 2 points of the
    # figure, and shrunk at both ends. It keeps clear of the lines as a label
    # does; it may cross one, but not run along one, within 30 degrees, as it
    # would merge with it.
    starts = nearest - way * (2 * scene.figure_pt + LEADER_SHRINK * pt)
    stops = rim + way * LEADER_SHRINK * pt
    starts[~leaders] = stops[~leaders] = np.nan
    meets = cuts(starts[rows], stops[rows], scene.areas)
    sines = np.abs(
        way[:, None, 0] * scene.directions[:, 1]
        - way[:, None, 1] * scene.directions[:, 0]
    )
    along = count_lines(scene, meets & (sines < 0.5))
    through = count_lines(scene, meets) - along
    passing = segment_distance(starts[rows], stops[rows], scene.centres)
    passing = passing < scene.radii + pt
    passing[:, marker] = False
    into = cuts(starts[rows], stops[rows], scene.fixed).sum(axis=1)

    # a soft preference to stay out of the band between the two frontiers
    costs = costs + in_band(scene, (boxes[:, :2] + boxes[:, 2:]) / 2)
    if must:
        # A doubt about the marker named costs as much as covering the legend;
        # covering a line or a marker hides data, and costs more than a leader
        # that crosses a line. Leaving the axes costs more than all of these
        # together: out there the label is on the ticks, or cut by the page.
        costs += (
            1000 * outside
            + 100 * blocked
            + 100 * into
            + 100 * ~clear
            + 100 * passing.sum(axis=1)
            + 100 * along
            + 80 * crossed
            + 50 * covered[:, scene.emphasized].sum(axis=1)
            + 10 * covered[:, ~scene.emphasized].sum(axis=1)
            + 30 * through
        )
    else:
        clean = ~outside & ~covered.any(axis=1) & clear
        clean &= (blocked == 0) & (crossed == 0)
        costs = np.where(clean, costs, BIG)
        # the last position is no position at all, at a cost that grows with
        # the step, so that the larger steps are named first
        costs = np.r_[costs, 10 + 10 * math.log2(step)]
        boxes, spaced, starts, stops = (
            np.r_[array, np.full((1, array.shape[1]), np.nan)]
            for array in (boxes, spaced, starts, stops)
        )
        leaders = np.r_[leaders, False]
    return Label(point, marker, must, boxes, spaced, leaders, starts, stops, costs)


def clashes(first: Label, second: Label) -> np.ndarray | None:
    """What the positions of two labels cost each other, or None if they can not meet.

    Two labels must not overlap, nor a line of one cross the other or its line.
    Between two labels that must be placed these are costs; a label that may
    be left out must keep clear of all the others.
    """
    # the box of everything a label may cover, over all its positions
    spans = [
        np.r_[
            np.nanmin(np.r_[label.spaced[:, :2], label.starts], axis=0),
            np.nanmax(np.r_[label.spaced[:, 2:], label.stops], axis=0),
        ]
        for label in (first, second)
    ]
    if not overlaps(*spans):
        return None
    # the positions of the first label down the rows, of the second across
    a, b = (slice(None), None), (None, slice(None))
    hit = (
        overlaps(first.spaced[a], second.spaced[b])
        | (first.leaders[a] & cuts(first.starts[a], first.stops[a], second.spaced[b]))
        | (second.leaders[b] & cuts(second.starts[b], second.stops[b], first.spaced[a]))
        | (
            first.leaders[a]
            & second.leaders[b]
            & crosses(
                first.starts[a], first.stops[a], second.starts[b], second.stops[b]
            )
        )
    )
    return (100 if first.must and second.must else BIG) * hit


def settle(labels: list[Label], seed: int = 0) -> list[int]:
    """Choose a position for each label, minimising the sum of the costs.

    Each label is placed in turn where it costs the least given the ones
    placed before it, and then the labels are moved, one at a time, while that
    lowers the total. This is repeated with the labels in different orders,
    since the first label of a cluster can not tell what the others need, and
    the best outcome is kept. The order is shuffled only among the labels that
    must be placed, which come first; the others follow in the order of
    `labels`, which is that of their priority.

    Last, a label is tried in each of its other positions, with the labels in
    its way moved to wherever they cost the least: this finds room for a label
    that can be placed only if another moves first, which moving one label at
    a time does not.
    """
    clash = {}
    for i, j in combinations(range(len(labels)), 2):
        matrix = clashes(labels[i], labels[j])
        if matrix is not None:
            clash[i, j], clash[j, i] = matrix, matrix.T
    partners = defaultdict(list)
    for i, j in clash:
        partners[i].append(j)

    def costs(i: int, chosen: list[int]) -> np.ndarray:
        """The cost of each position of a label, given those of the others."""
        out = labels[i].costs.copy()
        for j in partners[i]:
            if chosen[j] >= 0:
                out += clash[i, j][:, chosen[j]]
        return out

    def total(chosen: list[int]) -> float:
        """The cost of all the labels at these positions."""
        out = sum(label.costs[a] for label, a in zip(labels, chosen, strict=True))
        return out + sum(
            m[chosen[i], chosen[j]] for (i, j), m in clash.items() if i < j
        )

    must = [i for i, label in enumerate(labels) if label.must]
    rest = [i for i, label in enumerate(labels) if not label.must]
    shuffle = random.Random(seed).shuffle
    best: tuple[float, list[int]] | None = None
    for _ in range(TRIALS):
        chosen = [-1] * len(labels)
        for i in must + rest:
            chosen[i] = int(np.argmin(costs(i, chosen)))
        moved = True
        while moved:
            moved = False
            for i in must + rest:
                options = costs(i, chosen)
                better = int(np.argmin(options))
                if options[better] < options[chosen[i]] - 1e-9:
                    chosen[i], moved = better, True
        if best is None or total(chosen) < best[0]:
            best = (total(chosen), chosen)
        shuffle(must)

    current, chosen = best
    moved = True
    while moved:
        moved = False
        for i in must + rest:
            for a in np.flatnonzero(labels[i].costs < BIG / 2):
                if a == chosen[i]:
                    continue
                trial = chosen.copy()
                trial[i] = a
                for j in partners[i]:
                    if clash[i, j][a, trial[j]]:
                        trial[j] = int(np.argmin(costs(j, trial)))
                if total(trial) < current - 1e-9:
                    current, chosen, moved = total(trial), trial, True
    return chosen


def place_labels(
    fig,
    ax,
    fronts: dict[str, list[Point]],
    points: list[Point],
    lines: list,
    obstacles: list,
    scale: float,
    **style,
) -> None:
    """Name the releases of the frontiers next to their markers.

    Every point of a frontier may get a label. The two ends of each frontier,
    and the releases that lowered it `LABEL_STEP` times or more by themselves,
    must get one, in the least bad position if no position is clean. The others
    get one only where a clean position is left, the larger steps first: a
    staircase of small steps, which is what a fast development looks like once
    enough of its releases are timed, goes without names, while a release with
    room around it gets its own.

    The positions are all around the marker (`DIRECTIONS`), at a few distances
    (`GAPS`). A position is clean if the label stays inside the axes, covers
    none of `lines` (artists), no marker and none of `obstacles` (artists, e.g.
    the legend), and leaves no doubt about which marker it names: the marker
    nearest to it must be its own, with every other frontier marker
    `CLEAR_RATIO` times as far or more, plus `CLEAR_MARGIN`, and nothing in
    between. A label that must be placed and has no clean position next to its
    marker may stand farther away (`LEADER_GAPS`), tied to it by a thin line.
    Among clean positions, the label prefers to be near its marker, to its
    right, and outside the band between the two frontiers, where it could pass
    for a mark of either. See `candidates` for the details.

    The distances are the ones of a plot with a 10 pt font, times `scale`.
    """
    scene = make_scene(fig, ax, fronts, points, lines, obstacles, scale)
    renderer = fig.canvas.get_renderer()

    # the labels, those that must be placed first, then by the size of the step
    entries = []
    for front in fronts.values():
        for i, point in enumerate(front):
            step = front[i - 1].time_s / point.time_s if i else math.inf
            must = i == len(front) - 1 or step >= LABEL_STEP
            entries.append((not must, -step, point.year, points.index(point)))
    labels = []
    for optional, step, _, marker in sorted(entries):
        point = points[marker]
        probe = ax.annotate(label_text(point), (point.year, point.time_s), **style)
        extent = probe.get_window_extent(renderer)
        probe.remove()
        size = (extent.width, extent.height)
        labels.append(candidates(scene, point, marker, size, not optional, -step))

    for label, a in zip(labels, settle(labels), strict=True):
        if np.isnan(label.boxes[a, 0]):
            continue
        point, box = label.point, label.boxes[a]
        centre = scene.centres[label.marker]
        arrow = None
        if label.leaders[a]:
            # from the point of the label nearest to the marker, to just short
            # of the outline of the marker
            nearest = np.clip(centre, box[:2], box[2:])
            way = (nearest - centre) / math.dist(nearest, centre)
            short = reach(scene.outlines[label.marker], way)
            short += scene.edges[label.marker] + LEADER_SHRINK * scene.pt
            arrow = {
                "arrowstyle": "-",
                "color": mpl.rcParams["text.color"],
                "linewidth": 0.75 * scale,
                "relpos": tuple((nearest - box[:2]) / (box[2:] - box[:2])),
                "shrinkA": LEADER_SHRINK * scale,
                "shrinkB": short / scene.figure_pt,
            }
        ax.annotate(
            label_text(point),
            (point.year, point.time_s),
            xytext=(box[:2] - centre) / scene.figure_pt,
            textcoords="offset points",
            ha="left",
            va="bottom",
            arrowprops=arrow,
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

    fronts: dict[str, list[Point]] = {}
    # the lines that the labels of the releases must keep clear of
    lines: list[Line2D] = []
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
            size, edge = marker_size(point, emphasized)
            ax.plot(
                point.year,
                point.time_s,
                point.marker,
                markersize=scale * size,
                markerfacecolor=SURFACE if point.extrapolated else color,
                markeredgecolor=color if point.extrapolated else SURFACE,
                markeredgewidth=scale * edge,
                alpha=1.0 if emphasized else 0.35,
                zorder=3 if emphasized else 2,
            )

        # the frontier, as the best time available at each date
        lines += ax.plot(
            *zip(*corners(front, last_year), strict=True),
            color=color,
            linewidth=2 * scale,
            solid_joinstyle="round",
            zorder=2.5,
        )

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
            lines += ax.plot(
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
        lines.append(
            ax.axvline(year, color=color, linewidth=scale, linestyle="--", zorder=1)
        )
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
        fronts,
        points,
        lines,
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
