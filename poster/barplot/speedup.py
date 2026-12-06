"""The speed-up of bartz on GPU over dbarts: the "500x" of the article.

The article reads it off the lines of its main timing figure (`time-single`:
time per MCMC iteration against the training set size n, at p = 100 with 200
trees) in two steps, because dbarts was not timed at the sizes where the GPU
gains the most:

- on the same CPU, bartz is about 5 times faster than dbarts at large n;
- at large n, bartz is about 100 times faster on GPU than on that CPU.

Here each step is the ratio of the two times at the largest n at which both
were measured, and the speed-up is the product of the two.

In terms of times, this compares bartz on GPU with dbarts at the larger of the
two sizes, where the time of dbarts is extrapolated: its ratio to bartz on the
same CPU is assumed to stay what it is at the largest n dbarts was timed at.

Run in the repo environment: `uv run python poster/barplot/speedup.py`.
"""

import json
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from math import floor, log10
from pathlib import Path
from typing import NamedTuple

RESULTS = Path(__file__).resolve().parents[2] / "results"
# the three lines of the figure that the article compares
DBARTS = RESULTS / "benchmark-dbarts-Apple_M1_Pro.json"
BARTZ_CPU = RESULTS / "benchmark-bartz-Apple_M1_Pro.json"
BARTZ_GPU = RESULTS / "benchmark-bartz-NVIDIA_RTX_PRO_5000_Blackwell.json"


class Series(NamedTuple):
    """One line of the figure: the results of `benchmark` for a package on a device."""

    package: str
    device: str
    setting: dict[str, int]
    """What else the benchmark fixed: the number of trees and of predictors."""
    times: dict[int, float]
    """Seconds per MCMC iteration at each training set size."""

    @property
    def name(self) -> str:
        """For messages."""
        return f"{self.package} on {self.device}"


class Speedup(NamedTuple):
    """How much faster bartz on GPU is than dbarts, and the times that say so."""

    dbarts: Series
    bartz_cpu: Series
    bartz_gpu: Series
    cpu_n: int
    """The largest n at which dbarts and bartz were both timed on the CPU."""
    cpu_gain: float
    """How many times faster bartz is than dbarts there."""
    n: int
    """The largest n at which bartz was timed on both devices."""
    gpu_gain: float
    """How many times faster bartz is on GPU than on CPU there."""

    @property
    def factor(self) -> float:
        """How many times faster bartz on GPU is than dbarts."""
        return self.cpu_gain * self.gpu_gain

    @property
    def bartz_s(self) -> float:
        """Seconds per iteration of bartz on GPU at `n`, measured."""
        return self.bartz_gpu.times[self.n]

    @property
    def dbarts_s(self) -> float:
        """Seconds per iteration of dbarts at `n`, extrapolated from `cpu_n`."""
        return self.cpu_gain * self.bartz_cpu.times[self.n]


def load_series(path: Path) -> Series:
    """Read a results file of `benchmark`."""
    content = json.loads(path.read_text())
    results = content.pop("results")
    return Series(
        package=content.pop("package"),
        device=content.pop("device_kind"),
        setting=content,
        times=dict(zip(results["n"], results["time_per_iter"], strict=True)),
    )


def gain(slow: Series, fast: Series) -> tuple[int, float]:
    """Compare two lines at the largest n at which both were timed.

    Returns
    -------
    That n, and how many times faster `fast` is there.
    """
    common = slow.times.keys() & fast.times.keys()
    if not common:
        msg = f"{slow.name} and {fast.name} were not timed at any common n"
        raise ValueError(msg)
    n = max(common)
    return n, slow.times[n] / fast.times[n]


def compute(dbarts: Series, bartz_cpu: Series, bartz_gpu: Series) -> Speedup:
    """Chain the gain of bartz over dbarts on CPU and the one of the GPU over the CPU."""
    packages = (dbarts.package, bartz_cpu.package, bartz_gpu.package)
    if packages != ("dbarts", "bartz", "bartz"):
        msg = f"expected the lines of dbarts, bartz and bartz, got {packages}"
        raise ValueError(msg)
    if not dbarts.setting == bartz_cpu.setting == bartz_gpu.setting:
        msg = "the three lines are not of the same setting: " + ", ".join(
            str(series.setting) for series in (dbarts, bartz_cpu, bartz_gpu)
        )
        raise ValueError(msg)
    if dbarts.device != bartz_cpu.device or bartz_gpu.device == bartz_cpu.device:
        msg = (
            "expected dbarts and bartz on one device and bartz on another, got "
            f"{dbarts.device}, {bartz_cpu.device} and {bartz_gpu.device}"
        )
        raise ValueError(msg)
    cpu_n, cpu_gain = gain(dbarts, bartz_cpu)
    n, gpu_gain = gain(bartz_cpu, bartz_gpu)
    if n in dbarts.times:
        # then there is nothing to chain, and the names here would be wrong
        msg = f"dbarts was timed at n={n} too: compare it to bartz on GPU directly"
        raise ValueError(msg)
    return Speedup(dbarts, bartz_cpu, bartz_gpu, cpu_n, cpu_gain, n, gpu_gain)


def round_digits(value: float, digits: int) -> float:
    """Round to that many significant digits."""
    return round(value, digits - 1 - floor(log10(abs(value))))


def format_time(seconds: float, digits: int = 3) -> str:
    """Format a duration with the unit that keeps the number readable."""
    for scale, unit in ((86400, "d"), (3600, "h"), (60, "m"), (1, "s"), (1e-3, "ms")):
        if seconds >= scale:
            return f"{round_digits(seconds / scale, digits):g} {unit}"
    return f"{round_digits(seconds * 1e6, digits):g} μs"


def report(speedup: Speedup, iterations: int) -> str:
    """Spell out the computation."""
    s = speedup
    setting = ", ".join(f"{name} = {value}" for name, value in s.dbarts.setting.items())

    def step(slow: Series, fast: Series, n: int, ratio: float) -> str:
        return (
            f"{slow.name} / {fast.name}, at n = {n}:\n"
            f"    {format_time(slow.times[n])} / {format_time(fast.times[n])}"
            f" per iteration = {ratio:.3g}"
        )

    return "\n".join(
        [
            f"setting: {setting}",
            step(s.dbarts, s.bartz_cpu, s.cpu_n, s.cpu_gain),
            step(s.bartz_cpu, s.bartz_gpu, s.n, s.gpu_gain),
            f"speed-up: {s.cpu_gain:.3g} x {s.gpu_gain:.3g} = {s.factor:.3g}",
            f"{iterations} iterations at n = {s.n}:",
            f"    {s.bartz_gpu.name}: {format_time(iterations * s.bartz_s)}, measured",
            (
                f"    {s.dbarts.name}: {format_time(iterations * s.dbarts_s)},"
                f" extrapolated from n = {s.cpu_n}"
            ),
        ]
    )


def add_arguments(parser: ArgumentParser) -> None:
    """Add the options that say what to compare."""
    parser.add_argument("--dbarts", type=Path, default=DBARTS, help="results file")
    parser.add_argument(
        "--bartz-cpu", type=Path, default=BARTZ_CPU, help="results file"
    )
    parser.add_argument(
        "--bartz-gpu", type=Path, default=BARTZ_GPU, help="results file"
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=1000,
        help="MCMC iterations that the times are quoted for",
    )


def from_arguments(args) -> Speedup:
    """Compute the speed-up from the files given on the command line."""
    return compute(
        load_series(args.dbarts),
        load_series(args.bartz_cpu),
        load_series(args.bartz_gpu),
    )


def main() -> None:
    """Entry point."""
    parser = ArgumentParser(
        description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter
    )
    add_arguments(parser)
    args = parser.parse_args()
    print(report(from_arguments(args), args.iterations))


if __name__ == "__main__":
    main()
