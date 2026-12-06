#!/usr/bin/env python3
"""Time the releases listed in impls/*/releases.json, see README.md.

Standard library only, so that it needs no environment on the benchmark
machine: `uv run --no-project --python 3.14 poster/timeline/harness.py ...`.
"""

import fnmatch
import json
import math
import os
import platform
import shutil
import signal
import subprocess
import time
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SWEEP_TREES = 200
MAX_RUNS = 6
MAX_GROWTH = 8


def cpu_model() -> str:
    """Return a human-readable CPU model string."""
    if platform.system() == "Darwin":
        cmd = ["sysctl", "-n", "machdep.cpu.brand_string"]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=False)
        return proc.stdout.strip()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def gpu_model() -> str | None:
    """Return the model of the first NVIDIA GPU, or None without one."""
    if shutil.which("nvidia-smi") is None:
        return None
    cmd = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=False)
    names = proc.stdout.strip().splitlines()
    return names[0].strip() if proc.returncode == 0 and names else None


def pick_cpus(threads: int) -> list[int] | None:
    """Choose the cpus to pin jobs to: one per physical core while they last.

    Returns None where pinning is not available (e.g. macOS).
    """
    if not hasattr(os, "sched_getaffinity") or shutil.which("taskset") is None:
        return None
    seen: set = set()
    primary, siblings = [], []
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            core = (
                (topology / "physical_package_id").read_text().strip(),
                (topology / "core_id").read_text().strip(),
            )
        except OSError:
            core = cpu
        (siblings if core in seen else primary).append(cpu)
        seen.add(core)
    return (primary + siblings)[:threads]


def option(levels: tuple[dict, ...], name: str, default=None):
    """Look a setting up at the most specific level that defines it."""
    for level in levels:
        if name in level:
            return level[name]
    return default


def release_status(release: dict) -> str | None:
    """Whether a release is ready to run on this machine.

    `status` describes the Linux build; a release built on macOS as well says
    so in a separate `mac` entry, because the two are set up independently.
    """
    if platform.system() == "Darwin":
        return release.get("mac", {}).get("status")
    return release.get("status")


def load_units(only: list[str]) -> list[dict]:
    """List the (release, config) pairs to time, optionally filtered by glob."""
    units = []
    for path in sorted((ROOT / "impls").glob("*/releases.json")):
        family = json.loads(path.read_text())
        for release in family["releases"]:
            if release_status(release) != "ok":
                continue
            for config in release["configs"]:
                key = "/".join(
                    [
                        family["family"],
                        release["impl"],
                        release["version"],
                        config["name"],
                    ]
                )
                if only and not any(fnmatch.fnmatch(key, pat) for pat in only):
                    continue
                levels = (config, release, family)

                units.append(
                    {
                        "key": key,
                        "dir": path.parent,
                        "family": family["family"],
                        "impl": release["impl"],
                        "method": release["method"],
                        "version": release["version"],
                        "date": release["date"],
                        "config": config["name"],
                        "device": config.get("device", "cpu"),
                        "default_config": config["name"]
                        == release.get("default_config"),
                        "work_unit": option(levels, "work_unit"),
                        "work_min": option(levels, "work_min", 2),
                        "work_max": option(levels, "work_max", 400),
                        "work_per_thread": option(levels, "work_per_thread", False),
                    }
                )
    return units


def run_once(
    unit: dict,
    data_dir: Path,
    work: int,
    threads: int,
    cpus: list[int] | None,
    timeout: float,
    log_path: Path,
) -> dict:
    """Run a driver once and return its parsed result line."""
    cmd = [
        str(unit["dir"] / "run"),
        unit["impl"],
        unit["version"],
        unit["config"],
        "--data",
        str(data_dir),
        "--work",
        str(work),
        "--threads",
        str(threads),
    ]
    if cpus:
        cmd = ["taskset", "-c", ",".join(map(str, cpus)), *cmd]
    env = dict(
        os.environ,
        TL_COMMON=str(ROOT / "common"),
        OMP_NUM_THREADS=str(threads),
        OPENBLAS_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        VECLIB_MAXIMUM_THREADS=str(threads),
        # room for the GPU code that old releases get compiled on the fly, so
        # that it is compiled once and not again at each run
        CUDA_CACHE_MAXSIZE=str(4 * 2**30),
    )

    run: dict = {"work": work, "ok": False}
    start = time.perf_counter()
    with open(log_path, "a") as log:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log.write(f"\n===== {stamp} =====\n$ {' '.join(cmd)}\n")
        log.flush()
        # own session, so that a timeout can kill R / JVM grandchildren too
        proc = subprocess.Popen(
            cmd,
            cwd=unit["dir"],
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            start_new_session=True,
            env=env,
        )
        try:
            out, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            run["wall_s"] = time.perf_counter() - start
            run["error"] = "timeout"
            log.write(f"[harness] killed after {timeout} s\n")
            return run
        log.write(out)
    run["wall_s"] = time.perf_counter() - start

    if proc.returncode != 0:
        run["error"] = f"exit status {proc.returncode}"
        return run
    lines = [line for line in out.splitlines() if line.strip()]
    try:
        result = json.loads(lines[-1])
        result["fit_s"] = float(result["fit_s"])
    except IndexError, ValueError, KeyError, TypeError:
        run["error"] = "no result line"
        return run
    if result.get("work", work) != work:
        run["error"] = f"driver did {result['work']} units of work instead of {work}"
        return run
    run.update(result)
    run["ok"] = True
    return run


def time_unit(
    unit: dict,
    data_dir: Path,
    threads: int,
    cpus: list[int] | None,
    target: float,
    timeout: float,
    log_path: Path,
) -> dict:
    """Run a driver at increasing work amounts and difference the last two.

    The work amount grows until one run takes `target` seconds more than the
    previous one, so that the difference is well above the noise of the fixed
    costs, or until it hits the work cap or the time budget.

    A unit with `work_per_thread` deals its trees out to the threads in equal
    shares when it starts, the remainder to one of them, and takes the time of
    the largest share: it is timed at multiples of the thread count only, where
    the shares are equal.
    """
    runs: list[dict] = []
    step = threads if unit["work_per_thread"] else 1

    def go(work: int) -> dict:
        run = run_once(unit, data_dir, work, threads, cpus, timeout, log_path)
        runs.append(run)
        detail = f"{run['fit_s']:.3g} s" if run["ok"] else run["error"]
        print(f"    work {work}: {detail} (wall {run['wall_s']:.3g} s)", flush=True)
        return run

    go(step * math.ceil(unit["work_min"] / step))
    while runs[-1]["ok"] and len(runs) < MAX_RUNS:
        last = runs[-1]
        if len(runs) == 1:
            # pessimistic: as if there were no fixed cost
            rate = last["fit_s"] / last["work"]
            fixed_wall = last["wall_s"] - last["fit_s"]
        else:
            prev = runs[-2]
            gained = last["fit_s"] - prev["fit_s"]
            if gained >= target:
                break
            rate = max(gained, 0.0) / (last["work"] - prev["work"])
            fixed_wall = last["wall_s"] - rate * last["work"]
        if last["work"] >= unit["work_max"]:
            break
        want = last["work"] + 1.2 * target / rate if rate > 0 else math.inf
        within_budget = (0.6 * timeout - fixed_wall) / rate if rate > 0 else math.inf
        work = min(
            max(want, 2 * last["work"]),
            MAX_GROWTH * last["work"],
            unit["work_max"],
            within_budget,
        )
        work = math.ceil(work) if work == want else math.floor(work)
        work -= work % step
        if work < 1.5 * last["work"]:
            break
        go(work)

    good = [run for run in runs if run["ok"]]
    record = {
        key: unit[key]
        for key in (
            "key", "family", "impl", "method", "version", "date", "config",
            "device", "default_config", "work_unit",
        )
    }  # fmt: skip
    record.update(runs=runs, status="ok", estimate=None, unit_s=None, sweep_s=None)
    if not good:
        record["status"] = "timeout" if runs[0].get("error") == "timeout" else "error"
        record["error"] = runs[0].get("error")
        return record
    if not runs[-1]["ok"]:
        record["last_error"] = runs[-1]["error"]

    unit_s = None
    if len(good) >= 2:
        a, b = good[-2], good[-1]
        unit_s = (b["fit_s"] - a["fit_s"]) / (b["work"] - a["work"])
        record["estimate"] = "diff"
    if unit_s is None or unit_s <= 0:
        # one run only, or a difference lost in the noise: an upper bound
        unit_s = good[-1]["fit_s"] / good[-1]["work"]
        record["estimate"] = "single"
    record["unit_s"] = unit_s
    record["sweep_s"] = unit_s * (SWEEP_TREES if unit["work_unit"] == "tree" else 1)
    record["rmse_test"] = good[-1].get("rmse_test")
    record["version_reported"] = good[-1].get("version")
    return record


def same_version(requested: str, reported: str | None) -> bool:
    """Compare version strings, tolerant to R's `-` vs `.` and `v` prefixes."""
    if reported is None:
        return False

    def norm(version: str) -> str:
        return version.strip().lstrip("v").replace("-", ".")

    return norm(reported) == norm(requested)


def main() -> None:
    """Entry point."""
    parser = ArgumentParser(
        description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--data", type=Path, nargs="+", required=True, help="dataset directories"
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=[],
        metavar="GLOB",
        help="restrict to units matching family/impl/version/config globs",
    )
    parser.add_argument(
        "--devices", nargs="+", default=["cpu", "gpu"], choices=["cpu", "gpu"]
    )
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--cpus",
        type=lambda text: [int(cpu) for cpu in text.split(",")],
        default=None,
        metavar="LIST",
        help="comma-separated cpus to pin jobs to, e.g. the idle ones of a shared"
        " machine (default: the first --threads physical cores)",
    )
    parser.add_argument(
        "--target",
        type=float,
        default=20.0,
        help="seconds of marginal work to aim for in the final run",
    )
    parser.add_argument(
        "--timeout", type=float, default=900.0, help="seconds, per driver run"
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="results file to append to, one per machine: results/<machine>.jsonl",
    )
    parser.add_argument(
        "--redo", action="store_true", help="re-time units already in the output"
    )
    args = parser.parse_args()

    units = load_units(args.only)
    if not units:
        parser.error("no releases with status 'ok' match")
    datasets = []
    for directory in args.data:
        meta = json.loads((directory / "meta.json").read_text())
        datasets.append((meta["n"], directory.resolve(), meta))
    datasets.sort(key=lambda dataset: dataset[0])

    machine = {"cpu": cpu_model(), "gpu": gpu_model()}
    cpus = args.cpus or pick_cpus(args.threads)
    print(f"machine: {machine}, threads: {args.threads}, pinned to cpus: {cpus}")

    # what is already done, and which units already hit the timeout at some n
    done: set[tuple[str, str]] = set()
    gave_up: dict[str, int] = {}
    if args.out.exists() and not args.redo:
        for line in args.out.read_text().splitlines():
            old = json.loads(line)
            done.add((old["key"], old["dataset"]))
            if old["status"] == "timeout":
                gave_up[old["key"]] = min(old["n"], gave_up.get(old["key"], old["n"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)

    for n, directory, meta in datasets:
        for unit in units:
            if unit["device"] not in args.devices:
                continue
            if unit["device"] == "gpu" and machine["gpu"] is None:
                continue
            if (unit["key"], directory.name) in done:
                continue
            if gave_up.get(unit["key"], math.inf) < n:
                print(f"skip {unit['key']} on {directory.name}: timed out at smaller n")
                continue

            print(f"{unit['key']} on {directory.name}", flush=True)
            log_path = (
                ROOT
                / "logs"
                / f"{unit['key'].replace('/', '--')}--{directory.name}.log"
            )
            record = time_unit(
                unit, directory, args.threads, cpus, args.target, args.timeout, log_path
            )
            record.update(
                dataset=directory.name,
                n=n,
                p=meta["p"],
                threads=args.threads,
                machine=machine,
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
            )
            if record["status"] == "ok":
                rmse = record["rmse_test"]
                record["learned"] = rmse is not None and rmse < meta["y_sd"]
                record["version_ok"] = same_version(
                    unit["version"], record["version_reported"]
                )
                flags = "".join(
                    f" [{text}]"
                    for text, bad in (
                        (
                            "rmse not below sd of y: check at larger work",
                            not record["learned"],
                        ),
                        (
                            f"VERSION {record['version_reported']}",
                            not record["version_ok"],
                        ),
                        (
                            f"last run: {record.get('last_error')}",
                            "last_error" in record,
                        ),
                    )
                    if bad
                )
                print(
                    f"  -> {record['sweep_s']:.4g} s per {SWEEP_TREES}-tree sweep"
                    f" ({record['estimate']}), rmse {rmse}{flags}",
                    flush=True,
                )
            else:
                print(f"  -> {record['status']}: {record.get('error')}", flush=True)
                if record["status"] == "timeout":
                    gave_up[unit["key"]] = n
            with open(args.out, "a") as f:
                f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
