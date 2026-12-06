"""Simulation checks of `trend.py`: calibration from known truth.

The synthetic release histories come from a richer process than the model, so
that the checks also test the event rules:

- innovation events arrive as a Poisson process with gamma sizes, as in the
  model, with parameters drawn from the prior (or fixed);
- each event is made by a new implementation, or by the incumbent one, and is
  delivered as a burst of releases over a few months, each a part of the drop;
- every implementation keeps releasing at its current level (maintenance
  releases), and dominated competitors release just above the frontier;
- every release is measured once with log-normal error.

Checks:

1. coverage of the posterior intervals of the drift mu, against the truth, for
   the main analysis, for alternative event rules, and for the least-squares
   line through the frontier points (what `plot.py` fits);
2. the same among the histories selected as "analysis right after a big
   jump": the largest event is in the last 3 years, or the last 3 years made
   half of the total decline; both with parameters from the prior (Bayesian
   calibration, which a selection on the data cannot break if the model is
   right) and at one fixed truth (frequentist coverage and bias); and with
   the analysis date a stopping time, 2.7 years after the first jump larger
   than a decade;
3. calibration of the predicted probability that BART overtakes the other
   group within 5, 10 and 25 years, against simulated futures.

Run: `uv run python poster/timeline/trend_check.py [--sims N]`.
"""

import math
import sys
import time
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))

import itertools

import trend


@dataclass(frozen=True)
class SimPoint:
    """A synthetic release, with the fields `trend` uses."""

    group: str
    impl: str
    version: str
    year: float
    time_s: float


@dataclass(frozen=True)
class Generator:
    """Knobs of the synthetic release process (not of the model)."""

    p_new: float = 0.6  # probability an event comes from a new implementation
    burst_mean: float = 1.5  # extra releases per event, Poisson
    burst_years: float = 0.25  # duration of a burst
    maintenance_rate: float = 0.7  # releases per year per implementation
    competitor_rate: float = 1.0  # dominated releases per year
    competitor_gap: float = 0.4  # mean distance above the frontier, decades
    noise_sd: float = trend.NOISE_SD


DEFAULT_GENERATOR = Generator()


def simulate_group(
    rng: np.random.Generator,
    group: str,
    params: dict[str, float],
    *,
    start: float,
    now: float,
    horizon: float,
    level0: float,
    gen: Generator,
    family: str = "gamma",
) -> tuple[list[SimPoint], dict]:
    """Synthetic releases up to `now`, and the true frontier up to `horizon`."""
    lam, nu, cv = params["lam"], params["nu"], params["cv"]
    count = rng.poisson(lam * (horizon - start))
    times = np.sort(rng.uniform(start, horizon, count))
    sizes = trend.sample_sizes(np.float64(nu), np.float64(cv), family, (count,), rng)
    before = level0 - np.concatenate([[0.0], np.cumsum(sizes)])[:-1]

    rels: list[tuple[float, float, str]] = [(start, level0, "L0")]
    # each implementation's (date, level) steps, for the maintenance releases
    steps: dict[str, list[tuple[float, float]]] = {"L0": [(start, level0)]}
    incumbent, fresh = "L0", 1
    for t, size, lev in zip(times, sizes, before, strict=True):
        if t > now:
            break
        if rng.random() < gen.p_new:
            impl = f"L{fresh}"
            fresh += 1
            steps[impl] = []
        else:
            impl = incumbent
        m = 1 + rng.poisson(gen.burst_mean)
        offsets = np.sort(rng.uniform(0, gen.burst_years, m))
        offsets[0] = 0
        levels = lev - np.cumsum(rng.dirichlet(np.ones(m)) * size)
        for off, level in zip(offsets, levels, strict=True):
            if t + off <= now:
                rels.append((t + off, level, impl))
                steps[impl].append((t + off, level))
        incumbent = impl
    for impl, st in steps.items():
        if not st:
            continue
        first = st[0][0]
        k = rng.poisson(gen.maintenance_rate * (now - first))
        for t in rng.uniform(first, now, k):
            level = min(level for date, level in st if date <= t)
            rels.append((t, level, impl))

    def frontier(t: float) -> float:
        return level0 - sizes[times <= t].sum()

    k = rng.poisson(gen.competitor_rate * (now - start))
    for i, t in enumerate(rng.uniform(start, now, k)):
        rels.append((t, frontier(t) + rng.exponential(gen.competitor_gap), f"C{i}"))

    points = [
        SimPoint(
            group,
            impl,
            f"{i}",
            t,
            10 ** (level + gen.noise_sd * rng.standard_normal()),
        )
        for i, (t, level, impl) in enumerate(rels)
    ]
    truth = dict(params, mu=lam * nu, times=times, sizes=sizes, level0=level0)
    return points, truth


def true_passage(truths: dict[str, dict], now: float, horizon: float) -> float:
    """First date >= now where the true BART frontier is below the other one."""
    tb, to = truths["bart"], truths["other"]
    candidates = np.concatenate([[now], tb["times"][(tb["times"] > now)]])
    for t in candidates:
        fb = tb["level0"] - tb["sizes"][tb["times"] <= t].sum()
        fo = to["level0"] - to["sizes"][to["times"] <= t].sum()
        if fb < fo:
            return float(t)
    return math.inf


def ols_interval(hist: trend.History, level: float = 0.9) -> tuple[float, float, float]:
    """Least squares line through the frontier points: -slope and its CI."""
    x = np.array([r.year for r in hist.records])
    y = np.array([r.level for r in hist.records])
    if x.size < 3:
        return math.nan, math.nan, math.nan
    res = stats.linregress(x, y)
    tq = stats.t.ppf(0.5 + level / 2, x.size - 2)
    return -res.slope, -res.slope - tq * res.stderr, -res.slope + tq * res.stderr


MAIN = "main"
METHODS = {
    MAIN: trend.Settings(),
    "groups independent": trend.Settings(pooled="none"),
    "common size distribution": trend.Settings(pooled="all"),
    "small events not merged": trend.Settings(resolution=0.0),
    "every record an event": trend.Settings(gap=0.0, resolution=0.0),
    "whole runs of a package": trend.Settings(gap=math.inf),
}
OLS = "least squares on frontier"
# the two groups: start, level at start
LAYOUT = {"bart": (0.0, 3.4), "other": (-4.0, 3.6)}


def draw_params(
    prior: trend.Prior, rng: np.random.Generator, *, shared_cv: bool
) -> dict[str, dict[str, float]]:
    """Parameters of both groups from the prior of the main analysis.

    With `shared_cv`, the cv is common to the groups as in the main analysis;
    otherwise each group gets its own, as in the "groups independent" one.
    """
    params = {
        g: {k: float(v[0]) for k, v in prior.sample(1, rng).items()} for g in GROUPS
    }
    if shared_cv:
        params["other"]["cv"] = params["bart"]["cv"]
    return params


GROUPS = trend.GROUPS


def check_rates(
    nsims: int,
    rng: np.random.Generator,
    *,
    fixed: dict | None = None,
    shared_cv: bool = True,
    gen: Generator = DEFAULT_GENERATOR,
    now: float = 21.0,
    ndraws: int = 1000,
) -> dict[str, dict[str, np.ndarray]]:
    """Per simulated group: posterior rank of the true mu, interval hits, flags.

    Also, per simulation, the posterior P(mu_bart > mu_other) and the truth.
    """
    prior = trend.Settings().prior
    keys = (
        "rank",
        "hit50",
        "hit90",
        "logerr",
        "width",
        "recent_largest",
        "recent_half",
        "pfaster",
        "faster",
    )
    out: dict[str, dict[str, list]] = {
        m: {k: [] for k in keys} for m in [*METHODS, OLS]
    }
    nevents = []
    for _ in range(nsims):
        params = (
            {g: dict(fixed) for g in GROUPS}
            if fixed
            else draw_params(prior, rng, shared_cv=shared_cv)
        )
        points, truths = [], {}
        for g, (start, level0) in LAYOUT.items():
            pts, truths[g] = simulate_group(
                rng,
                g,
                params[g],
                start=start,
                now=now,
                horizon=now,
                level0=level0,
                gen=gen,
            )
            points += pts
        faster = truths["bart"]["mu"] > truths["other"]["mu"]
        for name, settings in METHODS.items():
            hists = trend.histories_of(points, settings, now=now)
            draws = trend.posterior(hists, settings, ndraws, rng)
            pfaster = np.mean(draws["bart"]["mu"] > draws["other"]["mu"])
            for g in GROUPS:
                d, mu, hist = draws[g]["mu"], truths[g]["mu"], hists[g]
                lo50, hi50, lo90, hi90, med = np.quantile(
                    d, [0.25, 0.75, 0.05, 0.95, 0.5]
                )
                o = out[name]
                o["rank"].append(np.mean(d < mu))
                o["hit50"].append(lo50 <= mu <= hi50)
                o["hit90"].append(lo90 <= mu <= hi90)
                o["logerr"].append(math.log10(med / mu))
                o["width"].append(math.log10(hi90 / lo90))
                # the analysis is done right after a big jump: the largest
                # event is recent, or the last 3 years made half the progress
                o["recent_largest"].append(
                    bool(hist.sizes.size)
                    and hist.dates[np.argmax(hist.sizes)] > now - 3
                )
                o["recent_half"].append(
                    bool(hist.sizes.size)
                    and hist.sizes[hist.dates > now - 3].sum() >= hist.decline / 2
                )
                o["pfaster"].append(pfaster)
                o["faster"].append(faster)
                if name == MAIN:
                    nevents.append(hist.sizes.size)
                    est, lo, hi = ols_interval(hist)
                    o = out[OLS]
                    o["rank"].append(math.nan)
                    o["hit50"].append(math.nan)
                    o["hit90"].append(
                        lo <= mu <= hi if math.isfinite(est) else math.nan
                    )
                    o["logerr"].append(math.log10(est / mu) if est > 0 else math.nan)
                    o["width"].append(math.nan)
                    o["recent_largest"].append(out[name]["recent_largest"][-1])
                    o["recent_half"].append(out[name]["recent_half"][-1])
                    o["pfaster"].append(math.nan)
                    o["faster"].append(faster)
    res = {m: {k: np.array(v, float) for k, v in o.items()} for m, o in out.items()}
    for o in res.values():
        o["nevents"] = np.array(nevents)
    return res


def print_rates(title: str, res: dict, *, selected: str | None = None) -> None:
    """Print coverage and error of each method, over both groups."""
    print(f"\n{title}")
    print(
        f"  {'method':<28} {'n':>5} {'cover50':>8} {'cover90':>8} "
        f"{'med log10 err':>14} {'90% width':>10} {'rank KS p':>9} {'Brier faster':>12}"
    )
    for name, o in res.items():
        mask = o[selected].astype(bool) if selected else np.ones(o["rank"].size, bool)

        def finite(x, mask=mask):
            x = x[mask]
            return x[np.isfinite(x)]

        h50, h90, err, rank = (
            finite(o[k]) for k in ("hit50", "hit90", "logerr", "rank")
        )
        width = finite(o["width"])
        ks = stats.kstest(rank, "uniform").pvalue if rank.size else math.nan
        c50 = f"{h50.mean():.3f}" if h50.size else "-"
        w = f"{np.median(width):.2f}" if width.size else "-"
        # every simulation appears once per group: take the bart rows
        pf, f = o["pfaster"][::2], o["faster"][::2]
        brier = f"{np.mean((pf - f) ** 2):.3f}" if np.isfinite(pf).all() else "-"
        print(
            f"  {name:<28} {mask.sum():5d} {c50:>8} {h90.mean():8.3f} "
            f"{np.median(err):14.3f} {w:>10} {ks:9.3f} {brier:>12}"
        )


def check_crossing(
    nsims: int,
    rng: np.random.Generator,
    *,
    gen: Generator = DEFAULT_GENERATOR,
    shared_cv: bool = True,
    horizons: tuple[float, ...] = (5.0, 10.0, 25.0),
    ndraws: int = 2000,
) -> dict[str, np.ndarray]:
    """Predicted P(passage within h) and the simulated outcome, per history."""
    prior = trend.Settings().prior
    settings = trend.Settings()
    now, horizon = 2027.0, 2027.0 + max(horizons) + 1
    pred, real, gaps = [], [], []
    while len(pred) < nsims:
        points, truths = [], {}
        params = draw_params(prior, rng, shared_cv=shared_cv)
        for g, start, level0 in (("bart", 2006.0, 3.4), ("other", 2002.0, 3.6)):
            pts, truth = simulate_group(
                rng,
                g,
                params[g],
                start=start,
                now=now,
                horizon=horizon,
                level0=level0,
                gen=gen,
            )
            points += pts
            truths[g] = truth
        hist = trend.histories_of(points, settings, now=now)
        if hist["bart"].level <= hist["other"].level:
            continue  # condition on "not yet overtaken", as observed
        draws = trend.posterior(hist, settings, ndraws, rng)
        res = trend.forecast(hist, draws, settings, now=now, horizon=horizon, rng=rng)
        tau = true_passage(truths, now, horizon)
        pred.append([np.mean(res.passage <= now + h) for h in horizons])
        real.append([tau <= now + h for h in horizons])
        gaps.append(hist["bart"].level - hist["other"].level)
    return {
        "pred": np.array(pred),
        "real": np.array(real, float),
        "gap": np.array(gaps),
        "horizons": np.array(horizons),
    }


def print_crossing(res: dict) -> None:
    """Reliability of the predicted crossing probabilities."""
    print("\n3. predicted P(BART overtakes within h years) against simulated futures")
    print(f"  {res['pred'].shape[0]} histories with BART still slower at 'now'")
    edges = np.array([0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
    for j, h in enumerate(res["horizons"]):
        p, r = res["pred"][:, j], res["real"][:, j]
        brier = np.mean((p - r) ** 2)
        clim = np.mean((r.mean() - r) ** 2)
        print(
            f"  h = {h:4.0f} yr: mean predicted {p.mean():.3f}, observed {r.mean():.3f}, "
            f"Brier {brier:.3f} (climatology {clim:.3f})"
        )
        cells = []
        for lo, hi in itertools_pairwise(edges):
            m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
            if m.sum():
                cells.append(
                    f"[{lo:.1f},{hi:.1f}): pred {p[m].mean():.2f} obs {r[m].mean():.2f} (n={m.sum()})"
                )
        print("     " + "; ".join(cells))


def itertools_pairwise(x):
    """Successive pairs."""
    return itertools.pairwise(x)


def check_stopping(
    nsims: int,
    rng: np.random.Generator,
    *,
    fixed: dict | None = None,
    gen: Generator = DEFAULT_GENERATOR,
    threshold: float = 1.0,
    delay: float = 2.7,
    earliest: float = 10.0,
    ndraws: int = 1000,
) -> dict[str, np.ndarray]:
    """The analysis is triggered by a big jump: a stopping time.

    Simulate a long history and stop at `delay` years after the first event
    larger than `threshold` decades that comes after `earliest` years; the
    main analysis then sees the releases up to that date. Histories without
    such an event are never analysed. Returns per analysed history the
    posterior rank of the true mu, the 90% hit, and the log10 error.
    """
    prior = trend.Settings().prior
    settings = trend.Settings()
    rank, hit, err, length = [], [], [], []
    while len(rank) < nsims:
        params = fixed or {k: float(v[0]) for k, v in prior.sample(1, rng).items()}
        # the analysis is invariant to a shift of the levels: start high, so
        # that 80 years of fast progress do not underflow
        points, truth = simulate_group(
            rng,
            "bart",
            params,
            start=0.0,
            now=80.0,
            horizon=80.0,
            level0=250.0,
            gen=gen,
        )
        if not all(0 < p.time_s < math.inf for p in points):
            continue
        big = (truth["sizes"] > threshold) & (truth["times"] > earliest)
        if not big.any() or truth["times"][big][0] + delay > 80:
            continue
        now = truth["times"][big][0] + delay
        hist = trend.histories_of(points, settings, now=now, groups=["bart"])
        d = trend.posterior(hist, settings, ndraws, rng)["bart"]["mu"]
        lo, med, hi = np.quantile(d, [0.05, 0.5, 0.95])
        rank.append(np.mean(d < truth["mu"]))
        hit.append(lo <= truth["mu"] <= hi)
        err.append(math.log10(med / truth["mu"]))
        length.append(now)
    return {
        "rank": np.array(rank),
        "hit": np.array(hit, float),
        "err": np.array(err),
        "now": np.array(length),
    }


def print_stopping(title: str, res: dict) -> None:
    """Coverage and error of the main analysis under the stopping rule."""
    ks = stats.kstest(res["rank"], "uniform").pvalue
    print(
        f"\n{title}\n  {res['hit'].size} analysed histories, window median "
        f"{np.median(res['now']):.1f} yr: cover90 {res['hit'].mean():.3f}, "
        f"median log10 err {np.median(res['err']):.3f}, rank KS p {ks:.3f}"
    )


def main(argv=None) -> None:
    """Entry point."""
    parser = ArgumentParser(
        description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--sims", type=int, default=2000, help="histories for checks 1-2"
    )
    parser.add_argument(
        "--fixed-sims", type=int, default=2000, help="histories at the fixed truth"
    )
    parser.add_argument(
        "--crossing-sims", type=int, default=600, help="history pairs for check 3"
    )
    parser.add_argument(
        "--stopping-sims", type=int, default=1000, help="histories for check 2f-g"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--noise-free", action="store_true", help="generator without measurement error"
    )
    parser.add_argument(
        "--independent-cv",
        action="store_true",
        help="draw each group's cv separately (the main analysis assumes one)",
    )
    parser.add_argument(
        "--pure",
        action="store_true",
        help="generator = the model: one release per event, no other releases, no noise",
    )
    args = parser.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    gen = Generator()
    if args.noise_free:
        gen = replace(gen, noise_sd=0.0)
    if args.pure:
        gen = Generator(
            p_new=1.0,
            burst_mean=0.0,
            maintenance_rate=0.0,
            competitor_rate=0.0,
            noise_sd=0.0,
        )
    print(f"generator: {gen}")

    t0 = time.time()
    res = check_rates(args.sims, rng, gen=gen, shared_cv=not args.independent_cv)
    n = res[OLS]["nevents"]
    print(
        f"[{time.time() - t0:.0f} s] events per group (main rule): median "
        f"{np.median(n):.0f}, 90% [{np.quantile(n, 0.05):.0f}, {np.quantile(n, 0.95):.0f}]"
    )
    print_rates("1. parameters from the prior: coverage of the drift mu", res)
    print_rates(
        "2a. same, only groups whose largest event is in the last 3 years",
        res,
        selected="recent_largest",
    )
    print_rates(
        "2b. same, only groups with half their decline in the last 3 years",
        res,
        selected="recent_half",
    )

    fixed = {"lam": 0.25, "nu": 0.5, "cv": 1.0}
    t0 = time.time()
    res = check_rates(args.fixed_sims, rng, fixed=fixed, gen=gen)
    print(
        f"\n[{time.time() - t0:.0f} s] fixed truth {fixed} for both groups, "
        f"mu = {fixed['lam'] * fixed['nu']}"
    )
    print_rates("2c. fixed truth, all histories (frequentist coverage)", res)
    print_rates(
        "2d. fixed truth, largest event in the last 3 years",
        res,
        selected="recent_largest",
    )
    print_rates(
        "2e. fixed truth, half the decline in the last 3 years",
        res,
        selected="recent_half",
    )

    t0 = time.time()
    sres = check_stopping(args.stopping_sims, rng, gen=gen)
    print(f"\n[{time.time() - t0:.0f} s]")
    print_stopping(
        "2f. analysis 2.7 yr after the first jump > 1 decade (stopping time), "
        "parameters from the prior",
        sres,
    )
    sres = check_stopping(args.stopping_sims, rng, gen=gen, fixed=fixed)
    print_stopping(f"2g. same, fixed truth {fixed}", sres)

    t0 = time.time()
    cres = check_crossing(
        args.crossing_sims, rng, gen=gen, shared_cv=not args.independent_cv
    )
    print(f"\n[{time.time() - t0:.0f} s]")
    print_crossing(cres)


if __name__ == "__main__":
    main()
