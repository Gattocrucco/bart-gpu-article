"""Bayesian rate of progress of the two timeline frontiers, and their crossing.

The frontier of a group (BART, or the non-Bayesian tree ensembles) is the best
log10 running time available at each date: a non-increasing step function. It
is modelled as a compound Poisson process, a pure-jump subordinator,

    F(t) = F(t0) - sum of J_e over the innovation events e with s_e <= t,

with event dates s_e from a Poisson process of rate `lam` (events per year) and
iid event sizes J_e > 0 (decades of running time) of mean `nu` and coefficient
of variation `cv`, gamma distributed by default. The rate of progress is the
drift `mu = lam * nu`, in decades per year: E F(t + s) = F(t) - mu s, and
F(t) / t -> -mu almost surely.

An event is not a release. The records (frontier points) of a group are grouped
into events: consecutive records of one implementation at most `gap` years
apart are one event, whose size is their total drop, and an event smaller than
`resolution` (a drop within measurement error) joins the previous one. So a
burst of releases of one package counts as one draw from the size
distribution, not many; see `history`.

The likelihood is prod_g lam_g^N_g exp(-lam_g T_g) prod_e f(J_ge | nu_g, cv),
where T_g is the time from the first release of group g to `now`. By default
the two groups share `cv` (how unequal innovations are) and have their own
`lam` and `nu`. The gamma prior on `lam` is conjugate, and (nu, cv) get a
posterior by grid quadrature: draws are exact up to the grid, no MCMC.

The crossing is reported three ways:

- first passage: the first date at which a posterior predictive path of the
  BART frontier goes below the one of the other group, which is the event
  itself; `inf` if not before the horizon;
- P(ahead at t): the probability that the BART frontier is below the other one
  at date t, which can fall back after a first passage;
- trend crossing: the date at which the expected frontiers, F(now) - mu (t -
  now), cross, `now + gap / (mu_bart - mu_other)`, `inf` if mu_bart <= mu_other.

The current gap gets a measurement error of `noise_sd` decades per point.
`trend_check.py` checks calibration on simulated histories.

Run in the repo environment: `uv run python poster/timeline/trend.py -h`.
"""

import copy
import importlib.util
import itertools
import math
import sys
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy import special

ROOT = Path(__file__).resolve().parent
GROUPS = ("bart", "other")
LOG10_2 = math.log10(2)
# one measurement on a shared machine: a 20% error, i.e. 0.08 decades
NOISE_SD = math.log10(1.2)
FAMILIES = ("gamma", "lognormal")


class PointLike(Protocol):
    """What the analysis needs of a point; `plot.Point` satisfies it."""

    group: str
    impl: str
    version: str
    year: float
    time_s: float


@dataclass(frozen=True)
class Prior:
    """Prior of one group's parameters, the same for both groups.

    - lam ~ Gamma(rate_shape, rate_years): `rate_years` is a pseudo-exposure in
      years, and 0 with shape 1/2 is the Jeffreys prior (improper, but the
      posterior is proper). Default: exponential, one event per 4 years.
    - nu ~ LogNormal(log size_median, size_logsd): mean event size in decades.
      Default: a factor 2 per event, 90% between a factor 1.14 and 35.
    - cv ~ LogNormal(log cv_median, cv_logsd): coefficient of variation of the
      event sizes. Default: centered on exponential sizes, 90% in (0.44, 2.3).
    """

    rate_shape: float = 1.0
    rate_years: float = 4.0
    size_median: float = 0.3
    size_logsd: float = 1.0
    cv_median: float = 1.0
    cv_logsd: float = 0.5

    def sample(self, n: int, rng: np.random.Generator) -> dict[str, NDArray]:
        """Draw `n` parameter sets from the prior (it must be proper)."""
        if self.rate_years <= 0:
            msg = "the prior on lam is improper"
            raise ValueError(msg)
        lam = rng.gamma(self.rate_shape, 1 / self.rate_years, n)
        nu = self.size_median * np.exp(self.size_logsd * rng.standard_normal(n))
        cv = self.cv_median * np.exp(self.cv_logsd * rng.standard_normal(n))
        return {"lam": lam, "nu": nu, "cv": cv, "mu": lam * nu}


@dataclass(frozen=True)
class Settings:
    """Modelling choices; the defaults are the main analysis.

    - gap: records of the same implementation less than `gap` years apart are
      one event; 0 makes every record an event, inf every run of records of
      one implementation.
    - resolution: an event smaller than this (decades) is merged into the
      previous one whatever its implementation, as a drop within measurement
      error.
    - family: distribution of the event sizes, "gamma" or "lognormal".
    - pooled: what the two groups share of the event size distribution:
      "none", "cv" (its dispersion, each group with its own mean), or "all".
    - noise_sd: measurement error of one point, in decades.
    """

    gap: float = 1.0
    resolution: float = 0.1
    family: str = "gamma"
    pooled: str = "cv"
    noise_sd: float = NOISE_SD
    prior: Prior = field(default_factory=Prior)


@dataclass(frozen=True)
class Record:
    """A release that was the fastest of its group when it came out."""

    year: float
    level: float  # log10 seconds
    impl: str
    version: str


@dataclass(frozen=True)
class History:
    """One group's frontier, reduced to its innovation events."""

    start: float  # date of the first release of the group
    now: float  # end of the observation window
    level0: float  # log10 seconds of the first release
    level: float  # log10 seconds of the frontier at `now`
    sizes: NDArray  # decades, one per event
    dates: NDArray  # date of the first record of each event
    last_dates: NDArray  # date of the last record of each event
    impls: tuple[str, ...]  # implementation of each event
    records: tuple[Record, ...]

    @property
    def exposure(self) -> float:
        """Years of observation."""
        return self.now - self.start

    @property
    def decline(self) -> float:
        """Total decline of the frontier, in decades."""
        return self.level0 - self.level


def releases(points: Iterable[PointLike], group: str) -> list[Record]:
    """One entry per release of a group, at its fastest config and device."""
    best: dict[tuple[str, str], Record] = {}
    for point in points:
        if point.group != group:
            continue
        rec = Record(point.year, math.log10(point.time_s), point.impl, point.version)
        key = (point.impl, point.version)
        if key not in best or rec.level < best[key].level:
            best[key] = rec
    # on a tie in date the faster release comes first, so the slower one is not
    # counted as a record
    return sorted(best.values(), key=lambda rec: (rec.year, rec.level))


def records(rels: Sequence[Record]) -> list[Record]:
    """The releases that were the fastest of their group when released."""
    out: list[Record] = []
    for rec in rels:
        if not out or rec.level < out[-1].level:
            out.append(rec)
    return out


def history(
    points: Iterable[PointLike],
    group: str,
    *,
    now: float,
    gap: float = 1.0,
    resolution: float = 0.0,
    since: float | None = None,
) -> History:
    """Reduce a group's releases up to `now` to its frontier events.

    Walk the records in date order. A record joins the current event if it is
    by the same implementation and comes at most `gap` years after the event's
    previous record; otherwise it starts a new event. The first release sets
    the initial level and is not an event. Then an event smaller than
    `resolution` decades, a drop within measurement error, is merged into the
    previous event (into the next one if it is the first). Merging keeps the
    total decline. Releases before `since` are ignored.
    """
    rels = [
        rec
        for rec in releases(points, group)
        if rec.year <= now and (since is None or rec.year >= since)
    ]
    if not rels:
        msg = f"no releases of group {group!r} in the window"
        raise ValueError(msg)
    recs = records(rels)
    events: list[list] = []  # [size, first date, last date, impl]
    for prev, rec in itertools.pairwise(recs):
        drop = prev.level - rec.level
        if events and rec.impl == events[-1][3] and rec.year - events[-1][2] <= gap:
            events[-1][0] += drop
            events[-1][2] = rec.year
        else:
            events.append([drop, rec.year, rec.year, rec.impl])
    kept: list[list] = []
    carry = 0.0
    for event in events:
        if event[0] >= resolution:
            event[0] += carry
            carry = 0.0
            kept.append(event)
        elif kept:
            kept[-1][0] += event[0]
        else:
            carry += event[0]
    if carry and not kept:
        kept = [[carry, *events[0][1:]]]
    sizes, dates, lasts, impls = zip(*kept, strict=True) if kept else ((), (), (), ())
    return History(
        start=recs[0].year,
        now=now,
        level0=recs[0].level,
        level=recs[-1].level,
        sizes=np.array(sizes),
        dates=np.array(dates),
        last_dates=np.array(lasts),
        impls=tuple(impls),
        records=tuple(recs),
    )


def size_logpdf(sizes: NDArray, nu: NDArray, cv: NDArray, family: str) -> NDArray:
    """Log density of event sizes, broadcasting, with mean `nu` and cv `cv`."""
    if family == "gamma":
        shape = cv**-2
        rate = shape / nu
        return (
            shape * np.log(rate)
            - special.gammaln(shape)
            + (shape - 1) * np.log(sizes)
            - rate * sizes
        )
    if family == "lognormal":
        var = np.log1p(cv**2)
        loc = np.log(nu) - var / 2
        return (
            -np.log(sizes)
            - 0.5 * np.log(2 * np.pi * var)
            - (np.log(sizes) - loc) ** 2 / (2 * var)
        )
    msg = f"unknown family {family!r}"
    raise ValueError(msg)


def sample_sizes(
    nu: NDArray, cv: NDArray, family: str, shape: tuple[int, ...], rng
) -> NDArray:
    """Draw event sizes; `nu` and `cv` broadcast against `shape`."""
    if family == "gamma":
        k = cv**-2
        return rng.gamma(np.broadcast_to(k, shape), 1.0) * (nu / k)
    if family == "lognormal":
        var = np.log1p(cv**2)
        return np.exp(np.log(nu) - var / 2 + np.sqrt(var) * rng.standard_normal(shape))
    msg = f"unknown family {family!r}"
    raise ValueError(msg)


class SizeGrid:
    """Grid quadrature for the event size parameters (log nu, log cv).

    Wide enough to hold the prior and the data; draws are uniform within the
    drawn cell.
    """

    def __init__(self, sizes: NDArray, prior: Prior, family: str) -> None:
        lo = math.log(prior.size_median) - 6 * prior.size_logsd
        hi = math.log(prior.size_median) + 6 * prior.size_logsd
        if sizes.size:
            lo = min(lo, math.log(sizes.min()) - 3)
            hi = max(hi, math.log(sizes.max()) + 3)
        self.log_nu = np.linspace(lo, hi, 400)
        clo = math.log(prior.cv_median) - 6 * prior.cv_logsd
        chi = math.log(prior.cv_median) + 6 * prior.cv_logsd
        self.log_cv = np.linspace(clo, chi, 240)
        self.prior = prior
        self.family = family
        lnu, lcv = np.meshgrid(self.log_nu, self.log_cv, indexing="ij")
        self.nu, self.cv = np.exp(lnu), np.exp(lcv)
        self.log_prior_nu = (
            -0.5 * ((self.log_nu - math.log(prior.size_median)) / prior.size_logsd) ** 2
        )
        self.log_prior_cv = (
            -0.5 * ((self.log_cv - math.log(prior.cv_median)) / prior.cv_logsd) ** 2
        )

    def loglik(self, sizes: NDArray) -> NDArray:
        """Log likelihood of the sizes on the grid, (nu, cv)."""
        out = np.zeros_like(self.nu)
        for size in sizes:
            out += size_logpdf(size, self.nu, self.cv, self.family)
        return out

    def jitter(self, index: NDArray, axis: int, rng: np.random.Generator) -> NDArray:
        """Values at grid indices, jittered uniformly within their cells."""
        x = self.log_nu if axis == 0 else self.log_cv
        step = x[1] - x[0]
        return np.exp(x[index] + step * (rng.random(index.size) - 0.5))


def _choice(logp: NDArray, n: int, rng: np.random.Generator) -> NDArray:
    """Draw indices with probabilities proportional to exp(logp), row-wise."""
    prob = np.exp(logp - logp.max(axis=-1, keepdims=True))
    cdf = np.cumsum(prob, axis=-1)
    cdf /= cdf[..., -1:]
    if cdf.ndim == 1:
        return np.searchsorted(cdf, rng.random(n))
    u = rng.random(cdf.shape[0])
    return (cdf < u[:, None]).sum(axis=1)


def size_posterior(
    sizes: Mapping[str, NDArray],
    prior: Prior,
    family: str,
    pooled: str,
    n: int,
    rng: np.random.Generator,
) -> dict[str, tuple[NDArray, NDArray]]:
    """Draw (nu, cv) of each group from their posterior given the event sizes.

    `pooled` is "none" (independent groups), "cv" (a common cv and a nu per
    group, a priori independent), or "all" (common nu and cv).
    """
    grid = SizeGrid(np.concatenate(list(sizes.values())), prior, family)
    shape = grid.nu.shape
    if pooled == "none":
        out = {}
        for g, x in sizes.items():
            logp = grid.loglik(x) + grid.log_prior_nu[:, None] + grid.log_prior_cv
            i, j = np.unravel_index(_choice(logp.ravel(), n, rng), shape)
            out[g] = (grid.jitter(i, 0, rng), grid.jitter(j, 1, rng))
        return out
    if pooled == "all":
        x = np.concatenate(list(sizes.values()))
        logp = grid.loglik(x) + grid.log_prior_nu[:, None] + grid.log_prior_cv
        i, j = np.unravel_index(_choice(logp.ravel(), n, rng), shape)
        nu, cv = grid.jitter(i, 0, rng), grid.jitter(j, 1, rng)
        return {g: (nu, cv) for g in sizes}
    if pooled == "cv":
        # p(cv | data) is the prior times, for each group, the likelihood
        # integrated over that group's nu; then nu_g | cv, data per group
        joint = {
            g: grid.loglik(x) + grid.log_prior_nu[:, None] for g, x in sizes.items()
        }
        logp_cv = grid.log_prior_cv + sum(
            special.logsumexp(lj, axis=0) for lj in joint.values()
        )
        j = _choice(logp_cv, n, rng)
        cv = grid.jitter(j, 1, rng)
        out = {}
        for g, lj in joint.items():
            i = _choice(lj[:, j].T, n, rng)
            out[g] = (grid.jitter(i, 0, rng), cv)
        return out
    msg = f"unknown pooling {pooled!r}"
    raise ValueError(msg)


def posterior(
    histories: Mapping[str, History],
    settings: Settings,
    n: int,
    rng: np.random.Generator,
) -> dict[str, dict[str, NDArray]]:
    """Draw (lam, nu, cv, mu) of each group from the posterior."""
    prior = settings.prior
    sizes = size_posterior(
        {g: h.sizes for g, h in histories.items()},
        prior,
        settings.family,
        settings.pooled,
        n,
        rng,
    )
    draws: dict[str, dict[str, NDArray]] = {}
    for group, hist in histories.items():
        lam = rng.gamma(
            prior.rate_shape + hist.sizes.size,
            1 / (prior.rate_years + hist.exposure),
            n,
        )
        nu, cv = sizes[group]
        draws[group] = {"lam": lam, "nu": nu, "cv": cv, "mu": lam * nu}
    return draws


@dataclass(frozen=True)
class Paths:
    """Simulated future jumps, one row per draw, padded with inf / 0."""

    times: NDArray  # years after the start, sorted, inf past the last jump
    cum: NDArray  # cumulative decline after each jump

    def decline_at(self, query: NDArray) -> NDArray:
        """Cumulative decline at the times `query` (one row per draw)."""
        count = _count_le(self.times, query)
        cum0 = np.concatenate([np.zeros((len(self.cum), 1)), self.cum], axis=1)
        return np.take_along_axis(cum0, count, axis=1)


def simulate_paths(
    draws: Mapping[str, NDArray], family: str, span: float, rng: np.random.Generator
) -> Paths:
    """Simulate the compound Poisson jumps over `span` years for each draw."""
    lam, nu, cv = draws["lam"], draws["nu"], draws["cv"]
    count = rng.poisson(lam * span)
    width = max(1, int(count.max()))
    pad = np.arange(width) >= count[:, None]
    times = rng.uniform(0, span, (lam.size, width))
    times[pad] = np.inf
    times.sort(axis=1)
    sizes = sample_sizes(nu[:, None], cv[:, None], family, (lam.size, width), rng)
    sizes[pad] = 0
    return Paths(times, np.cumsum(sizes, axis=1))


def _count_le(rows: NDArray, query: NDArray) -> NDArray:
    """Count, row by row, the entries of `rows` (sorted) that are <= `query`."""
    n, width = rows.shape
    query = np.broadcast_to(query, (n, *np.shape(query)[1:]))
    finite = rows[np.isfinite(rows)]
    top = max(1.0, float(finite.max()) if finite.size else 1.0)
    qfin = query[np.isfinite(query)]
    top = max(top, float(qfin.max()) if qfin.size else top)
    # offset each row into its own band so that one searchsorted does them all
    band = 2 * top + 2
    offset = band * np.arange(n)[:, None]
    flat = (np.where(np.isfinite(rows), rows, top + 1) + offset).ravel()
    q = np.where(np.isfinite(query), query, top + 0.5) + offset
    idx = np.searchsorted(flat, q.ravel(), side="right").reshape(q.shape)
    return idx - width * np.arange(n)[:, None]


@dataclass
class Result:
    """Posterior and predictive draws of one analysis."""

    histories: dict[str, History]
    settings: Settings
    draws: dict[str, dict[str, NDArray]]
    now: float
    horizon: float
    gap_obs: float  # observed log10(time_bart / time_other) at `now`
    gap: NDArray  # draws of the true gap
    passage: NDArray  # first passage date; `now` if already, inf if not by horizon
    trend: NDArray  # trend crossing date; `now` if already, inf if never
    grid: NDArray  # dates for `ahead` and `bands`
    ahead: NDArray  # P(BART frontier below the other one) at each grid date
    bands: dict[str, NDArray]  # (5%, 50%, 95%) of each frontier on the grid

    @property
    def already(self) -> NDArray:
        """Whether BART is already the faster in each draw."""
        return self.gap <= 0


def forecast(
    histories: Mapping[str, History],
    draws: Mapping[str, Mapping[str, NDArray]],
    settings: Settings,
    *,
    now: float,
    horizon: float,
    rng: np.random.Generator,
    ngrid: int = 200,
) -> Result:
    """Crossing times and predictive frontiers, from posterior draws."""
    bart, other = histories["bart"], histories["other"]
    n = draws["bart"]["mu"].size
    gap_obs = bart.level - other.level
    gap = gap_obs + math.sqrt(2) * settings.noise_sd * rng.standard_normal(n)
    span = horizon - now
    paths = {g: simulate_paths(draws[g], settings.family, span, rng) for g in GROUPS}

    # the gap only shrinks at BART jumps, so the first passage is one of them
    pb, po = paths["bart"], paths["other"]
    at_jump = gap[:, None] - pb.cum + po.decline_at(pb.times)
    crossed = np.isfinite(pb.times) & (at_jump < 0)
    first = np.argmax(crossed, axis=1)
    passage = np.where(crossed.any(axis=1), now + pb.times[np.arange(n), first], np.inf)
    passage = np.where(gap <= 0, now, passage)

    dmu = draws["bart"]["mu"] - draws["other"]["mu"]
    with np.errstate(divide="ignore", invalid="ignore"):
        trend = np.where(dmu > 0, now + gap / dmu, np.inf)
    trend = np.where(gap <= 0, now, trend)

    grid = np.linspace(now, horizon, ngrid)
    rel = np.broadcast_to(grid - now, (n, ngrid))
    drop = {g: paths[g].decline_at(rel) for g in GROUPS}
    level = {g: histories[g].level - drop[g] for g in GROUPS}
    ahead = np.mean(gap[:, None] - drop["bart"] + drop["other"] < 0, axis=0)
    bands = {g: np.quantile(level[g], [0.05, 0.5, 0.95], axis=0) for g in GROUPS}
    return Result(
        histories=dict(histories),
        settings=settings,
        draws={g: dict(d) for g, d in draws.items()},
        now=now,
        horizon=horizon,
        gap_obs=gap_obs,
        gap=gap,
        passage=passage,
        trend=trend,
        grid=grid,
        ahead=ahead,
        bands=bands,
    )


def analyse(
    points: Sequence[PointLike],
    *,
    settings: Settings | None = None,
    now: float | None = None,
    horizon: float = 2100.0,
    since: Mapping[str, float] | None = None,
    ndraws: int = 4000,
    seed: int = 0,
) -> Result:
    """Posterior of the two rates and of the crossing time, from the points.

    `points` are those of `plot.load_points`, with the BART times already
    multiplied by the number of MCMC iterations that count as a fit. `now`
    defaults to the date of the latest release of either group; points after
    it are ignored, which gives an analysis as of an earlier date. `since`
    maps a group to the date from which its releases are used.
    """
    settings = settings or Settings()
    if now is None:
        now = max(point.year for point in points)
    histories = histories_of(points, settings, now=now, since=since)
    rng = np.random.default_rng(seed)
    draws = posterior(histories, settings, ndraws, rng)
    return forecast(histories, draws, settings, now=now, horizon=horizon, rng=rng)


def histories_of(
    points: Sequence[PointLike],
    settings: Settings,
    *,
    now: float,
    since: Mapping[str, float] | None = None,
    groups: Sequence[str] = GROUPS,
) -> dict[str, History]:
    """The `History` of each group, with the event rules of `settings`."""
    since = since or {}
    return {
        g: history(
            points,
            g,
            now=now,
            gap=settings.gap,
            resolution=settings.resolution,
            since=since.get(g),
        )
        for g in groups
    }


def quantiles_or_inf(x: NDArray, qs: Sequence[float]) -> list[float]:
    """Quantiles of a sample that can contain inf (a mass at 'never')."""
    return [float(np.quantile(x, q, method="inverted_cdf")) for q in qs]


AT_YEARS = (2030, 2040, 2050, 2100)


def summary(result: Result, at: Sequence[float] = AT_YEARS) -> dict:
    """The numbers to report, as a flat dict."""
    out: dict[str, float] = {}
    for g in GROUPS:
        mu = result.draws[g]["mu"]
        lo, med, hi = np.quantile(mu, [0.05, 0.5, 0.95])
        out[f"mu_{g}"] = med
        out[f"mu_{g}_lo"], out[f"mu_{g}_hi"] = lo, hi
        out[f"halving_{g}"] = LOG10_2 / med
        out[f"events_{g}"] = result.histories[g].sizes.size
        out[f"decline_{g}"] = result.histories[g].decline
        out[f"exposure_{g}"] = result.histories[g].exposure
    out["p_faster"] = float(
        np.mean(result.draws["bart"]["mu"] > result.draws["other"]["mu"])
    )
    out["p_already"] = float(np.mean(result.already))
    out["gap_obs"] = result.gap_obs
    for name, x in (("passage", result.passage), ("trend", result.trend)):
        lo, med, hi = quantiles_or_inf(x, (0.05, 0.5, 0.95))
        out[f"{name}_lo"], out[name], out[f"{name}_hi"] = lo, med, hi
        for year in at:
            out[f"{name}_by_{year}"] = float(np.mean(x <= year))
    for year in at:
        out[f"ahead_at_{year}"] = float(np.interp(year, result.grid, result.ahead))
    return out


# --- model checks on the observed data ---------------------------------------


def path_stats(
    sizes: NDArray, dates: NDArray, start: float, now: float, recent: float = 3.0
) -> dict[str, float]:
    """Statistics of a frontier path, for posterior predictive checks."""
    total = float(sizes.sum())
    edges = np.concatenate([[start], np.sort(dates), [now]])
    return {
        "events": float(sizes.size),
        "decline": total,
        "max_share": float(sizes.max() / total) if sizes.size else np.nan,
        "longest_wait": float(np.diff(edges).max()),
        "recent_share": float(sizes[dates > now - recent].sum() / total)
        if sizes.size
        else np.nan,
    }


def ppc(
    hist: History,
    draws: Mapping[str, NDArray],
    family: str,
    rng: np.random.Generator,
    recent: float = 3.0,
) -> dict[str, tuple[float, float]]:
    """Posterior predictive check of a group's path over its observed window.

    Replicate the path from each posterior draw, and return, for each
    statistic, its observed value and P(replicated >= observed), counting ties
    as half.
    """
    paths = simulate_paths(draws, family, hist.exposure, rng)
    sizes = np.diff(
        np.concatenate([np.zeros((len(paths.cum), 1)), paths.cum], axis=1), axis=1
    )
    obs = path_stats(hist.sizes, hist.dates, hist.start, hist.now, recent)
    reps: dict[str, list[float]] = {k: [] for k in obs}
    for times, size in zip(paths.times, sizes, strict=True):
        keep = np.isfinite(times)
        stat = path_stats(
            size[keep], hist.start + times[keep], hist.start, hist.now, recent
        )
        for k, v in stat.items():
            reps[k].append(v)
    out = {}
    for k, v in obs.items():
        rep = np.array(reps[k])
        rep = rep[np.isfinite(rep)]
        p = np.mean(rep > v) + 0.5 * np.mean(rep == v) if rep.size else np.nan
        out[k] = (v, float(p))
    return out


def prequential(
    points: Sequence[PointLike],
    group: str,
    cutoff: float,
    *,
    settings: Settings | None = None,
    now: float | None = None,
    ndraws: int = 4000,
    seed: int = 0,
) -> dict[str, float]:
    """How surprising was the progress after `cutoff`, seen from `cutoff`?

    Fit the model to the releases up to `cutoff`, then return the predictive
    probability of a decline at least as large as the observed one between
    `cutoff` and `now`, with the rate posterior as of `cutoff`.
    """
    settings = settings or Settings()
    if now is None:
        now = max(point.year for point in points)
    groups = [
        g for g in GROUPS if any(p.group == g and p.year <= cutoff for p in points)
    ]
    then = histories_of(points, settings, now=cutoff, groups=groups)
    full = history(
        points, group, now=now, gap=settings.gap, resolution=settings.resolution
    )
    rng = np.random.default_rng(seed)
    draws = posterior(then, settings, ndraws, rng)[group]
    then = then[group]
    paths = simulate_paths(draws, settings.family, now - cutoff, rng)
    decline = paths.cum[:, -1] if paths.cum.shape[1] else np.zeros(ndraws)
    observed = then.level - full.level
    return {
        "cutoff": cutoff,
        "observed": observed,
        "p_tail": float(np.mean(decline >= observed)),
        "mu_then": float(np.median(draws["mu"])),
        "mu_then_lo": float(np.quantile(draws["mu"], 0.05)),
        "mu_then_hi": float(np.quantile(draws["mu"], 0.95)),
    }


# --- sensitivity --------------------------------------------------------------


def scale_group(points: Sequence[PointLike], group: str, factor: float) -> list:
    """Multiply the times of one group, e.g. to change the BART iterations."""
    return [
        copy.replace(p, time_s=p.time_s * factor) if p.group == group else p
        for p in points
    ]


def variants(base: Settings) -> list[tuple[str, dict]]:
    """The alternative analyses of the sensitivity table, as analyse() kwargs."""
    p = base.prior
    jeffreys = replace(p, rate_shape=0.5, rate_years=0.0)
    return [
        ("main analysis", {}),
        ("prior lam: Jeffreys", {"settings": replace(base, prior=jeffreys)}),
        (
            "prior lam: 1 event / 10 yr, strong",
            {
                "settings": replace(
                    base, prior=replace(p, rate_shape=2.0, rate_years=20.0)
                )
            },
        ),
        (
            "prior nu: median 0.1 dec",
            {"settings": replace(base, prior=replace(p, size_median=0.1))},
        ),
        (
            "prior nu: median 1 dec",
            {"settings": replace(base, prior=replace(p, size_median=1.0))},
        ),
        (
            "prior cv: median 2 (heavier)",
            {"settings": replace(base, prior=replace(p, cv_median=2.0))},
        ),
        (
            "prior cv: near exponential",
            {"settings": replace(base, prior=replace(p, cv_logsd=0.1))},
        ),
        ("sizes lognormal", {"settings": replace(base, family="lognormal")}),
        ("sizes: groups independent", {"settings": replace(base, pooled="none")}),
        ("sizes: common cv", {"settings": replace(base, pooled="cv")}),
        ("sizes: common distribution", {"settings": replace(base, pooled="all")}),
        (
            "events: every record",
            {"settings": replace(base, gap=0.0, resolution=0.0)},
        ),
        ("events: whole runs of a package", {"settings": replace(base, gap=math.inf)}),
        (
            "events: small ones not merged",
            {"settings": replace(base, resolution=0.0)},
        ),
        ("noise sd 0", {"settings": replace(base, noise_sd=0.0)}),
        ("noise sd 0.15 dec (x1.4)", {"settings": replace(base, noise_sd=0.15)}),
    ]


def sensitivity(
    points: Sequence[PointLike],
    *,
    settings: Settings | None = None,
    now: float | None = None,
    horizon: float = 2100.0,
    since: Mapping[str, float] | None = None,
    ndraws: int = 4000,
    seed: int = 0,
    extra: Sequence[tuple[str, Sequence[PointLike], dict]] = (),
) -> list[tuple[str, dict]]:
    """Summaries of the main analysis and of its variants."""
    base = settings or Settings()
    rows = []
    common = {
        "now": now,
        "horizon": horizon,
        "since": since,
        "ndraws": ndraws,
        "seed": seed,
    }
    for label, kwargs in variants(base):
        res = analyse(points, **{**common, "settings": base, **kwargs})
        rows.append((label, summary(res)))
    for label, pts, kwargs in extra:
        res = analyse(pts, **{**common, "settings": base, **kwargs})
        rows.append((label, summary(res)))
    return rows


# --- reporting ----------------------------------------------------------------


def format_year(year: float) -> str:
    """A date, or 'never' / '>' the horizon."""
    if math.isinf(year):
        return "never"
    return f"{year:.1f}"


def format_passage(year: float, horizon: float) -> str:
    """A crossing date, '> horizon' if beyond it."""
    return f">{horizon:.0f}" if year > horizon else f"{year:.1f}"


def print_report(result: Result, file=sys.stdout) -> None:
    """Print the events, the rates and the crossing."""
    pr = lambda *a: print(*a, file=file)
    s = summary(result)
    for g in GROUPS:
        h = result.histories[g]
        pr(
            f"\n{g}: {h.records[0].impl} {h.records[0].version} in {h.start:.2f} at "
            f"{10**h.level0:.4g} s; {h.sizes.size} events in {h.exposure:.1f} years, "
            f"total {h.decline:.2f} decades, now {10**h.level:.4g} s"
        )
        for size, date, last, impl in zip(
            h.sizes, h.dates, h.last_dates, h.impls, strict=True
        ):
            span = f"-{last:.2f}" if last > date else ""
            pr(
                f"  {date:.2f}{span:<9} {impl:<16} {size:5.2f} decades (x{10**size:.3g})"
            )
        d = result.draws[g]
        q = lambda x: np.quantile(x, [0.05, 0.5, 0.95])
        lam, nu, cv = q(d["lam"]), q(d["nu"]), q(d["cv"])
        pr(
            f"  rate of events lam {lam[1]:.3f}/yr [{lam[0]:.3f}, {lam[2]:.3f}], "
            f"mean size nu {nu[1]:.2f} [{nu[0]:.2f}, {nu[2]:.2f}] dec, "
            f"cv {cv[1]:.2f} [{cv[0]:.2f}, {cv[2]:.2f}]"
        )
        pr(
            f"  drift mu {s[f'mu_{g}']:.3f} decades/yr, 90% [{s[f'mu_{g}_lo']:.3f}, "
            f"{s[f'mu_{g}_hi']:.3f}]; halving time {s[f'halving_{g}']:.2f} yr "
            f"[{LOG10_2 / s[f'mu_{g}_hi']:.2f}, {LOG10_2 / s[f'mu_{g}_lo']:.2f}]; "
            f"endpoint rate {h.decline / h.exposure:.3f}"
        )
    pr(
        f"\ngap now: BART {result.gap_obs:.2f} decades slower "
        f"(x{10**result.gap_obs:.3g}); P(already faster) = {s['p_already']:.3g}"
    )
    pr(f"P(mu_bart > mu_other) = {s['p_faster']:.3f}")
    for name, label in (("passage", "first passage"), ("trend", "trend crossing")):
        by = ", ".join(f"P(by {y}) = {s[f'{name}_by_{y}']:.2f}" for y in AT_YEARS)
        pr(
            f"{label}: median {format_passage(s[name], result.horizon)}, 90% "
            f"[{format_passage(s[f'{name}_lo'], result.horizon)}, "
            f"{format_passage(s[f'{name}_hi'], result.horizon)}]; {by}"
        )
    at = ", ".join(f"{y}: {s[f'ahead_at_{y}']:.2f}" for y in AT_YEARS)
    pr(f"P(BART frontier below the other one at date) {at}")


def print_sensitivity(
    rows: Sequence[tuple[str, dict]], horizon: float, file=sys.stdout
) -> None:
    """Print the sensitivity table."""
    head = (
        f"{'variant':<40} {'mu_bart [90%]':>18} {'mu_other [90%]':>18} "
        f"{'P(faster)':>9} {'first passage [90%]':>22} {'P<=2040':>7} "
        f"{'P<=2050':>7} {'ahead2050':>9} {'trend':>7}"
    )
    print(head, file=file)
    for label, s in rows:
        mub = f"{s['mu_bart']:.3f} [{s['mu_bart_lo']:.2f},{s['mu_bart_hi']:.2f}]"
        muo = f"{s['mu_other']:.3f} [{s['mu_other_lo']:.2f},{s['mu_other_hi']:.2f}]"
        fp = (
            f"{format_passage(s['passage'], horizon)} "
            f"[{format_passage(s['passage_lo'], horizon)},"
            f"{format_passage(s['passage_hi'], horizon)}]"
        )
        print(
            f"{label:<40} {mub:>18} {muo:>18} {s['p_faster']:9.2f} {fp:>22} "
            f"{s['passage_by_2040']:7.2f} {s['passage_by_2050']:7.2f} "
            f"{s['ahead_at_2050']:9.2f} {format_passage(s['trend'], horizon):>7}",
            file=file,
        )


def plot_diagnostics(
    result: Result,
    prior_draws: Mapping[str, NDArray],
    path: Path,
    colors: Mapping[str, str],
) -> None:
    """Frontiers with predictive bands, rate posteriors, crossing CDFs.

    `colors` are those of the groups, `plot.COLORS`.
    """
    from matplotlib import pyplot as plt

    names = {"bart": "BART", "other": "non-Bayesian"}
    ink, ink2, grid_c = "#191919", "#666666", "#e7e7e7"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    until = min(result.horizon, result.now + 25)

    ax = axes[0]
    shown = result.grid <= until
    for g in GROUPS:
        h = result.histories[g]
        xs = [r.year for r in h.records] + [result.now]
        ys = [10**r.level for r in h.records] + [10**h.level]
        ax.step(xs, ys, where="post", color=colors[g], linewidth=2)
        lo, med, hi = 10 ** result.bands[g][:, shown]
        ax.fill_between(
            result.grid[shown], lo, hi, color=colors[g], alpha=0.15, linewidth=0
        )
        ax.plot(
            result.grid[shown],
            med,
            color=colors[g],
            linewidth=1.2,
            linestyle="--",
        )
        ax.plot(
            h.last_dates,
            10 ** (h.level0 - np.cumsum(h.sizes)),
            "o",
            color=colors[g],
            markersize=8,
            markeredgecolor="white",
            markeredgewidth=1.5,
            label=f"{names[g]}: frontier, events",
        )
    ax.set_yscale("log")
    ax.set_xlim(min(h.start for h in result.histories.values()) - 1, until)
    top = max(10**h.level0 for h in result.histories.values())
    low = min(10 ** result.bands[g][1, shown].min() for g in GROUPS)
    ax.set_ylim(low / 100, top * 3)
    ax.set_ylabel("running time (s)", color=ink2)
    ax.set_title(
        "frontiers, events (dots), predictive median and 90%", fontsize=9, color=ink
    )
    ax.legend(frameon=False, fontsize=8, labelcolor=ink2, loc="lower left")

    ax = axes[1]
    # density per decade of mu, so that the log axis does not distort areas
    bins = np.logspace(-3, 0.5, 71)
    per_decade = 1 / np.log10(bins[1] / bins[0])
    for g in GROUPS:
        mu = result.draws[g]["mu"]
        ax.hist(
            mu,
            bins=bins,
            weights=np.full(mu.size, per_decade / mu.size),
            histtype="step",
            color=colors[g],
            linewidth=2,
            label=f"{names[g]} posterior",
        )
    ax.hist(
        prior_draws["mu"],
        bins=bins,
        weights=np.full(prior_draws["mu"].size, per_decade / prior_draws["mu"].size),
        histtype="step",
        color=ink2,
        linewidth=1,
        linestyle=":",
        label="prior (each group)",
    )
    ax.set_xscale("log")
    ax.set_xlabel("drift mu (decades of running time per year)", color=ink2)
    ax.set_ylabel("probability per decade of mu", color=ink2)
    ax.set_title("rate of progress", fontsize=9, color=ink)
    ax.legend(frameon=False, fontsize=8, labelcolor=ink2)

    ax = axes[2]
    years = result.grid
    for x, style, label in (
        (result.passage, "-", "first passage, P(by date)"),
        (result.trend, "--", "crossing of expected frontiers, P(by date)"),
    ):
        ax.plot(
            years,
            [np.mean(x <= y) for y in years],
            color=ink2,  # of neither group
            linestyle=style,
            linewidth=2 if style == "-" else 1.2,
            label=label,
        )
    ax.plot(
        years,
        result.ahead,
        color=colors["bart"],
        linewidth=1.2,
        label="P(BART frontier below at date)",
    )
    ax.set_ylim(0, 1)
    ax.set_xlim(result.now, result.horizon)
    ax.set_xlabel("date", color=ink2)
    ax.set_title("Next crossing", fontsize=9, color=ink)
    ax.legend(frameon=False, fontsize=8, labelcolor=ink2, loc="upper left")

    for ax in axes:
        ax.grid(True, color=grid_c, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=ink2, length=0)
        for side, spine in ax.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color("#c2c2c2")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def _load_plot_module():
    """Import the sibling plot.py by path, for `load_points`."""
    spec = importlib.util.spec_from_file_location("timeline_plot", ROOT / "plot.py")
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module


def _parse_since(items: Sequence[str]) -> dict[str, float]:
    out = {}
    for item in items:
        group, _, year = item.partition("=")
        if group not in GROUPS:
            msg = f"--since: unknown group {group!r}"
            raise SystemExit(msg)
        out[group] = float(year)
    return out


def main(argv: Sequence[str] | None = None) -> None:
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
    )
    parser.add_argument(
        "-n", type=int, default=None, help="training set size (default: the largest)"
    )
    parser.add_argument(
        "--bart-sweeps",
        type=int,
        default=1000,
        help="MCMC iterations that count as one BART fit",
    )
    parser.add_argument(
        "--now",
        type=float,
        default=None,
        help="end of the observation window, as a year (default: the latest release)",
    )
    parser.add_argument(
        "--horizon", type=float, default=2100.0, help="last year simulated"
    )
    parser.add_argument(
        "--gap",
        type=float,
        default=Settings.gap,
        help="years within which records of one package are one event",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=Settings.resolution,
        help="events smaller than this (decades) join the previous one",
    )
    parser.add_argument("--family", choices=FAMILIES, default="gamma")
    parser.add_argument(
        "--pooled",
        choices=("none", "cv", "all"),
        default=Settings.pooled,
        help="what the groups share of the event size distribution",
    )
    parser.add_argument(
        "--noise-sd",
        type=float,
        default=NOISE_SD,
        help="measurement error per point, decades",
    )
    parser.add_argument(
        "--since",
        action="append",
        default=[],
        metavar="GROUP=YEAR",
        help="ignore a group's releases before YEAR",
    )
    parser.add_argument("--draws", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-sensitivity", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "plots" / "trend.pdf")
    args = parser.parse_args(argv)

    plot = _load_plot_module()
    points, n = plot.load_points(args.results, args.n, args.bart_sweeps)
    settings = Settings(
        gap=args.gap,
        resolution=args.resolution,
        family=args.family,
        pooled=args.pooled,
        noise_sd=args.noise_sd,
    )
    since = _parse_since(args.since)
    kw = {
        "now": args.now,
        "horizon": args.horizon,
        "since": since,
        "ndraws": args.draws,
        "seed": args.seed,
    }
    print(
        f"n = {n:_}, BART time = {args.bart_sweeps} MCMC iterations, other = 200 trees"
    )
    result = analyse(points, settings=settings, **kw)
    print_report(result)
    print(
        "BART is already the faster for fits of fewer than "
        f"{args.bart_sweeps * 10**-result.gap_obs:.0f} MCMC iterations"
    )

    rng = np.random.default_rng(args.seed + 1)
    print("\nposterior predictive checks, (observed, P(replicated >= observed)):")
    for g in GROUPS:
        checks = ppc(result.histories[g], result.draws[g], settings.family, rng)
        print(
            f"  {g}: "
            + ", ".join(f"{k} {v:.3g} p={p:.2f}" for k, (v, p) in checks.items())
        )

    print("\nprior-only analysis (same gap now, parameters from the prior):")
    prior_draws = {g: settings.prior.sample(args.draws, rng) for g in GROUPS}
    prior_res = forecast(
        result.histories,
        prior_draws,
        settings,
        now=result.now,
        horizon=args.horizon,
        rng=rng,
    )
    ps = summary(prior_res)
    print(
        f"  mu 90% [{ps['mu_bart_lo']:.3f}, {ps['mu_bart_hi']:.3f}] (median {ps['mu_bart']:.3f}); "
        f"P(first passage by 2050) = {ps['passage_by_2050']:.2f}, by 2100 = {ps['passage_by_2100']:.2f}"
    )

    print(
        "\nprequential: fit up to just before the largest event, then"
        " P(decline since then >= observed):"
    )
    for g in GROUPS:
        h = result.histories[g]
        if not h.sizes.size:
            continue
        cutoff = h.dates[np.argmax(h.sizes)] - 0.01
        pq = prequential(
            points, g, cutoff, settings=settings, now=result.now, seed=args.seed
        )
        print(
            f"  {g}, as of {cutoff:.2f}: mu {pq['mu_then']:.3f} "
            f"[{pq['mu_then_lo']:.3f}, {pq['mu_then_hi']:.3f}], observed decline "
            f"{pq['observed']:.2f} dec in {result.now - cutoff:.1f} yr, "
            f"P(>= observed) = {pq['p_tail']:.3f}"
        )

    if not args.no_sensitivity:
        print(
            "\nsensitivity (drifts in decades/yr, median [90%]; crossing dates as median [90%]):"
        )
        last = result.now
        hb = result.histories["bart"]
        before = hb.dates[np.argmax(hb.sizes)] - 0.01 if hb.sizes.size else last
        extra = [
            ("BART fit = 100 iterations", scale_group(points, "bart", 0.1), {}),
            ("BART fit = 10000 iterations", scale_group(points, "bart", 10.0), {}),
            (
                f"as of {before:.2f}, before largest BART event",
                points,
                {"now": before},
            ),
            (
                "each group starts at its first event",
                points,
                {
                    "since": {
                        g: h.dates[0]
                        for g, h in result.histories.items()
                        if h.sizes.size
                    }
                },
            ),
        ]
        rows = sensitivity(
            points, settings=settings, **{**kw, "now": last}, extra=extra
        )
        print_sensitivity(rows, args.horizon)

    plot_diagnostics(result, prior_draws["bart"], args.out, plot.COLORS)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
