"""Tests for `trend.py`, the Bayesian trend of the timeline frontiers.

Not under the `testpaths` of the repo: run `uv run pytest poster/timeline/test_trend.py`.
"""

import importlib.util
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest
from scipy import stats

_PATH = Path(__file__).resolve().parent / "trend.py"
_SPEC = importlib.util.spec_from_file_location("trend", _PATH)
trend = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(trend)


class P(NamedTuple):
    """Stand-in for `plot.Point`."""

    group: str
    impl: str
    version: str
    year: float
    time_s: float


def _points() -> list[P]:
    """A small history: a start, two bursts of one package, a near tie."""
    return [
        P("bart", "a", "1", 2000.0, 1000.0),
        P("bart", "a", "2", 2001.0, 2000.0),  # slower: not a record
        P("bart", "b", "1", 2005.0, 100.0),  # 1 decade
        P("bart", "b", "2", 2005.2, 50.0),  # same burst
        P("bart", "b", "3", 2008.0, 40.0),  # same package, 2.8 years later
        P("bart", "c", "1", 2009.0, 39.0),  # another package, within noise
        P("bart", "c", "1", 2009.0, 30.0),  # second config of the same release
        P("other", "x", "1", 2000.0, 10.0),
        P("other", "y", "1", 2010.0, 1.0),
    ]


def test_history_main_rule():
    h = trend.history(_points(), "bart", now=2010.0, gap=1.0)
    assert h.impls == ("b", "b", "c")
    np.testing.assert_allclose(
        h.sizes, [np.log10(1000 / 50), np.log10(50 / 40), np.log10(40 / 30)]
    )
    np.testing.assert_allclose(h.dates, [2005.0, 2008.0, 2009.0])
    np.testing.assert_allclose(h.last_dates, [2005.2, 2008.0, 2009.0])
    assert h.exposure == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("gap", "resolution", "count"),
    [(0.0, 0.0, 4), (1.0, 0.0, 3), (math.inf, 0.0, 2), (1.0, 0.2, 1), (0.0, 0.11, 3)],
)
def test_history_rules_keep_the_total(gap, resolution, count):
    h = trend.history(_points(), "bart", now=2010.0, gap=gap, resolution=resolution)
    assert h.sizes.size == count
    assert h.sizes.sum() == pytest.approx(h.decline)
    assert h.decline == pytest.approx(np.log10(1000 / 30))


def test_history_as_of_and_since():
    h = trend.history(_points(), "bart", now=2006.0)
    assert h.level == pytest.approx(np.log10(50))
    h = trend.history(_points(), "bart", now=2010.0, since=2004.0)
    assert h.level0 == pytest.approx(2.0)
    assert h.start == 2005.0


def test_count_le_matches_brute_force():
    rng = np.random.default_rng(0)
    rows = np.sort(rng.uniform(0, 10, (50, 7)), axis=1)
    rows[rng.random(rows.shape) < 0.3] = np.inf
    rows.sort(axis=1)
    query = rng.uniform(-1, 12, (50, 9))
    query[0, 0] = np.inf
    # the padding (inf) never counts, not even for an infinite query
    expected = rows[:, None, :] <= query[:, :, None]
    expected &= np.isfinite(rows)[:, None, :]
    expected = expected.sum(axis=2)
    np.testing.assert_array_equal(trend._count_le(rows, query), expected)


def test_posterior_location_is_the_endpoint_rate():
    """With many events and weak priors, the drift centers on decline / T."""
    rng = np.random.default_rng(1)
    sizes = rng.gamma(1.0, 0.5, 40)
    hist = trend.History(
        start=0.0,
        now=100.0,
        level0=10.0,
        level=10.0 - sizes.sum(),
        sizes=sizes,
        dates=np.sort(rng.uniform(0, 100, 40)),
        last_dates=np.zeros(40),
        impls=("x",) * 40,
        records=(),
    )
    weak = trend.Prior(rate_shape=0.5, rate_years=0.0, size_logsd=5.0, cv_logsd=2.0)
    settings = trend.Settings(prior=weak, pooled="none")
    mu = trend.posterior({"bart": hist}, settings, 20000, rng)["bart"]["mu"]
    assert np.median(mu) == pytest.approx(sizes.sum() / 100, rel=0.06)


def test_merging_events_keeps_location_and_widens():
    """Hiding intermediate frontier points cannot move the drift much."""
    rng = np.random.default_rng(2)
    sizes = rng.gamma(1.0, 0.4, 12)
    dates = np.sort(rng.uniform(0, 30, 12))

    def hist(s):
        return trend.History(
            0.0,
            30.0,
            5.0,
            5.0 - s.sum(),
            s,
            dates[: s.size],
            dates[: s.size],
            ("x",) * s.size,
            (),
        )

    merged = sizes.reshape(4, 3).sum(axis=1)
    settings = trend.Settings(pooled="none")
    full = trend.posterior({"bart": hist(sizes)}, settings, 20000, rng)["bart"]["mu"]
    coarse = trend.posterior({"bart": hist(merged)}, settings, 20000, rng)["bart"]["mu"]
    assert np.median(coarse) == pytest.approx(np.median(full), rel=0.2)
    width = lambda x: np.log(np.quantile(x, 0.95) / np.quantile(x, 0.05))
    assert width(coarse) > width(full)


@pytest.mark.parametrize("pooled", ["none", "cv", "all"])
def test_size_posterior_pooling(pooled):
    rng = np.random.default_rng(3)
    sizes = {"bart": np.array([0.2, 0.3, 1.5]), "other": np.array([0.6, 0.7])}
    out = trend.size_posterior(sizes, trend.Prior(), "gamma", pooled, 500, rng)
    same_cv = np.array_equal(out["bart"][1], out["other"][1])
    same_nu = np.array_equal(out["bart"][0], out["other"][0])
    assert same_cv == (pooled != "none")
    assert same_nu == (pooled == "all")
    for nu, cv in out.values():
        assert np.all(nu > 0)
        assert np.all(cv > 0)


def test_first_passage_is_the_first_jump():
    """With a tiny gap and a frozen competitor, passage - now ~ Exp(lam)."""
    rng = np.random.default_rng(4)
    n, lam = 20000, 0.3

    def hist(level):
        return trend.History(
            0.0, 10.0, level, level, np.array([]), np.array([]), np.array([]), (), ()
        )

    draws = {
        "bart": {
            "lam": np.full(n, lam),
            "nu": np.full(n, 0.5),
            "cv": np.ones(n),
            "mu": np.full(n, 0.15),
        },
        "other": {
            "lam": np.zeros(n),
            "nu": np.full(n, 0.5),
            "cv": np.ones(n),
            "mu": np.zeros(n),
        },
    }
    settings = trend.Settings(noise_sd=0.0)
    res = trend.forecast(
        {"bart": hist(1.0 + 1e-9), "other": hist(1.0)},
        draws,
        settings,
        now=10.0,
        horizon=1000.0,
        rng=rng,
    )
    wait = res.passage - 10.0
    assert np.all(np.isfinite(wait))
    assert stats.kstest(wait, "expon", args=(0, 1 / lam)).pvalue > 0.01
    assert np.all(res.trend == pytest.approx(10.0 + 1e-9 / 0.15))
    assert res.ahead[-1] == 1.0


def test_already_crossed():
    pts = [
        p._replace(time_s=p.time_s / 1e4) if p.group == "bart" else p for p in _points()
    ]
    res = trend.analyse(pts, ndraws=500, horizon=2050.0)
    assert res.gap_obs < 0
    s = trend.summary(res)
    assert s["p_already"] == pytest.approx(1.0)
    assert s["passage"] == res.now


def test_analyse_summary_runs():
    res = trend.analyse(_points(), ndraws=500, horizon=2060.0)
    s = trend.summary(res)
    for g in trend.GROUPS:
        assert s[f"mu_{g}_lo"] < s[f"mu_{g}"] < s[f"mu_{g}_hi"]
    assert 0 <= s["p_faster"] <= 1
    assert s["passage_by_2050"] >= s["passage_by_2040"]
    checks = trend.ppc(
        res.histories["bart"], res.draws["bart"], "gamma", np.random.default_rng(0)
    )
    assert set(checks) == {
        "events",
        "decline",
        "max_share",
        "longest_wait",
        "recent_share",
    }
