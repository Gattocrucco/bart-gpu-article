"""Tests for `speedup.py`, the speed-up of bartz on GPU over dbarts.

Not under the `testpaths` of the repo: run `uv run pytest poster/barplot/test_speedup.py`.
"""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parent / "speedup.py"
_SPEC = importlib.util.spec_from_file_location("speedup", _PATH)
speedup = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(speedup)

SETTING = {"ntree": 200, "p": 100}


def _series(package: str, device: str, times: dict[int, float], **setting):
    return speedup.Series(package, device, SETTING | setting, times)


def _lines():
    """Three lines: dbarts stops first, then bartz on CPU, then bartz on GPU."""
    dbarts = _series("dbarts", "cpu", {10: 1.0, 100: 30.0})
    bartz_cpu = _series("bartz", "cpu", {10: 2.0, 100: 10.0, 1000: 80.0})
    bartz_gpu = _series("bartz", "gpu", {10: 5.0, 100: 5.0, 1000: 4.0, 10000: 8.0})
    return dbarts, bartz_cpu, bartz_gpu


def test_gain_is_at_the_largest_common_size():
    """The ratio is taken where both lines were timed, not at their own ends."""
    dbarts, bartz_cpu, _ = _lines()
    assert speedup.gain(dbarts, bartz_cpu) == (100, 3.0)


def test_gain_without_a_common_size():
    """Lines that share no size can't be compared."""
    a = _series("dbarts", "cpu", {10: 1.0})
    b = _series("bartz", "cpu", {20: 1.0})
    with pytest.raises(ValueError, match="common n"):
        speedup.gain(a, b)


def test_speedup_chains_the_two_gains():
    """3x on CPU at n=100, 20x on GPU at n=1000, and the times that go with them."""
    result = speedup.compute(*_lines())
    assert (result.cpu_n, result.cpu_gain) == (100, 3.0)
    assert (result.n, result.gpu_gain) == (1000, 20.0)
    assert result.factor == 60.0
    assert result.bartz_s == 4.0
    # dbarts at n=1000: 3 times the 80 s of bartz on the same CPU
    assert result.dbarts_s == 240.0
    assert result.dbarts_s / result.bartz_s == result.factor


def test_lines_of_different_settings():
    """The three lines must be of the same panel of the figure."""
    dbarts, bartz_cpu, bartz_gpu = _lines()
    other = _series("bartz", "gpu", bartz_gpu.times, p=50)
    with pytest.raises(ValueError, match="same setting"):
        speedup.compute(dbarts, bartz_cpu, other)


def test_lines_in_the_wrong_roles():
    """Swapped lines are refused instead of giving the inverse of something."""
    dbarts, bartz_cpu, bartz_gpu = _lines()
    with pytest.raises(ValueError, match="expected the lines"):
        speedup.compute(bartz_cpu, dbarts, bartz_gpu)
    with pytest.raises(ValueError, match="one device"):
        speedup.compute(dbarts, bartz_gpu, bartz_cpu)


def test_dbarts_timed_at_the_final_size():
    """With dbarts timed where the GPU is compared, there is nothing to chain."""
    dbarts, bartz_cpu, bartz_gpu = _lines()
    longer = _series("dbarts", "cpu", dbarts.times | {1000: 400.0})
    with pytest.raises(ValueError, match="directly"):
        speedup.compute(longer, bartz_cpu, bartz_gpu)


def test_format_time():
    """Units as in the timeline figure, digits as asked."""
    assert speedup.format_time(19.6) == "19.6 s"
    assert speedup.format_time(19.6, 2) == "20 s"
    assert speedup.format_time(10440, 2) == "2.9 h"
    assert speedup.format_time(90) == "1.5 m"
    assert speedup.format_time(0.0196) == "19.6 ms"
    assert speedup.format_time(2 * 86400) == "2 d"


def test_the_results_of_the_article_give_500():
    """The files behind the article's figure give the factor the article states."""
    result = speedup.compute(
        speedup.load_series(speedup.DBARTS),
        speedup.load_series(speedup.BARTZ_CPU),
        speedup.load_series(speedup.BARTZ_GPU),
    )
    assert result.dbarts.setting == SETTING
    assert 5 <= result.cpu_gain < 6  # "5x on CPU", which is 5.6 rounded down
    assert speedup.round_digits(result.gpu_gain, 1) == 100  # "100x on GPU"
    assert speedup.round_digits(result.factor, 1) == 500  # "for a total 500x"
