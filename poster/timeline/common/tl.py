"""Shared helpers for the Python benchmark drivers.

Must keep working on Python 2.7 and on any numpy, because it is imported
inside the environments of very old releases.
"""

from __future__ import print_function

import argparse
import json
import os
import sys
import time

import numpy as np


def parse_args(argv=None):
    """Parse the command line every driver receives from its `run` script."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", default="")
    parser.add_argument("--version", default="")
    parser.add_argument("--config", default="")
    parser.add_argument("--data", required=True)
    parser.add_argument("--work", type=int, required=True)
    parser.add_argument("--threads", type=int, default=1)
    return parser.parse_args(argv)


def load(data_dir):
    """Return X (n, p), y (n,), Xtest, ytest as C-contiguous float64, and the metadata."""
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    n, p, ntest = meta["n"], meta["p"], meta["ntest"]

    def read(name, shape):
        a = np.fromfile(os.path.join(data_dir, name), dtype="<f8")
        # the files are column-major
        return np.ascontiguousarray(a.reshape(shape, order="F"))

    X = read("X.f64", (n, p))
    y = read("y.f64", (n,))
    Xtest = read("Xtest.f64", (ntest, p))
    ytest = read("ytest.f64", (ntest,))
    return X, y, Xtest, ytest, meta


def clock():
    """Wall-clock time in seconds."""
    return getattr(time, "perf_counter", time.time)()


def report(fit_s, work, version, pred_test=None, ytest=None, **extra):
    """Print the result line. Must be the last thing the driver prints."""
    out = {"fit_s": float(fit_s), "work": int(work), "version": str(version)}
    if pred_test is not None:
        err = np.asarray(pred_test, dtype=float).ravel() - np.asarray(ytest)
        out["rmse_test"] = float(np.sqrt(np.mean(err**2)))
    else:
        out["rmse_test"] = None
    out.update(extra)
    sys.stdout.flush()
    print("\n" + json.dumps(out))
    sys.stdout.flush()
