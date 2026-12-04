"""scikit-learn driver, see ../../README.md.

Implementations, all from the same scikit-learn release:
- `sklearn-gbr`: GradientBoostingRegressor, config `exact`;
- `sklearn-hgb`: HistGradientBoostingRegressor, config `hist`;
- `sklearn-rf`: RandomForestRegressor, config `exact`.

Must run on Python 2.7 too (scikit-learn 0.11 environment). Constructor
arguments that were renamed across releases are chosen by looking at the
signature of the class, and the driver fails if a setting has no home.
"""

from __future__ import division, print_function

import inspect
import os
import sys

sys.path.insert(0, os.environ["TL_COMMON"])

import tl  # noqa: E402

args = tl.parse_args()

# HistGradientBoosting threads through OpenMP: set the limit before sklearn
# loads its OpenMP runtime, in case the driver is called outside the harness
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = str(args.threads)

import sklearn  # noqa: E402


def parameters(cls):
    """Names of the constructor arguments of an estimator class."""
    if hasattr(inspect, "signature"):
        return set(inspect.signature(cls.__init__).parameters)
    return set(inspect.getargspec(cls.__init__).args)


def pick(accepted, *names):
    """Return the first of `names` that the constructor accepts."""
    for name in names:
        if name in accepted:
            return name
    raise TypeError("none of %s is accepted by this release" % (names,))


def release():
    """scikit-learn version as a tuple of ints, e.g. (0, 11)."""
    parts = []
    for part in sklearn.__version__.split(".")[:2]:
        digits = "".join(c for c in part if c.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts)


if args.impl == "sklearn-gbr":
    from sklearn.ensemble import GradientBoostingRegressor as Model

    accepted = parameters(Model)
    kw = {
        "loss": "squared_error" if release() >= (1, 0) else "ls",
        pick(accepted, "learning_rate", "learn_rate"): 0.1,
        "n_estimators": args.work,
        "subsample": 1.0,
        "max_depth": 6,
        "random_state": 0,
    }
    if "max_features" in accepted:  # not in 0.11, where all features are used
        kw["max_features"] = None

elif args.impl == "sklearn-hgb":
    if release() < (1, 0):
        import sklearn.experimental.enable_hist_gradient_boosting  # noqa: F401
    from sklearn.ensemble import HistGradientBoostingRegressor as Model

    accepted = parameters(Model)
    kw = {
        "loss": "squared_error" if release() >= (1, 0) else "least_squares",
        "learning_rate": 0.1,
        "max_iter": args.work,
        "max_depth": 6,
        "max_leaf_nodes": 64,
        "max_bins": 255,
        "random_state": 0,
    }
    if "early_stopping" in accepted:
        kw["early_stopping"] = False
    else:  # before 0.23, early stopping is on iff n_iter_no_change is set
        kw["n_iter_no_change"] = None

elif args.impl == "sklearn-rf":
    from sklearn.ensemble import RandomForestRegressor as Model

    kw = {
        "n_estimators": args.work,
        "max_depth": None,
        "max_features": 33,
        "min_samples_split": 6,
        "min_samples_leaf": 1,
        "bootstrap": True,
        "n_jobs": args.threads,
        "random_state": 0,
    }

else:
    raise ValueError("unknown impl %r" % args.impl)

X, y, Xtest, ytest, meta = tl.load(args.data)
model = Model(**kw)
print("%s(%s)" % (Model.__name__, kw), file=sys.stderr)

start = tl.clock()
model.fit(X, y)
fit_s = tl.clock() - start

pred = model.predict(Xtest)
tl.report(fit_s, args.work, sklearn.__version__, pred, ytest)
