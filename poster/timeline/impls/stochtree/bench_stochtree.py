"""stochtree driver (PyPI package `stochtree`), see ../../README.md.

Configs:
- `mcmc`: all W iterations are Metropolis-Hastings MCMC sweeps started from
  root (`num_gfr=0, num_burnin=0, num_mcmc=W`).
- `gfr`: all W iterations are grow-from-root (XBART) sweeps
  (`num_gfr=W, num_burnin=0, num_mcmc=0`).

The release default (`num_gfr=5, num_burnin=0, num_mcmc=100`) is warm-start
BART: a few GFR sweeps, then MCMC.
"""

import importlib.metadata
import inspect
import os
import sys

sys.path.insert(0, os.environ["TL_COMMON"])

import numpy as np  # noqa: E402
import stochtree  # noqa: E402

import tl  # noqa: E402

args = tl.parse_args()
X, y, Xtest, ytest, meta = tl.load(args.data)

if args.config == "mcmc":
    iters = dict(num_gfr=0, num_burnin=0, num_mcmc=args.work)
elif args.config == "gfr":
    iters = dict(num_gfr=args.work, num_burnin=0, num_mcmc=0)
else:
    raise SystemExit(f"unknown config {args.config}")

# early releases have no __version__: read the installed metadata, and check
# that the module comes from the environment of that release
version = importlib.metadata.version("stochtree")
assert os.path.realpath(stochtree.__file__).startswith(os.path.realpath(sys.prefix))

model = stochtree.BARTModel()
params = inspect.signature(model.sample).parameters
if "general_params" in params:
    # 0.1.0 and later: parameters grouped in dicts, OpenMP threads
    kwargs = dict(
        general_params=dict(num_threads=args.threads, random_seed=0),
        mean_forest_params=dict(num_trees=200),
    )
else:
    # 0.0.1: flat arguments, single-threaded
    kwargs = dict(num_trees=200, random_seed=0)

start = tl.clock()
# no X_test: the test-set prediction is done below, outside the timing
model.sample(X_train=X, y_train=y, **iters, **kwargs)
fit_s = tl.clock() - start

draws = model.predict(Xtest)
if isinstance(draws, dict):
    draws = draws["y_hat"]
pred = np.asarray(draws).reshape(len(ytest), -1).mean(axis=1)
tl.report(fit_s, args.work, version, pred, ytest)
