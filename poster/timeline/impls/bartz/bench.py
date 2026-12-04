"""bartz driver, see ../../README.md.

Configs: `cpu` and `gpu`, the same code on the jax platform that `run` selects
through JAX_PLATFORMS.

Uses the main high-level interface of each release:

- 0.0, 0.1.0: `bartz.BART`, a class imitating R's `BART::wbart`
- 0.2.0 to 0.7.0: the same class, renamed `bartz.BART.gbart`
- 0.8.0 onwards: `bartz.Bart`

All of them take the predictors as (p, n), predictors-by-rows, and bin them
themselves. All the iterations are kept draws (no burn-in, like the dbarts
driver), and the test prediction is the mean over them.
"""

from __future__ import print_function

import inspect
import os
import sys

sys.path.insert(0, os.environ["TL_COMMON"])

import tl  # noqa: E402

# import bartz before anything initializes a jax backend: recent releases set
# XLA_FLAGS at import time
import bartz  # noqa: E402
import jax  # noqa: E402
import numpy as np  # noqa: E402


def arrays(obj):
    """List the jax arrays held by a fitted model, pytree or plain object."""
    leaves = jax.tree_util.tree_leaves(obj)
    if len(leaves) == 1 and leaves[0] is obj:
        leaves = jax.tree_util.tree_leaves(vars(obj))
    return [leaf for leaf in leaves if isinstance(leaf, jax.Array)]


args = tl.parse_args()
X, y, Xtest, ytest, meta = tl.load(args.data)

version = bartz.__version__
vinfo = tuple(int(part) for part in version.split(".")[:2])
W = args.work

if vinfo < (0, 8):
    # gbart-like interface; set explicitly the defaults that 0.7.0 changed:
    # ntree (None, meaning 200 for continuous outcomes) and numcut (100)
    cls = bartz.BART if vinfo < (0, 2) else bartz.BART.gbart
    kw = dict(ntree=200, numcut=255, nskip=0, ndpost=W)
    if vinfo == (0, 6):
        # 0.6.0 runs the MCMC in chunks of `printevery` iterations and, when W
        # is not a multiple, keeps sampling (without saving) to the end of the
        # last chunk; a single chunk does exactly W iterations
        kw.update(printevery=W)
elif vinfo < (0, 10):
    # `Bart` with the gbart parameter names; num_chains=None is one chain
    # without a chain axis, the default in 0.8.0, 4 chains are from 0.9.0
    cls = bartz.Bart
    kw = dict(num_chains=None, nskip=0, ndpost=W)
    if vinfo < (0, 9):
        kw.update(ntree=200, numcut=255)
    else:
        kw.update(num_trees=200)
else:
    cls = bartz.Bart
    kw = dict(num_trees=200, num_chains=None, n_burn=0, n_save=W)

if meta["n"] >= 5000000 and "sigest" in inspect.signature(cls.__init__).parameters:
    # By default bartz sets the scale of the prior on the error variance from
    # the residual sd of a linear regression of y on X, computed on the device.
    # With 10^9 matrix entries that regression fails in the GPU linear algebra
    # of the older releases (a 32-bit size overflow in the SVD of 0.4.0, the
    # conjugate gradient of 0.10.0). So compute the same estimate here, on the
    # host and outside the timer, and pass it in: same prior, same sampler.
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    coef = np.linalg.solve(Xc.T.dot(Xc), Xc.T.dot(yc))
    resid = yc - Xc.dot(coef)
    kw.update(sigest=float(np.sqrt(resid.dot(resid) / (len(y) - X.shape[1]))))
    del Xc, resid

print("bartz", version, "jax", jax.__version__, "devices", jax.devices(), file=sys.stderr)
print("call:", cls.__name__, kw, file=sys.stderr)

start = tl.clock()
fit = cls(X.T, y, **kw)
# jax is asynchronous: wait for every array the fitted object holds
jax.block_until_ready(arrays(fit))
fit_s = tl.clock() - start

devices = set(str(d) for a in arrays(fit) for d in a.devices())
print("fitted arrays on:", devices, file=sys.stderr)

pred = fit.predict(Xtest.T)
if vinfo < (0, 9):
    pred = pred.mean(axis=0)  # the draws before 0.9.0, the mean after
tl.report(fit_s, W, version, np.asarray(pred), ytest)
