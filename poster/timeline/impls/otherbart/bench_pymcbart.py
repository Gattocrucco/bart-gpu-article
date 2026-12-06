"""pymc-bart driver, see ../../README.md. One config: `default`.

Model as in the pymc-bart examples: `mu ~ BART(X, y, m=200)`, `sigma ~
HalfNormal(sd(y))`, `y ~ Normal(mu, sigma)`, sampled by `pm.sample` with the
default step assignment (PGBART for mu, NUTS for sigma), one chain.

The PGBART step updates by default only a batch of 10% of the trees per
iteration (`batch=(0.1, 0.1)`): we pass `batch=(1.0, 1.0)` so that one PyMC
iteration updates all 200 trees once, and one unit of work is one iteration.
The W iterations are split into W//2 tuning (burn-in, NUTS adapts its step
size) and the rest kept. Only sigma is stored in the trace (the default would
also store the n-vector mu at every draw).
"""

import os
import sys

sys.path.insert(0, os.environ["TL_COMMON"])

import numpy as np  # noqa: E402
import pymc as pm  # noqa: E402
import pymc_bart as pmb  # noqa: E402
from bartrs import PGBART  # noqa: E402
from pymc_bart.utils import _get_posterior_sampler  # noqa: E402

import tl  # noqa: E402

args = tl.parse_args()
if args.config != "default":
    raise SystemExit(f"unknown config {args.config}")
X, y, Xtest, ytest, meta = tl.load(args.data)

tune = args.work // 2
draws = args.work - tune

start = tl.clock()
with pm.Model():
    mu = pmb.BART("mu", X, y, m=200)
    sigma = pm.HalfNormal("sigma", y.std())
    pm.Normal("y", mu, sigma, observed=y)
    step = PGBART([mu], batch=(1.0, 1.0))
    pm.sample(
        draws=draws, tune=tune, chains=1, cores=1, step=[step], random_seed=0,
        var_names=["sigma"], progressbar=False, compute_convergence_checks=False,
        blas_cores=args.threads,
    )  # fmt: skip
fit_s = tl.clock() - start

# posterior mean over all kept draws, from the trees stored on the BART op
sampler = _get_posterior_sampler(mu.owner.op)
preds = sampler.sample_posterior(Xtest, list(range(sampler.n_draws)), None)
pred = np.asarray(preds).reshape(sampler.n_draws, -1).mean(axis=0)
tl.report(fit_s, args.work, pmb.__version__, pred, ytest)
