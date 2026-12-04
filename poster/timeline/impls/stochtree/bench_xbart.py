"""XBART driver (PyPI package `xbart`), see ../../README.md.

One config, `gfr`: XBART only has grow-from-root sweeps; one unit of work is
one sweep over the 200 trees. `parallel` (a bool, the only thread setting;
the pool then starts `std::thread::hardware_concurrency()` workers) stays at
its default False, see the notes in releases.json.
"""

from __future__ import print_function

import os
import sys

sys.path.insert(0, os.environ["TL_COMMON"])

import tl  # noqa: E402
import xbart  # noqa: E402

args = tl.parse_args()
if args.config != "gfr":
    raise SystemExit("unknown config " + args.config)
X, y, Xtest, ytest, meta = tl.load(args.data)

# the packages have no __version__: read the installed metadata, and check that
# the module comes from the environment of that release
import pkg_resources  # noqa: E402

version = pkg_resources.get_distribution("xbart").version
assert os.path.realpath(xbart.__file__).startswith(os.path.realpath(sys.prefix))

# everything else at the release's default (num_cutpoints=100, n_min=1,
# mtry="auto", alpha=0.95, beta=1.25, tau="auto", kap=16, s=4). burnin=0
# instead of 15 so that any W >= 1 is allowed: the burn-in sweeps cost the same
# as the others, except that in 0.1 they ignore mtry (see notes).
model = xbart.XBART(num_trees=200, num_sweeps=args.work, burnin=0, seed=0)

start = tl.clock()
model.fit(X, y)
fit_s = tl.clock() - start

# (ntest, num_sweeps) in both releases
draws = model.predict(Xtest) if version == "0.1" else model.predict(Xtest, return_mean=False)
pred = draws.mean(axis=1)
tl.report(fit_s, args.work, version, pred, ytest)
