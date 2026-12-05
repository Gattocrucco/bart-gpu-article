"""xgboost driver for releases 0.32 to 0.60, see ../../README.md.

These releases are built from source by setup-mac.sh, with their Python
interface left in the source tree rather than installed: `wrapper/xgboost.py`
(a single module) up to 0.40, `python-package/xgboost` from 0.47 on.

Configs:

- `exact`: the exact greedy column-wise tree maker, the default of every one
  of these releases (`updater=grow_colmaker,prune`; `tree_method=exact` in
  0.60, whose default `auto` is the same below 2^22 rows).
- `approx`: the sketch-based approximate tree maker (`grow_histmaker,prune`),
  from 0.40 on. 0.60 selects it with `tree_method=approx`; 0.40 and 0.47 have
  no such parameter and select it themselves only for row-split distributed
  training and external memory, so it is set directly with
  `updater=grow_histmaker,prune`, the same updater those modes pick. The
  number of candidate splits per feature is the size of the pruned sketch,
  `sketch_ratio / sketch_eps`: `sketch_eps` is set so that it is 256, the
  number of histogram bins of the benchmark (the defaults are 0.1 in 0.40 and
  0.47, 0.03 in 0.60, i.e. 20 and 66 candidates).

The packages report no usable version (none up to 0.40, "0.4" in 0.47, "0.6"
in 0.60), so the version reported is the tag recorded by setup-mac.sh in
`<env>/VERSION`, after checking that the package and its library were loaded
from that environment and that the package's own string, if any, is a prefix
of the tag.
"""

from __future__ import print_function

import os
import sys

sys.path.insert(0, os.environ["TL_COMMON"])

import tl  # noqa: E402

args = tl.parse_args()
env = os.path.realpath(os.environ["TL_ENV"])
with open(os.path.join(env, "VERSION")) as f:
    version = f.read().split()[0]
old = version in ("0.32", "0.40")
sys.path.insert(
    0, os.path.join(env, "src", "wrapper" if old else "python-package")
)

import numpy as np  # noqa: E402
import xgboost as xgb  # noqa: E402

lib = xgb.xglib if old else xgb.core._LIB
for path in (xgb.__file__, lib._name):
    assert os.path.realpath(path).startswith(env + os.sep), path + " not from " + env
reported = getattr(xgb, "__version__", None)
assert reported is None or version.startswith(reported), (reported, version)

X, y, Xtest, ytest, meta = tl.load(args.data)

params = {
    "max_depth": 6,
    "eta": 0.1,
    # reg:squarederror is the 0.90 name of reg:linear
    "objective": "reg:linear",
    "silent": 1,
    "nthread": args.threads,
    "seed": 0,
}
if args.config == "exact":
    if version == "0.60":
        params["tree_method"] = "exact"
elif args.config == "approx":
    assert version != "0.32", "0.32 has only the exact tree maker"
    if version == "0.60":
        params["tree_method"] = "approx"
    else:
        params["updater"] = "grow_histmaker,prune"
        # what the command-line program does first: start rabit, the
        # allreduce library of the approximate tree maker, which without a
        # tracker runs as a single process. Their python interfaces never
        # start it, and the tree maker then crashes in its first allreduce.
        # rabit::engine::Init(int argc, char **argv), with no arguments
        lib["_ZN5rabit6engine4InitEiPPc"](0, None)
    # sketch_ratio (2, the default) / sketch_eps = 256 candidate splits
    params["sketch_eps"] = 2.0 / 256
else:
    raise ValueError("unknown config " + args.config)

nan = float("nan")
start = tl.clock()
# missing=nan as in later releases (0.32 to 0.47 default to 0.0); the data
# has no missing values
dtrain = xgb.DMatrix(X, missing=nan)
dtrain.set_label(y)
booster = xgb.train(params, dtrain, num_boost_round=args.work)
fit_s = tl.clock() - start

pred = booster.predict(xgb.DMatrix(Xtest, missing=nan))
tl.report(fit_s, args.work, version, pred, ytest)
