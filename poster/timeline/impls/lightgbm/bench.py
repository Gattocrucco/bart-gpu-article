"""lightgbm driver, see ../../README.md.

Configs: `cpu` (the histogram learner), `gpu` (the OpenCL learner) and `cuda`
(the CUDA learner).
"""

from __future__ import print_function

import os
import sys

sys.path.insert(0, os.environ["TL_COMMON"])

import tl  # noqa: E402
import lightgbm as lgb  # noqa: E402

args = tl.parse_args()
X, y, Xtest, ytest, meta = tl.load(args.data)

params = {
    "objective": "regression",
    "num_leaves": 64,
    "max_depth": 6,
    "learning_rate": 0.1,
    "max_bin": 255,
    "bagging_fraction": 1.0,
    "feature_fraction": 1.0,
    "num_threads": args.threads,
    # info level: the log shows the device the GPU learners picked
    "verbose": 1,
}
if args.config in ("gpu", "cuda"):
    params["device_type"] = args.config

start = tl.clock()
dtrain = lgb.Dataset(X, label=y)
booster = lgb.train(params, dtrain, num_boost_round=args.work)
fit_s = tl.clock() - start

# up to tag v2.0 the Python package calls itself 0.1 whatever the release:
# setup.sh records the tag and commit the library was built from next to it
version = str(lgb.__version__)
extra = {}
stamp = os.path.join(sys.prefix, "TL_VERSION")
if version == "0.1" and os.path.exists(stamp):
    with open(stamp) as f:
        tag, commit = f.read().split()[:2]
    version = tag
    extra["commit"] = commit
lib = getattr(getattr(lgb.basic, "_LIB", None), "_name", None)
print("library:", lib, file=sys.stderr)

pred = booster.predict(Xtest)
tl.report(fit_s, args.work, version, pred, ytest, **extra)
