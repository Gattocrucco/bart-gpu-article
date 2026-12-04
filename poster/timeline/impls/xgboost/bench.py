"""xgboost driver for the releases with Python bindings, see ../../README.md.

Configs: `exact`, `approx`, `hist` (cpu) and `gpu_hist`. Release 0.1 has no
Python bindings and uses `bench_cli.py` instead.

Must run on Python 2.7 to 3.x and on every release from 0.6 on, so the
parameters that were renamed are picked by version.
"""

from __future__ import print_function

import os
import sys

sys.path.insert(0, os.environ["TL_COMMON"])

import tl  # noqa: E402
import xgboost as xgb  # noqa: E402

args = tl.parse_args()
X, y, Xtest, ytest, meta = tl.load(args.data)


def version_tuple(version):
    """Leading numeric components of a version string, e.g. "0.7.post3" -> (0, 7)."""
    parts = []
    for part in version.split("."):
        if not part.isdigit():
            break
        parts.append(int(part))
    return tuple(parts)


version = version_tuple(xgb.__version__)

params = {
    "max_depth": 6,
    "eta": 0.1,
    "max_bin": 256,
    "nthread": args.threads,
    "seed": 0,
}
if version >= (0, 90):
    params.update(objective="reg:squarederror", verbosity=0)
else:
    # reg:squarederror is the 0.90 name of reg:linear; verbosity replaced silent
    params.update(objective="reg:linear", silent=1)
if args.config == "gpu_hist":
    if version >= (2, 0):
        params.update(tree_method="hist", device="cuda")
    else:
        params.update(tree_method="gpu_hist")
else:
    params.update(tree_method=args.config)

start = tl.clock()
dtrain = xgb.DMatrix(X, label=y, nthread=args.threads)
booster = xgb.train(params, dtrain, num_boost_round=args.work)
fit_s = tl.clock() - start

if args.config == "gpu_hist" and version >= (2, 0):
    # without a usable GPU these releases warn and silently train on the CPU
    # (the releases before abort instead); the config then says "cpu"
    import json

    device = json.loads(booster.save_config())["learner"]["generic_param"]["device"]
    assert device.startswith("cuda"), "trained on " + device + ", not on the GPU"

pred =booster.predict(xgb.DMatrix(Xtest, nthread=args.threads))
tl.report(fit_s, args.work, xgb.__version__, pred, ytest)
