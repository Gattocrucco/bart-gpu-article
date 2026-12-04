"""ThunderGBM driver, see ../../README.md.

Configs (both on GPU): `gpu_hist` (the default: tree_method "auto" picks
"hist" unless there are very many features) and `gpu_exact`.
"""

from __future__ import print_function

import os
import sys

sys.path.insert(0, os.environ["TL_COMMON"])

import tl  # noqa: E402

args = tl.parse_args()
os.environ["OMP_NUM_THREADS"] = str(args.threads)  # host-side OpenMP

import thundergbm  # noqa: E402
from thundergbm import TGBMRegressor  # noqa: E402

try:
    from importlib.metadata import version as dist_version
except ImportError:
    from pkg_resources import get_distribution

    def dist_version(name):
        return get_distribution(name).version


X, y, Xtest, ytest, meta = tl.load(args.data)

model = TGBMRegressor(
    objective="reg:linear",
    depth=6,  # levels of splits: a tree has at most 2^(depth+1)-1 nodes
    n_trees=args.work,
    learning_rate=0.1,
    max_num_bin=255,
    column_sampling_rate=1.0,
    bagging=0,
    n_gpus=1,
    verbose=0,
    tree_method={"gpu_hist": "hist", "gpu_exact": "exact"}[args.config],
)

start = tl.clock()
model.fit(X, y)  # converts X to CSR internally: included
fit_s = tl.clock() - start

pred = model.predict(Xtest)
# the package has no __version__: the version of the installed distribution,
# whose files are the ones imported (checked by the path below)
print("thundergbm loaded from %s" % thundergbm.__file__, file=sys.stderr)
tl.report(fit_s, args.work, dist_version("thundergbm"), pred, ytest)
