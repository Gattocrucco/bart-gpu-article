"""YDF (Yggdrasil Decision Forests) driver, see ../../README.md.

Configs: `exact` (the default: numerical splits on presorted raw values) and
`hist` (numerical columns discretized into 255 bins before training).
"""

from __future__ import print_function

import os
import sys

sys.path.insert(0, os.environ["TL_COMMON"])

import tl  # noqa: E402
import ydf  # noqa: E402

args = tl.parse_args()
X, y, Xtest, ytest, meta = tl.load(args.data)
ydf.verbose(0)


def columns(X):
    """Dict of named feature columns, the in-memory dataset YDF takes."""
    return {"x%d" % j: X[:, j] for j in range(X.shape[1])}


learner = ydf.GradientBoostedTreesLearner(
    label="y",
    task=ydf.Task.REGRESSION,
    num_trees=args.work,
    # YDF counts nodes, not splits: max_depth=1 is a lone root, so 7 levels of
    # nodes are 6 levels of splits, at most 64 leaves
    max_depth=7,
    shrinkage=0.1,
    subsample=1.0,
    num_candidate_attributes=-1,  # all features
    validation_ratio=0.0,
    early_stopping="NONE",
    discretize_numerical_columns=args.config == "hist",
    num_discretized_numerical_bins=255,
    num_threads=args.threads,
    random_seed=0,
)

data = columns(X)
data["y"] = y
start = tl.clock()
model = learner.train(data)
fit_s = tl.clock() - start

assert model.num_trees() == args.work, model.num_trees()
pred = model.predict(columns(Xtest))
tl.report(fit_s, args.work, ydf.__version__, pred, ytest)
