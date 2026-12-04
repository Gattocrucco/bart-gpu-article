"""catboost driver, see ../../README.md.

Configs: `cpu` and `gpu` (`task_type="GPU"`).

Settings that do not exist in old releases are mapped to the nearest
equivalent, detected from the signature of `CatBoostRegressor`:
- no row subsampling: `bootstrap_type="No"`, else `bagging_temperature=0`
  (Bayesian bootstrap with all weights equal to 1);
- no training files: `allow_writing_files=False` where it exists; in any
  case `train_dir` is a temporary directory, deleted afterwards.
`boosting_type` stays at the default of the release; the effective value is
added to the result line when the release can tell it.
"""

from __future__ import print_function

import inspect
import os
import re
import shutil
import sys
import tempfile

sys.path.insert(0, os.environ["TL_COMMON"])

import tl  # noqa: E402
import catboost  # noqa: E402
from catboost import CatBoostRegressor, Pool  # noqa: E402


def arg_names(func):
    """Return the names of the arguments of a function, on Python 2 and 3."""
    getargspec = getattr(inspect, "getfullargspec", None) or inspect.getargspec
    return set(getargspec(func).args)


args = tl.parse_args()
X, y, Xtest, ytest, meta = tl.load(args.data)

accepted = arg_names(CatBoostRegressor.__init__)
params = {
    "iterations": args.work,
    "depth": 6,
    "learning_rate": 0.1,
    "loss_function": "RMSE",
    "border_count": 254,
    "thread_count": args.threads,
    "random_seed": 0,
}
if "bootstrap_type" in accepted:
    params["bootstrap_type"] = "No"
else:
    params["bagging_temperature"] = 0
if "allow_writing_files" in accepted:
    params["allow_writing_files"] = False
# what is written anyway goes to a temporary directory instead of the working
# directory: all files in releases without allow_writing_files, and
# time_left.tsv in 0.6.1 on GPU, which ignores it
train_dir = tempfile.mkdtemp(prefix="tl-catboost-")
params["train_dir"] = train_dir
if "logging_level" in accepted:
    params["logging_level"] = "Silent"
else:
    params["verbose"] = False
if args.config == "gpu":
    params["task_type"] = "GPU"
    # by default catboost reserves 95% of the GPU memory up front: on a
    # machine shared with other jobs, the tests can ask for less
    if os.environ.get("TL_CATBOOST_GPU_RAM_PART"):
        params["gpu_ram_part"] = float(os.environ["TL_CATBOOST_GPU_RAM_PART"])
elif "task_type" in accepted:
    params["task_type"] = "CPU"

pool_kw = {}
if "thread_count" in arg_names(Pool.__init__):
    pool_kw["thread_count"] = args.threads

start = tl.clock()
dtrain = Pool(X, label=y, **pool_kw)
model = CatBoostRegressor(**params)
model.fit(dtrain)
fit_s = tl.clock() - start

shutil.rmtree(train_dir, ignore_errors=True)

extra = {}
if hasattr(model, "get_all_params"):
    # the parameters after the defaults of the release were filled in
    used = model.get_all_params()
    extra = {k: used[k] for k in ("boosting_type", "task_type") if k in used}
    print("effective parameters:", used, file=sys.stderr)
else:
    # older releases store the training options as JSON in the model file
    tmp = tempfile.mkdtemp(prefix="tl-catboost-")
    try:
        model.save_model(os.path.join(tmp, "model.cbm"))
        with open(os.path.join(tmp, "model.cbm"), "rb") as f:
            blob = f.read()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    found = re.search(b'"boosting_type":"(\\w+)"', blob)
    if found:
        extra["boosting_type"] = found.group(1).decode()
    start_json = blob.find(b'{"')
    if start_json >= 0:
        print("training options:", blob[start_json:start_json + 4000], file=sys.stderr)
if hasattr(model, "tree_count_"):
    extra["trees"] = int(model.tree_count_)

pred = model.predict(Xtest)
tl.report(fit_s, args.work, catboost.__version__, pred, ytest, **extra)
