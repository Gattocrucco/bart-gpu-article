"""xgboost 0.1 driver, see ../../README.md.

Release 0.1 is only a command-line program (`xgboost <config> [name=value ...]`)
with no Python bindings, so this driver writes the data in the program's own
binary buffer format, runs the training as a subprocess and times it, then gets
the test predictions with a second `task=pred` run.

`fit_s` is the wall-clock time of the training subprocess: program start-up,
reading the buffer and building its column-sorted copy, the boosting rounds and
writing the model. All but the rounds are a fixed cost that the harness
differences out.

The only config is `exact`: release 0.1 has the exact greedy column-wise tree
maker (`bst:tree_maker=1`, the default) and nothing histogram-based.

The release has no version string; the version reported is the one recorded by
`setup.sh` in `<env>/VERSION` next to the binary it built from the tag.
"""

from __future__ import print_function

import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.environ["TL_COMMON"])

import numpy as np  # noqa: E402
import tl  # noqa: E402

args = tl.parse_args()
assert args.config == "exact", "xgboost 0.1 only has the exact greedy algorithm"
env = os.environ["TL_ENV"]
binary = os.path.join(env, "bin", "xgboost")
with open(os.path.join(env, "VERSION")) as f:
    version = f.read().split()[0]

X, y, Xtest, ytest, meta = tl.load(args.data)


def write_buffer(path, X, y):
    """Write a dense matrix in the binary buffer format of 0.1.

    `regression::DMatrix::SaveBinary`: the row-major CSR part of
    `booster::FMatrixS` (size_t nrow, size_t row_ptr[nrow + 1], then nnz
    entries {uint32 findex; float32 fvalue}), an int `col_access` = 0 (the
    program then builds the sorted column copy itself on load), then float32
    labels.
    """
    n, p = X.shape
    entries = np.empty((n, p), dtype=[("findex", "<u4"), ("fvalue", "<f4")])
    entries["findex"] = np.arange(p, dtype="<u4")
    entries["fvalue"] = X
    with open(path, "wb") as f:
        np.array([n], dtype="<u8").tofile(f)
        (np.arange(n + 1, dtype="<u8") * p).tofile(f)
        entries.tofile(f)
        np.array([0], dtype="<i4").tofile(f)
        np.asarray(y, dtype="<f4").tofile(f)


tmp = tempfile.mkdtemp(prefix="xgboost01-")
try:
    write_buffer(os.path.join(tmp, "train.buffer"), X, y)
    write_buffer(os.path.join(tmp, "test.buffer"), Xtest, ytest)
    del X, Xtest
    with open(os.path.join(tmp, "train.conf"), "w") as f:
        f.write(
            "\n".join(
                [
                    "booster_type = 0",  # gradient boosted trees
                    "loss_type = 0",  # squared error
                    "bst:tree_maker = 1",  # the default, exact greedy by column
                    "bst:max_depth = 6",
                    "bst:eta = 0.1",
                    # 0.1 leaves the split loss threshold uninitialized: use
                    # the default that every later release has
                    "bst:gamma = 0",
                    "nthread = %d" % args.threads,
                    "bst:nthread = %d" % args.threads,
                    "silent = 1",
                    "seed = 0",
                    'data = "train.buffer"',
                    'test:data = "test.buffer"',
                    'model_out = "final.model"',
                    "",
                ]
            )
        )

    def xgboost(*extra):
        subprocess.check_call(
            [binary, "train.conf"] + list(extra), cwd=tmp, stdout=sys.stderr
        )

    start = tl.clock()
    xgboost("num_round=%d" % args.work)
    fit_s = tl.clock() - start

    xgboost("task=pred", "model_in=final.model", "name_pred=pred.txt")
    pred = np.loadtxt(os.path.join(tmp, "pred.txt"))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

tl.report(fit_s, args.work, version, pred, ytest)
