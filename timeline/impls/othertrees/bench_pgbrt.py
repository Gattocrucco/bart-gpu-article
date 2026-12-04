"""pGBRT driver, see ../../README.md.

Config: `exact` (pGBRT's only algorithm: presorted features, exact greedy
splits, features distributed over MPI processes).

pGBRT is a standalone MPI program that reads an SVMlight text file. The driver
writes the training set to a temporary file (a fixed cost, outside `fit_s`),
runs `mpirun -np T pgbrt ...`, and takes `fit_s` from pGBRT's own timer: from
the end of initialization (reading the file and presorting the features) to
the end of training. pGBRT prints every tree as it builds it; the driver parses
them to predict the test set.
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
X, y, Xtest, ytest, meta = tl.load(args.data)
n, p = X.shape

binary = os.environ["TL_PGBRT"]
with open(os.path.join(os.path.dirname(binary), "..", "VERSION")) as f:
    version = f.read().strip()


def write_svmlight(path, X, y):
    """Write `label qid:1 0:x0 1:x1 ...`, with 0-based feature indices.

    The `qid:1` is not optional: in pGBRT 0.9 a line without it loses its
    first feature (the parser skips the first pair unless it is a qid). The
    qid is parsed as feature 0 and then overwritten by the real feature 0.
    """
    fmt = ["%.17g"] + ["%d:%%.9g" % j for j in range(X.shape[1])]
    fmt[1] = "qid:1 " + fmt[1]
    np.savetxt(path, np.column_stack([y, X]), fmt=fmt, delimiter=" ")


def parse_tree(line):
    """Parse a tree printed by pGBRT, depth first: `feature:split:value,...`.

    Returns arrays feature, split, value, left, right over the nodes; leaves
    have feature -1. `value` is already multiplied by the learning rate.
    """
    nodes = [tuple(tok.split(":")) for tok in line.strip().split(",")]
    feature = np.array([int(f) for f, _, _ in nodes])
    split = np.array([float(s) for _, s, _ in nodes], dtype=np.float32)
    value = np.array([float(v) for _, _, v in nodes])
    left = np.full(len(nodes), -1)
    right = np.full(len(nodes), -1)
    pos = [0]

    def visit():
        i = pos[0]
        pos[0] += 1
        if feature[i] >= 0:
            left[i] = visit()
            right[i] = visit()
        return i

    visit()
    assert pos[0] == len(nodes), line
    return feature, split, value, left, right


def predict(trees, X):
    """Sum of the trees, going right when x >= split as pGBRT does."""
    X = X.astype(np.float32)
    rows = np.arange(X.shape[0])
    out = np.zeros(X.shape[0])
    for feature, split, value, left, right in trees:
        node = np.zeros(X.shape[0], dtype=int)
        while True:
            f = feature[node]
            inner = f >= 0
            if not inner.any():
                break
            go_right = X[rows, np.maximum(f, 0)] >= split[node]
            node = np.where(inner, np.where(go_right, right[node], left[node]), node)
        out += value[node]
    return out


mpirun = ["mpirun", "--bind-to", "none"]  # stay on the cpus the harness pinned
env = None
if sys.platform == "darwin":
    # Open MPI 5 (Homebrew): -np T fits in the 8 cores without
    # --use-hwthread-cpus. The PMIx server listens on the LAN address by
    # default, where a macOS firewall that blocks incoming connections makes
    # MPI_Init fail ("PML add procs failed", ranks that see a world of 1):
    # keep it on the loopback interface, which PMIx skips unless told to
    env = dict(
        os.environ,
        PMIX_MCA_pif_base_retain_loopback="1",
        PMIX_MCA_ptl_tcp_if_include="lo0",
    )
else:
    mpirun += [
        "--allow-run-as-root",
        # count hardware threads as slots, or Open MPI refuses -np T when T
        # exceeds the physical cores
        "--use-hwthread-cpus",
    ]

tmp = tempfile.mkdtemp(prefix="tl-pgbrt-")
try:
    train_file = os.path.join(tmp, "train.svm")
    write_svmlight(train_file, X, y)
    cmd = mpirun + [
        "-np", str(args.threads),
        binary,
        # options before the operands: pGBRT parses them with getopt, which
        # on macOS (BSD) stops at the first operand instead of permuting
        "-t",
        train_file,
        str(n),
        str(p),
        # pGBRT counts levels of nodes: it builds DEPTH-1 levels of splits
        "7",
        str(args.work),
        "0.1",
    ]  # fmt: skip
    print("$ " + " ".join(cmd), file=sys.stderr)
    out = subprocess.check_output(cmd, universal_newlines=True, env=env)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

times = {}
trees = []
for line in out.splitlines():
    if line.startswith("#time "):
        _, event, seconds = line.split()
        times[event] = float(seconds)
    elif line.startswith("#"):
        print(line, file=sys.stderr)
    elif ":" in line:
        trees.append(parse_tree(line))
    elif line.strip():
        last_metrics = line  # iteration,train_rmse every 10 trees
print("last metrics line: %s" % last_metrics, file=sys.stderr)
assert len(trees) == args.work, len(trees)

fit_s = times["finish"] - times["initialization"]
pred = predict(trees, Xtest)
tl.report(
    fit_s,
    args.work,
    version,
    pred,
    ytest,
    init_s=times["initialization"],
    max_leaves=int(max((t[0] < 0).sum() for t in trees)),
)
