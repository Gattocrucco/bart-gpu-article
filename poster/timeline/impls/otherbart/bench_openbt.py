"""OpenBT driver, see ../../README.md. One config: `default`.

OpenBT is driven through files and MPI command-line programs. This replicates
what `openbt(model="bart")` and `predict.openbt` of its R wrapper (Ropenbt,
same tag) write and run, with the wrapper's defaults except: `numcut=255`
(default 100), `nadapt=0, nskip=0, ndpost=W` (defaults 1000, 100, 1000).
Writing the files is part of `fit_s`, a fixed cost.

The MPI layout of OpenBT: rank 0 is a master that holds no data, ranks
1..tc-1 each hold a contiguous slice of the rows. We run `tc = T` processes
(at least 2, so at T=1 two processes share the core, and then waiting
processes yield instead of spinning).
"""

import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.environ["TL_COMMON"])

import numpy as np  # noqa: E402

import tl  # noqa: E402

args = tl.parse_args()
if args.config != "default":
    raise SystemExit(f"unknown config {args.config}")
X, y, Xtest, ytest, meta = tl.load(args.data)
bindir = os.environ["TL_OPENBT_BIN"]

# the CLI has no version option: `run` checks the tag of the source the
# binaries were built from and passes it here
version = os.environ["TL_OPENBT_VERSION"]

NUMCUT = 255
M = 200
tc = max(args.threads, 2)
mpirun = [
    "mpirun", "--allow-run-as-root", "--oversubscribe", "--bind-to", "none",
    "-np", str(tc),
]  # fmt: skip
if args.threads < tc:
    # more processes than cores: waiting processes must yield, not spin
    mpirun += ["--mca", "mpi_yield_when_idle", "1"]


def write(path, values, fmt="%.9g"):
    # whitespace-separated numbers, row-major, as R's write(t(x)) makes them;
    # the C++ side reads them with `>>`, so the line layout does not matter
    np.savetxt(path, values, fmt=fmt)


def spearman(x):
    ranks = np.empty_like(x)
    for j in range(x.shape[1]):
        ranks[np.argsort(x[:, j], kind="stable"), j] = np.arange(x.shape[0])
    return np.corrcoef(ranks, rowvar=False)


def run(cmd, folder):
    # the programs chat on stdout: keep our stdout for the result line
    subprocess.run(cmd + [folder], check=True, stdout=sys.stderr, stderr=sys.stderr)


folder = tempfile.mkdtemp(prefix="openbt-")
start = tl.clock()

# defaults of openbt(model="bart")
n, p = X.shape
fmean = y.mean()
yc = y - fmean
k = 2.0
tau = (yc.max() - yc.min()) / (2 * np.sqrt(M) * k)
overallsd = yc.std(ddof=1)
overallnu = 10
config = [
    4, "x", "y", 0.0,  # MODEL_BART, file roots, offset (y is centered)
    M, 1,  # ntree, ntreeh
    args.work, 0, 0, 100,  # ndpost, nskip, nadapt, adaptevery
    tau, 0.0, overallsd**2, overallnu,  # tau, beta0, overalllambda, overallnu
    0.95, 2.0, 0.95, 2.0,  # base, power, baseh, powerh
    tc, "s", "chgv", "f", "fsd", "FALSE", "wpr", "FALSE",
    0.7, 0.5, 0.0, 0.5,  # pbd, pb, pbdh, pbh
    0.1, 0.1, 0.1, 0.1,  # stepwpert, stepwperth, probchv, probchvh
    5, 5, 100,  # minnumbot, minnumboth, printevery
    "xi", "model", "FALSE",
]  # fmt: skip
with open(os.path.join(folder, "config"), "w") as f:
    f.write("\n".join(map(str, config)) + "\n")

# data split in contiguous slices over the tc - 1 workers, as the wrapper does
for i, rows in enumerate(np.array_split(np.arange(n), tc - 1), start=1):
    write(os.path.join(folder, f"y{i}"), yc[rows])
    write(os.path.join(folder, f"x{i}"), X[rows])
    write(os.path.join(folder, f"s{i}"), np.ones(len(rows)), fmt="%d")
write(os.path.join(folder, "chgv"), spearman(X))

# numcut equally spaced cutpoints between floor(min) and ceiling(max)
lo, hi = np.floor(X.min(axis=0)), np.ceil(X.max(axis=0))
for j in range(p):
    cuts = lo[j] + (hi[j] - lo[j]) / (NUMCUT + 1) * np.arange(1, NUMCUT + 1)
    write(os.path.join(folder, f"xi{j + 1}"), cuts)

run(mpirun + [os.path.join(bindir, "openbtcli")], folder)
fit_s = tl.clock() - start

# prediction, as predict.openbt: test rows split over all tc ranks
with open(os.path.join(folder, "config.pred"), "w") as f:
    f.write("\n".join(map(str, ["model", 4, "xi", "xp", "fp", args.work, M, 1, p, 2, tc, fmean])) + "\n")
parts = np.array_split(np.arange(len(ytest)), tc)
for i, rows in enumerate(parts):
    write(os.path.join(folder, f"xp{i}"), Xtest[rows])
run(mpirun + [os.path.join(bindir, "openbtpred")], folder)
pred = np.concatenate([
    np.loadtxt(os.path.join(folder, f"model.mdraws{i}"), ndmin=2).mean(axis=0)
    for i in range(tc)
])  # fmt: skip

subprocess.run(["rm", "-rf", folder], check=False)
tl.report(fit_s, args.work, version, pred, ytest)
