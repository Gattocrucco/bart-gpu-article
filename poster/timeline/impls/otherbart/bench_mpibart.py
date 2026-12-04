"""mpibart driver (Pratola et al. 2013 MPI BART), see ../../README.md.

One config: `default`. mpibart is driven through files and MPI programs. This
replicates what `mpiBart()` of its R wrapper (pbart.R in the same archive)
writes and runs, with the wrapper's defaults (m=200, sigdf=3, sigquant=0.9,
kfac=2, thin=1) except `burn=0, nd=W` (defaults 500, 1000). The number of
cutpoints is hard-coded to 100 in mpibart.cpp. Writing the files is part of
`fit_s`, a fixed cost.

MPI layout: rank 0 is a master that holds no data, ranks 1..T-1 each hold a
contiguous slice of the rows. We run T processes (at least 2, so at T=1 two
processes share the core, and then waiting processes yield instead of
spinning).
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
bindir = os.environ["TL_MPIBART_BIN"]

# no version string anywhere: `run` checks the sha256 of the archive the
# binaries were built from and passes the version here
version = os.environ["TL_MPIBART_VERSION"]

QCHISQ_01_3 = 0.58437437415518334  # qchisq(1 - sigquant, sigdf) in R
M, NU, KFAC = 200, 3, 2.0
numnodes = max(args.threads, 2)
mpirun = ["mpirun", "--allow-run-as-root", "--oversubscribe", "--bind-to", "none"]
env = None
if sys.platform == "darwin":
    # Open MPI 5 (Homebrew), not root: no --allow-run-as-root. The PMIx server
    # listens on the LAN address by default, where a macOS firewall that
    # blocks incoming connections makes MPI_Init fail ("PML add procs
    # failed"): keep it on the loopback interface, which PMIx skips unless
    # told to
    mpirun.remove("--allow-run-as-root")
    env = dict(
        os.environ,
        PMIX_MCA_pif_base_retain_loopback="1",
        PMIX_MCA_ptl_tcp_if_include="lo0",
    )
if args.threads < numnodes:
    # more processes than cores: waiting processes must yield, not spin
    mpirun += ["--mca", "mpi_yield_when_idle", "1"]


def run(cmd, cwd):
    # the programs chat on stdout: keep our stdout for the result line
    subprocess.run(
        cmd, check=True, cwd=cwd, stdout=sys.stderr, stderr=sys.stderr, env=env
    )


folder = tempfile.mkdtemp(prefix="mpibart-")
start = tl.clock()

my = y.mean()
yc = y - my
n, p = X.shape
# writeBartMpiFiles: contiguous slices x<i>.txt, y<i>.txt for i = 1..numnodes-1
for i, rows in enumerate(np.array_split(np.arange(n), numnodes - 1), start=1):
    np.savetxt(os.path.join(folder, f"y{i}.txt"), yc[rows], fmt="%.9g")
    np.savetxt(os.path.join(folder, f"x{i}.txt"), X[rows], fmt="%.9g")

# sigma prior: sighat from the linear regression of y on x, as lm() in the wrapper
design = np.column_stack([np.ones(n), X])
coef, *_ = np.linalg.lstsq(design, yc, rcond=None)
sighat = np.sqrt(np.sum((yc - design @ coef) ** 2) / (n - p - 1))
lam = sighat**2 * QCHISQ_01_3 / NU

# mpibart xroot yroot thin nd lambda burn m nu kfac fname
cmd = [
    "-np", str(numnodes), os.path.join(bindir, "mpibart"), "x", "y",
    "1", str(args.work), repr(lam), "0", str(M), str(NU), repr(KFAC), "",
]  # fmt: skip
run(mpirun + cmd, folder)
fit_s = tl.clock() - start

# bartpred on one process: reads trees.txt and xp1.txt, writes yp0.txt with the
# posterior mean
np.savetxt(os.path.join(folder, "xp1.txt"), Xtest, fmt="%.9g")
run(mpirun + ["-np", "1", os.path.join(bindir, "bartpred"), "xp", "p", ""], folder)
pred = np.loadtxt(os.path.join(folder, "yp0.txt")) + my

subprocess.run(["rm", "-rf", folder], check=False)
tl.report(fit_s, args.work, version, pred, ytest)
