All the work in this directory done by Claude Fable 5.2 and Claude Opus 5.5.

# Software timeline benchmark (prototype)

How fast was each release of each decision-tree-ensemble package? One fixed
regression task, one point per release: running time against release date.
Prototype quality: settings are harmonized by rule of thumb, each point is
measured once.

## What is measured

**Seconds per sweep of 200 trees**: the marginal wall-clock time to build or
update 200 trees once, on a training set of `n` rows and `p = 100` continuous
features.

| method | one unit of work (`--work`) | sweep of 200 trees |
| --- | --- | --- |
| BART | one MCMC iteration of a 200-tree ensemble | 1 unit |
| gradient boosting | one tree (one boosting round) | 200 units |
| random forest | one tree | 200 units |

A BART fit needs many sweeps and a boosting fit one, so this is a throughput
measure. `plot.py` turns it into the time of a fit: one sweep for boosting and
forests, 1000 sweeps for BART (the same arbitrary factor as in the article,
`--bart-sweeps`), and for the BART samplers that are not plain MCMC from an
empty ensemble the mix of sweeps of their own defaults (`RECIPES` in
`plot.py`: 40 grow-from-root sweeps for XBART, 5 of those plus 100 MCMC
iterations for stochtree).

"Marginal" means fixed costs are subtracted: `harness.py` runs each driver at
two or more work amounts `W` and takes `(t2 - t1) / (W2 - W1)`. So data
loading, binning, JIT compilation, GPU start-up and JVM start-up all drop out,
and drivers do not have to separate them from the training loop.

### Settings

Fixed across all implementations of a method, whatever the package default is:

- **All**: regression, squared error / Gaussian likelihood, no validation set,
  no early stopping, no cross-validation, no evaluation during training.
- **Gradient boosting**: trees of depth 6 (at most 64 leaves; for leaf-wise
  growers set both the depth limit and 64 leaves), learning rate 0.1, no row or
  column subsampling, 255/256 histogram bins where configurable.
- **Random forest**: fully grown trees, `mtry = 33` (`p / 3`), minimum node
  size 5, bootstrap sample of size `n`.
- **BART**: 200 trees, the package's default prior (the standard one is
  `alpha = 0.95`, `beta = 2`, `k = 2`), one chain, 255 cutpoints per predictor
  where configurable. `--work W` is the total number of MCMC iterations,
  burn-in included. Avoid storing `O(W n)` output (training-set draws, trees).

Everything else stays at the package default of that release.

A release can have several **configs**: named algorithm variants such as
`exact` / `hist` / `gpu_hist`. List the release's default algorithm and the
fastest one it offers when they differ, plus the GPU one if it has it.

### Which releases

The plot shows two frontier curves, one for BART and one for everything else:
the best time available at each date. A release that is later and slower than
another one of its group is off the frontier and need not be timed. So the
work goes in two stages, the `stage` field in `releases.json`:

1. **Scouting**: the first and the latest release of each implementation, and
   the releases with a documented step change (first histogram method, first
   GPU version). Packages rarely get slower, so the latest release bounds all
   the older ones: an implementation whose latest release is off the frontier
   already at the date of its first release can be dropped whole.
2. **History**: the intermediate releases, only for the implementations that
   reach the frontier, and only where their first and latest release differ.

The scouting was done on one rented machine, with every bartz release in it.
The final run times fewer releases, each on the better of two machines (see
*Machines*): the releases on or near a frontier, and of bartz 0.4.0 (the end
of its first burst of development), 0.10.0 (where its GPU time starts falling
again) and 0.15.0.

### Threads and devices

The harness pins every job to the same `T` physical cores with `taskset` and
passes `--threads T`. Drivers must hand `T` to the package where it has a
thread setting, so that it does not oversubscribe the pinned cores. A package
that can only use one thread uses one. BART packages that parallelize over
chains still run one chain. The MPI codes run `T` processes, one of which is a
master that holds no data.

macOS has no core pinning: there the thread count is the only control, and the
machine must be idle for the threads to stay on the performance cores.

### Machines

One results file per machine, in `results/`:

| results file | machine | what was timed |
| --- | --- | --- |
| `i7_10700KF-rtx3060.jsonl` | rented: 4 pinned cores of an i7-10700KF, RTX 3060 | scouting: everything, n = 10^5 and 10^6 |
| `m1pro.jsonl` | Apple M1 Pro, 6 threads, 16 GB | final: CPU configs, n = 10^5 and 10^6 |
| `rtxpro5000.jsonl` | rented: RTX PRO 5000 Blackwell, 6 pinned cores of an EPYC 7402 | final: GPU configs, n = 10^5, 10^6, 10^7 |
| `rtx5060ti.jsonl` | rented: RTX 5060 Ti | GPU configs at n = 10^6, from a compatibility test |

The final figure combines the CPU times of the laptop, which is faster than
the rented CPUs and is what the article's CPU numbers come from, with the GPU
times of the card used in the article. `plot.py` reads those two files by
default.

A release that could not be timed at the size of the plot (too slow, or out of
memory: on the laptop BayesTree, bartMachine, flexBART and XBART stop at
10^5, and everything on CPU stops at 10^6) is extrapolated in `n`, along the
straight line through its two largest sizes or proportionally from one, and
drawn hollow.

Environments are not portable between GPU architectures: old GPU releases run
on newer cards only through code that the driver compiles on the fly and
caches, and bartz 0.4.0 needs a newer JAX (0.4.33 instead of 0.4.26) on a
Blackwell card. The `setup.sh` of each family handles this on the machine it
runs on.

## Datasets

`gen_data.py` (run in the repo environment) writes `data/n<N>_p<P>/`, generated
by the same `datasim.make_data` as the article's benchmarks:

| file | content |
| --- | --- |
| `X.f64`, `Xtest.f64` | raw little-endian float64, **column-major** `(n, p)` |
| `y.f64`, `ytest.f64` | raw little-endian float64 |
| `meta.json` | `n`, `p`, `ntest`, noise sd, sd of `y` |
| `dims.txt` | `n p ntest` as plain text, for readers without JSON |

`common/tl.py` (Python 2.7 to 3.x, needs only numpy) and `common/tl.R` (base R)
load them and print the result line.

## Driver contract

Each family is a directory `impls/<family>/` with:

- `run`: executable, `run <impl> <version> <config> --data DIR --work W --threads T`.
  It selects the environment of that release and executes the driver, and
  fails if that environment is missing. `TL_FALLBACK=1` makes those of the
  Python packages, of gbm and of rforest run whatever is installed instead,
  only to try the harness on a machine that has not been set up: the timing is
  then of another release.
- `releases.json`: which releases exist and their state (schema below).
- `setup.sh`: the commands that build the environments on Linux. Those of the
  GPU families (bartz, xgboost, catboost, lightgbm, othertrees) take the
  releases to build as arguments and were replayed unattended on a fresh
  machine; the others are records of an interactive session, best effort.
- `setup-mac.sh`: the same for macOS on Apple silicon, CPU only, without any
  system-wide installation.
- `envs/`: the environments, one per release, not in git.
- driver scripts (`bench.py`, `bench.R`, ...) and any patches.

A driver loads the data, fits, and prints as its **last line of stdout** a JSON
object:

```json
{"fit_s": 12.3, "work": 50, "version": "0.9-32", "rmse_test": 0.61}
```

- `fit_s`: wall-clock seconds from in-memory arrays to fitted model, for `W`
  units of work. Include any dataset-container construction; exclude reading
  the files and predicting on the test set when the API lets you.
- `version`: the version string **reported by the loaded package at run time**,
  to prove the right release was loaded. If a release has no such string, find
  another way to be sure and say how in `notes`.
- `rmse_test`: RMSE on the test set, as a sanity check that the model learned
  something (it must be clearly below the `y_sd` in `meta.json` once `W` is not
  tiny). `null` only if predicting is truly impractical.

Anything else may go to stdout before the last line, or to stderr.

### `releases.json`

```json
{
  "family": "xgboost",
  "work_unit": "tree",
  "work_min": 2,
  "work_max": 400,
  "releases": [
    {
      "impl": "xgboost",
      "method": "boosting",
      "version": "0.90",
      "date": "2019-05-20",
      "date_source": "PyPI upload",
      "stage": 2,
      "configs": [
        {"name": "exact", "device": "cpu"},
        {"name": "hist", "device": "cpu"},
        {"name": "gpu_hist", "device": "gpu"}
      ],
      "default_config": "exact",
      "status": "ok",
      "notes": "pip wheel"
    }
  ]
}
```

- `work_unit`: `"tree"` or `"sweep"` (BART). `work_min` / `work_max` bound the
  work amounts the harness tries; they can be overridden per release or config.
- `method`: `"boosting"`, `"forest"` or `"bart"`.
- `date`: release date, `YYYY-MM-DD`, with `date_source` saying where it is from.
- `stage`: 1 for the scouting releases, 2 for the others (see *Which releases*).
- `status`: `"todo"`, `"ok"` (builds, runs, and passes the sanity check on the
  small dataset) or `"failed"` (with the reason in `notes`). The harness only
  runs `"ok"` releases.
- `notes`: how it was obtained, what was patched, anything odd. Read these
  before trusting a point: they record every departure from a stock build and
  from the settings above.
- `mac`: `{"status": ..., "notes": ...}`, the same two for the macOS build,
  which is set up separately. On macOS the harness goes by this status.

## Running

The final run, from the repo root. The GPU half, as root on a fresh rented
Ubuntu 24.04 machine:

```sh
bash poster/timeline/box_setup.sh          # system packages, datasets up to 10^6
# the 10^7 dataset: the gen_data.py command of box_setup.sh, with `-n 10000000`
bash poster/timeline/impls/bartz/setup.sh build 0.4.0 0.10.0 0.15.0
bash poster/timeline/impls/xgboost/setup.sh 0.7 0.80 3.4.1
bash poster/timeline/impls/catboost/setup.sh 0.6.1 1.2.10
bash poster/timeline/impls/lightgbm/setup.sh 4.7.0 4.7.0-cuda
bash poster/timeline/impls/othertrees/setup.sh thundergbm

harness() {
    uv run --no-project --python 3.14 poster/timeline/harness.py --threads 6 \
        --devices gpu --out poster/timeline/results/rtxpro5000.jsonl "$@"
}
for d in n100000_p100 n1000000_p100 n10000000_p100; do
    # --timeout 1800 at 10^7
    harness --data poster/timeline/data/$d --target 20 --timeout 900 --only \
        bartz/bartz/0.4.0/gpu bartz/bartz/0.10.0/gpu bartz/bartz/0.15.0/gpu
    harness --data poster/timeline/data/$d --target 10 --timeout 900 --only \
        'xgboost/*/*/gpu_hist' 'catboost/*/*/gpu' lightgbm/lightgbm/4.7.0/gpu \
        lightgbm/lightgbm/4.7.0/cuda 'othertrees/thundergbm/*/gpu_hist'
done
```

The CPU half, on the idle laptop. The `setup-mac.sh` scripts install nothing
outside `envs/` and a scratch directory, so they expect to find Apple clang,
git, `uv`, `micromamba`, and from Homebrew R, gfortran, cmake, Open MPI, libomp
and the JDK that R is configured with:

```sh
for f in poster/timeline/impls/*/setup-mac.sh; do bash "$f"; done
uv run python poster/timeline/gen_data.py -n 100000 1000000

harness() {
    caffeinate -is uv run python poster/timeline/harness.py --threads 6 \
        --out poster/timeline/results/m1pro.jsonl "$@"
}
harness --data poster/timeline/data/n100000_p100 --target 20 --timeout 900 --only 'bartz/*'
harness --data poster/timeline/data/n100000_p100 --target 10 --timeout 900
harness --data poster/timeline/data/n1000000_p100 --target 20 --timeout 1800 --only 'bartz/*'
# at 10^6 only what fits in 16 GB
harness --data poster/timeline/data/n1000000_p100 --target 10 --timeout 1800 --only \
    'dbarts/*' 'bart/*' 'gbm/*' 'otherbart/mpibart/*' 'stochtree/stochtree/*' \
    'lightgbm/*' 'othertrees/*' 'xgboost/xgboost/0.1/*' \
    xgboost/xgboost/3.4.1/hist 'catboost/*' 'sklearn/*'
# the two forests of 2002 take 36 minutes per tree at 10^6
harness --data poster/timeline/data/n1000000_p100 --target 1 --timeout 10800 --only \
    'rforest/breiman-fortran/*' 'rforest/randomForest/3.3-2/*'
```

The scouting run used the same harness with `--threads 4`, on every release
with status `ok`, at 10^5 and 10^6.

`harness.py` needs only the standard library, but the Python of the repo
(3.14). It appends one record per (release, config, dataset) to the output file
and skips what is already there, so it can be interrupted and resumed;
`--redo` times again. A release that hits the timeout at one size is skipped at
the larger ones. Driver stderr goes to `poster/timeline/logs/`.

```sh
uv run python poster/timeline/plot.py    # the figure, at the largest n
```

The figure is drawn at its printed size, 65.5 × 51 cm by default (`--width`
and `--height`, in centimeters on the poster). Its text, lines and markers are
the ones of a plot with the default 10 pt font of matplotlib, all enlarged to
the font size of the axes on the poster, `--fontsize`, 32 pt by default; the
labels inside the axes are 0.8 times that. The page has no background around
the axes, which are white: on the poster, the ticks and the labels of the axes
are on whatever is under the figure.

The figures go to `poster/timeline/plots/`, which is not in git. `plot.py`
stops with an error if a timing has `version_ok` false, i.e., its driver
reported another version than the release it is filed under: time it again
with `--redo`.

## Trend model

```sh
uv run python poster/timeline/plot.py --forecast    # the figure, with both frontiers extrapolated
uv run python poster/timeline/trend.py              # the extrapolation alone, with its checks
uv run pytest poster/timeline/test_trend.py         # its tests, which a bare `pytest` does not collect
```

`trend.py` is a Bayesian model of the two frontiers as jump processes, giving
posteriors for their rates of improvement and for the date at which the BART
one first gets below the other; `trend_check.py` is its calibration study. On
these data it cannot tell which frontier falls faster, so the figure leaves the
extrapolation out by default.
