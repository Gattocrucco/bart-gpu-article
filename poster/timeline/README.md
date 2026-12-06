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
- **Gradient boosting**: trees of at most 64 leaves, by a depth limit of 6
  where the package has one (leaf-wise growers get both the depth limit and
  the 64 leaves), by the number of leaves alone where it has none (gbm,
  jforests); learning rate 0.1, no row or column subsampling, 255/256
  histogram bins where configurable.
- **Random forest**: fully grown trees, `mtry = 33` (`p / 3`), minimum node
  size 5, bootstrap sample of size `n`.
- **BART**: 200 trees, the package's default prior (the standard one is
  `alpha = 0.95`, `beta = 2`, `k = 2`), one chain, 255 cutpoints per predictor
  where configurable. `--work W` is the total number of MCMC iterations,
  burn-in included. Avoid storing `O(W n)` output (training-set draws, trees).

Everything else stays at the package default of that release.

The two groups of the figure are BART and every other ensemble of regression
trees made by boosting or by bagging. A release that cannot be given one of
the settings above is timed all the same if the departure costs it time, or
changes its time little, and the departure is written in its notes: bagging
over all the features stands for a random forest (Weka, ipred), AdaBoost.R2
for gradient boosting (TMVA in 2009), trees that stop at depth 25 for fully
grown ones (OpenCV). It is left out if the departure spares it most of the
work: boosting over stumps, trees of 2 leaves, is not timed (Weka 3.2). See
*From gbm to pgbrt* for each case.

A release can have several **configs**: named algorithm variants such as
`exact` / `hist` / `gpu_hist`. List the release's default algorithm and the
fastest one it offers when they differ, plus the GPU one if it has it.

### Which releases

The plot shows two frontier curves, one for BART and one for everything else:
the best time available at each date. A release that is later and slower than
another one of its group is off the frontier and need not be timed. So the
work goes in stages, the first two being the `stage` field in `releases.json`:

1. **Scouting**: the first and the latest release of each implementation, and
   the releases with a documented step change (first histogram method, first
   GPU version). Packages rarely get slower, so the latest release bounds all
   the older ones: an implementation whose latest release is off the frontier
   already at the date of its first release can be dropped whole.
2. **History**: the intermediate releases, only for the implementations that
   reach the frontier, and only where their first and latest release differ.
3. **Gaps**: the releases that could still lower a frontier of the figure, at
   n = 10^7, by 1.3 times or more. A release that was not timed counts as no
   faster than the next timed release of its package. If that one is 1.3 times
   or more below the frontier of its group as it stands 45 days after the
   untimed release, the untimed release may have lowered the frontier that
   much for a month and a half or longer: one release of that gap is timed,
   the middle one first, until no gap is left.

The scouting was done on one rented machine, with every bartz release in it.
The final run times fewer releases, each on the better of two machines (see
*Machines*): the releases on or near a frontier, and of bartz 0.4.0 (the end
of its first burst of development), 0.10.0 (where its GPU time starts falling
again) and 0.15.0. The gaps were closed on the same two kinds of machine, after
looking for the steps of GPU boosting on a cheaper card.

What the third stage found, at n = 10^7:

- **Boosting on CPU**: between pgbrt (2011) and lightgbm 1 (2017) the frontier
  was a staircase of H2O and xgboost releases, from h2o 2.2.0.1 (February 2014)
  on. Since jforests was timed (see *From gbm to pgbrt*), what is left of it
  are the H2O releases from 3.8.2.1 (April 2016) on. gbm after 0.6 and the
  random forest of scikit-learn stay off the frontier whole:
  their latest releases, which bound the older ones, are slower than the
  frontier was when their first ones came out.
- **Boosting on GPU**: from xgboost 0.7 (December 2017) the time falls 4 times
  in six months, through catboost 0.6.1, 0.7.2, 0.8.1 and 0.9.1.1 (July 2018),
  and has not changed since, within the error of the timings (see
  *Precision*).
- **BART**: steps at dbarts 0.9-11 (2019) and bartz 0.12.0 (2026).

What it could not settle:

- The H2O builds between 2.0.1.2 (30 November 2013) and 2.2.0.1 (2 February
  2014) are not in H2O's download bucket any more, so the first H2O step, of
  1.5 times, may be up to two months older. h2o 2.4.2.1 does not run on the
  JDK 8 that the other old H2O releases use. Neither matters for the figure
  any more: jforests is below all of these releases, and before them.
- The H2O releases up to 3.10 score the training set while they train, which
  cannot be turned off, against the settings above. Their times, which make
  the frontier from 2016 to 2017, are somewhat pessimistic; the one of
  3.0.0.7, which is off the frontier, a lot.
- Some GPU releases do not run on a Blackwell card: xgboost 0.90 and 1.0.0
  (illegal memory access), catboost 0.7 (a bug of its Python GPU wrapper) and
  0.9.0 (segmentation fault). Their neighbours were timed instead.
- Packages do get slower sometimes: bartz 0.8.0 is 1.5 times slower than 0.4.0
  at 10^7, catboost 1.2 slower than the releases around it. A release hidden
  by such a regression would have gone unnoticed.

### From gbm to pgbrt

After those stages the frontier of everything but BART had nothing between gbm
0.6 (February 2003) and pgbrt (August 2011), and fell 42 times there. That was
an artefact: the list of packages had been written from memory, and for those
years it had gbm, randomForest and closed software. So the open
implementations of ensembles of regression trees released from 2000 to
mid-2012 were looked for where the software of the time is listed (mloss.org,
the software track of JMLR, the archives of Google Code, SourceForge and CRAN)
and in the papers that compare implementations or describe the entries of the
learning-to-rank challenge of 2010. Of those that do regression with squared
error, are open and can still be downloaded, these were timed, each at the
first release that does the task, at the latest one, which bounds those in
between, and where its use of threads changed:

| implementation | releases | what it is |
| --- | --- | --- |
| `weka` | 3.3.5 (January 2003), 3.4, 3.6.0, 3.8.7 | Weka's `AdditiveRegression` of `REPTree`s: boosting of trees that sort each feature once per tree. Java, one thread |
| `weka-bagging` | 3.2 (March 2001), 3.3.5, 3.8.7 | Weka's `Bagging`: in 3.2, which has no `REPTree`, of the regression trees of `M5Prime`, which sort the rows by every feature at every node; from 3.3.5 of unpruned `REPTree`s, in threads from 3.7.1 (2010) |
| `opencv-rf` | 1.0.0 (October 2006), 2.0.0, 2.2.0, 2.4.13.7, 5.1.0 | the random forest of OpenCV's `ml` module: C++, exact splits on features sorted once per tree, the split search in threads from 2.0 to 2.4 |
| `opencv-gbt` | 2.2.0 (December 2010), 2.3.1, 2.4.13.7 | the gradient boosted trees of the same module, on the same tree code |
| `jforests` | 0.0.1 (September 2011), 0.3, 0.5 | boosting on histograms, Java, the split search in threads |
| `randomjungle` | 1.2.362 (2011, dated by its paper: May 2010), 2.1.0 | Random Jungle, the predecessor of ranger: C++, a sort at every node, the trees in OpenMP threads |
| `bst` | 0.2 (March 2011), 0.3-24 | R: boosting as a loop over `rpart` |
| `ipred` | 0.4-0 (March 2002), 0.9-16 | R: bagging of `rpart` trees |
| `tmva-bdt` | 5.24.00 (June 2009) | the boosted decision trees of TMVA, in ROOT: C++, splits on a histogram of each feature made anew at every node, one thread. This is AdaBoost.R2, its only boosting for regression in that release |
| `tmva-gbt` | 5.26.00 (December 2009), 5.28.00, 6.40.04 | its gradient boosting, with a Huber loss in ROOT 5, in threads in ROOT 6 |
| `tmva-rf` | 5.24.00, 6.40.04 | its bagging of randomised trees: a random forest |

They are in the families `weka`, `opencv` and `tmva`, and in `othertrees`
(jforests), `rforest` (Random Jungle, ipred) and `gbm` (bst), built and timed
on the laptop only. The releases of TMVA go by the version of the ROOT they
came in: they are TMVA 4.0.1, 4.0.4 and 4.1.0, and the TMVA of ROOT 6.

What they change, at n = 10^7:

- **2001**: the bagging of Weka 3.2 takes 26 days, on one thread. It is the
  earliest release in the figure, a year older than Breiman's Fortran and
  randomForest, which take 54 days, so the frontier starts with it and the two
  forests of 2002 are off it. This holds for large n only: at 10^5 the Fortran
  is 3.1 times faster than Weka 3.2, at 10^6 it is 2 times slower, since its
  time grows 90 times between the two sizes and that of Weka 14.5 times.
- **2003**: Weka 3.3.5 came out a month before gbm 0.6 and takes 2.8 days
  where gbm takes 2.4, so both are on the frontier, a small step apart. The
  later releases of Weka are no faster.
- **2006**: the forest of OpenCV 1.0 takes 3.8 hours on one thread, 15 times
  less than gbm. This is the step that fills the gap. The releases after it
  are 2.7 to 6 times slower: 2.0 reworked the tree code to use less memory,
  at twice the time per thread, and its threads, which share out the features
  at each node, do not make up for it (see the notes in the catalog).
- **2009**: the boosted trees of TMVA in ROOT 5.24 take 3.2 hours on one
  thread, 1.18 times less than the forest of OpenCV 1.0: a small step, and
  smaller at smaller n (1.06 at 10^5), but more than two timings of the same
  release differ by (see *Precision*). They are AdaBoost.R2, not gradient
  boosting. The rest of TMVA is off the frontier: its forest of the same
  release takes 8.7 hours, its gradient boosting 4.2 hours in ROOT 5.28
  (December 2010), and in ROOT 5.26, a year earlier, 29 times longer than that
  at 10^5, the only size it was timed at. The latest ROOT, on 6 threads, takes
  3.0 hours for gradient boosting and 8.5 for the forest: what TMVA took on
  one thread in 2009.
- **2010**: Random Jungle takes 2.5 hours on 6 threads, 1.25 times less than
  TMVA. It is in the figure at the date of its paper, May 2010, although
  what was timed is a release of 2011: see below. The boosted trees of OpenCV
  2.2 (December 2010) take the same 3.8 hours as its forest of 2006, so they
  are off the frontier.
- **2011**: jforests 0.0.1, a month after pgbrt, takes 19 minutes where pgbrt
  takes 1.35 hours. H2O gets below that only with 3.8.2.1 (April 2016), so the
  staircase of H2O and xgboost releases that the third stage found from 2014
  on is off the frontier until then. The later releases of jforests are on
  it, 4% and 9% below the first: the same time, within the error.
- bst (17 hours, in 2011) and the bagging of Weka 3.3.5 (4 days, in 2003) are
  off the frontier.

What to keep in mind about them:

- **The OpenCV releases on the frontier cannot run n = 10^7.** They size a
  buffer with a 32-bit integer, which overflows above 2.7 million rows of 100
  features in 1.0 and above 5.3 million from 2.0 to 2.3; 2.4 can address them.
  The figure extrapolates their times from 10^5 and 10^6 like those of every
  release on CPU: its sizes are beyond what the packages of those years were
  written for, and the extrapolation stands for a release where a limit of
  this kind has been lifted.
- **OpenCV's trees stop at depth 25**, whatever is asked, so its forests are
  not fully grown: at 10^6, 29% of the rows of a tree end in a leaf that the
  settings would split again. This shortens the timing little. In fully grown
  trees of scikit-learn on the same data, the nodes below depth 25 are 0.8% of
  the split search at 10^5 and 3.3% at 10^6, counting the rows of each node
  that is split.
- OpenCV is built with the threads that each release offered (OpenMP in 2.0,
  TBB from 2.2), which its default build on Linux left off. Its data are in
  single precision, and 1.0 also computes the out-of-bag error while it
  trains.
- **jforests** departs from the settings where it has no option. It makes one
  bin per distinct value of a feature rescaled to the integers up to 32,766,
  not 255 bins, which costs it time at small n: it takes only 3 times longer
  at 10^6 than at 10^5. Its trees grow best-first to 64 leaves with no depth
  limit, and its leaves hold at least 0.25% of the rows, its default. Its
  command-line tools read integer targets only, since it was written for
  ranking, so the driver calls its classes, which work in doubles.
- **Weka**'s boosting runs on one thread in every release, and the model of
  3.3.5 drops the last tree it builds. Bagging, in Weka and in ipred, is not a
  random forest: every split looks at all 100 features, 3 times the split
  search of `mtry = 33`.
- **Weka 3.2 bags the regression trees of M5'**, the only trees it has for a
  numeric target besides stumps. The split is M5's own: it maximizes the
  reduction of the fifth root of the variance, not of the variance, over the
  cuts that leave a fifth of the rows of the node on each side. Nodes are
  split down to 4 rows, and the grown tree is then pruned, which cannot be
  turned off and removes most of it on these data: 1875 leaves are left at
  n = 10^5. The time is that of growing the whole tree, which sorts the rows
  of every node by each feature in turn. Each tree keeps the rows of all its
  nodes, so at 10^6 the timing is the difference between 1 tree and 2.
- **TMVA is the code of 2009 on the ROOT of 2026.** ROOT 5 predates Apple
  silicon, so the `tmva` sources of each ROOT 5 release are compiled against
  the libraries of ROOT 6.40 from conda-forge, never its own TMVA. The files
  that grow the trees are compiled as they were released; what was changed
  to make the rest compile is in the catalog.
- **The boosting of TMVA in June 2009 is AdaBoost.R2**, not gradient
  boosting: there is no learning rate, and the prediction is a weighted
  median of the trees. Its gradient boosting came in December 2009, with a
  Huber loss, the only one it has until ROOT 6, and with a sort of the
  residuals at every tree that makes its time grow like n^2; ROOT 5.28, a
  year later, mended the sort. A leaf of its boosted trees holds 40 rows or
  more, the default of ROOT 5 (10 in 5.28); the driver sets the same 40 in
  ROOT 6, whose default, 0.2% of the rows, would stop the trees before depth
  6. In every release the data are in single precision, and the cuts tried
  at a node are a grid over the range of the feature there: 255 for
  boosting, and 20, the default, for the forest. The forest gives each row
  a Poisson weight instead of drawing n rows, and its first tree, in ROOT
  5.24, is grown on the data as they are.
- **Random Jungle is dated by its paper, and timed in a later release.** The
  paper came out on 26 May 2010, with release 1.0.352, which is lost: the
  earliest source that survives is a fork of 1.2.362, with test outputs of
  September 2011. The figure takes the time of 1.2.362 for the one of 1.0.352,
  and names the point "randomjungle", without a version, as it does for
  mpibart. The `NEWS` file of the program supports this: between the two
  releases it lists only fixes and new options, none about how trees are
  grown, and its last entry about the speed of regression trees is of a
  release long before the paper. If the assumption is wrong, the point belongs
  in September 2011, after pgbrt and jforests and above them: the frontier
  would then stay at the 3.2 hours of TMVA until pgbrt.
- **ipred** is in a results file of its own, `m1pro-ipred.jsonl`, which the
  figure does not read. Its time per tree grows like n^2: 133 times from 10^4
  to 10^5 with the rpart of 2002, 42 times with the current one. So it cannot
  be timed at 10^6, where the current release does not finish 2 trees in 2
  hours, and extrapolating to 10^7 from 10^5, which is all the figure could
  do, would put ipred 0.4-0 below Breiman's Fortran, which is 8 times faster
  at 10^5, came out two weeks earlier, and is extrapolated from 10^6.

What was left out without a timing, for how it finds splits or what it runs
on:

- rt-rank (2010), which scans the whole of every feature at every node, as
  gbm does, in threads;
- the serial codes that sort at every node: ALGLIB, RF-ACE, Orange, ELF, Clus
  and the package of Geurts. Random Jungle, which does that, takes 23 s per
  tree and thread at 10^6 where OpenCV 1.0 takes 7, and gets ahead of it only
  with its 6 threads;
- Mahout, which needs Hadoop, and the R packages built on conditional
  inference trees (party, mboost);
- RankLib and JSAT, whose trees came after jforests.

And one that was tried and is not the task: the boosting of Weka before 3.3.5.
`AdditiveRegression` is there from 3.1.9 (October 2000), with a number of
iterations from 3.2, but the trees of those releases cannot be given 64
leaves. They are the stump, a tree of 2 leaves, and the regression tree of
`M5Prime`, grown to leaves of 1 to 3 rows. At n = 10^4 the boosting of 3.2
takes 26 s per 200 stumps and 1850 s per 200 trees of `M5Prime`, where the
boosting of 3.3.5 at depth 6 takes 50 s and the bagging of 3.2 itself 1070 s.
Over stumps it is spared most of the work; over the trees of `M5Prime` it is
slower than the bagging of the same release, which is the one in the figure.

And by the rules: what only classifies (FastRandomForest, PARF, FEST, Weka's
own random forest until 2014 and many others), what is closed (Friedman's
MART, TreeNet, MATLAB, GUIDE), what has no surviving copy of those years
(TreeExtra) and what came out after mid-2012.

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
| `m1pro.jsonl` | Apple M1 Pro, 6 threads, 16 GB | final and gaps: CPU configs, n = 10^5 and 10^6 |
| `m1pro-ipred.jsonl` | the same | ipred, n = 10^4 to 10^6: not in the figure, see *From gbm to pgbrt* |
| `rtxpro5000.jsonl` | rented: RTX PRO 5000 Blackwell, 6 pinned cores of an EPYC 7402 | final: GPU configs, n = 10^5, 10^6, 10^7 |
| `rtxpro5000-2.jsonl` | rented: another machine with the same card and CPU | gaps: GPU configs, n = 10^5, 10^6, 10^7 |
| `rtxpro5000-2-calibration.jsonl` | the same | three releases of `rtxpro5000.jsonl` again, n = 10^7 |
| `rtx5060ti.jsonl` | rented: RTX 5060 Ti | GPU configs at n = 10^6, from a compatibility test |
| `ryzen7_5700X-rtx5060ti.jsonl` | rented: RTX 5060 Ti, 6 pinned cores of a Ryzen 7 5700X | scouting of the gaps: GPU boosting, n = 10^7 |

The final figure combines the CPU times of the laptop, which is faster than
the rented CPUs and is what the article's CPU numbers come from, with the GPU
times of the card used in the article. `plot.py` reads `m1pro.jsonl` and the
two `rtxpro5000` files by default; where they time the same release, the later
file wins (catboost 0.6.1 at 10^7, timed again over more trees).

The two machines with the RTX PRO 5000 agree: on the second one xgboost 3.4.1
takes 0.97 times what it takes on the first, catboost 1.2.10 0.99 times and
bartz 0.15.0 1.07 times (the calibration file, which the figure does not use).
The file of the scouting on the RTX 5060 Ti keeps its failed and disturbed
attempts: the last record of a release is the one to read.

A release that could not be timed at the size of the plot (too slow, or out of
memory: on the laptop BayesTree, bartMachine, flexBART, XBART and the threaded
bagging of Weka stop at 10^5, and everything on CPU stops at 10^6) is
extrapolated in `n`, along the
straight line through its two largest sizes or proportionally from one, and
drawn hollow. The proportional one flatters a release whose time grows faster
than n at the sizes it was timed at: the boosting of Weka 3.3.5 takes 22 times
longer at 10^6 than at 10^5, so from 10^5 alone it would look 2.3 times
faster at 10^7 than it does from both. A release timed at one size that lands
on a frontier is to be timed at the next one, or left out.

A release whose time is known to grow much faster than n, and that could be
timed at one size only, is not extrapolated: with `"extrapolate": false` in
the catalog the figure draws it at the sizes it was timed at and leaves it out
at the larger ones. This is the gradient boosting of TMVA in ROOT 5.26, which
takes 132 times longer at 10^5 than at 10^4: proportionally to n it would show
4.7 days at 10^7, where the n^2 law gives 100 times more. (ipred, whose time
grows the same way, is kept out by its results file instead: see *From gbm to
pgbrt*.)

Environments are not portable between GPU architectures: old GPU releases run
on newer cards only through code that the driver compiles on the fly and
caches, and bartz 0.4.0 needs a newer JAX (0.4.33 instead of 0.4.26) on a
Blackwell card. The `setup.sh` of each family handles this on the machine it
runs on.

### Precision

A time is one difference between two runs, so what varies in the fixed costs
from run to run goes into it. This matters for the GPU releases of catboost
before 1.2.10 at n = 10^7: each run spends 3.5 to 5.5 minutes before the first
tree, give or take several seconds, while 200 trees take 4 to 15 s. They are
timed over 1200 trees (`work_min` 200 and `work_max` 1600 in the catalog,
`--target 60`), which leaves an error of about 1 s per 200 trees: catboost
0.6.1 took 19.8 s over 265 trees on the first machine and 15.3 s over 1200 on
the second.

So the 4.1 to 5.4 s of the catboost releases from 0.9.1.1 (2018) on and the
5.1 and 5.2 s of the latest xgboost and catboost are the same time within the
error, and which of them ends the frontier in the figure is an accident.

On the laptop, the releases on the frontier from 2003 to 2011 were timed twice
at 10^6, in the evening and in the night after: the times differ by 2 to 4%,
and by 12% for Weka 3.3.5, whose first timing had the machine in use. So the
steps of a few percent on the CPU part of the frontier are accidents too: the
three releases of jforests, the boosting of OpenCV 2.2 after the forest of
1.0, the last two of H2O. The step of TMVA below OpenCV 1.0 is beyond that, if
not by much: at 10^6 the boosting of ROOT 5.24 took 1148 s per 200 trees in
the final timing and 1192 and 1198 s in two rough ones on a busy machine,
against 1346 and 1394 s for OpenCV.

A program that deals its trees out to its threads when it starts needs work
amounts that are multiples of the thread count (`work_per_thread` in the
catalog). The first timings of Random Jungle at 10^6, from 1 and 2 trees,
were of one thread, 5 to 6 times slower; they are still in the results file, before
the ones from 6 and 12 trees that the figure reads. Each of its runs at that
size spends 7 minutes outside the trees, writing and parsing a text file of
1.2 GB, against 27 s for 6 trees, and still its two releases, which grow the
same forest, come out 3% apart.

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
        {"name": "exact", "device": "cpu", "parallel": true},
        {"name": "hist", "device": "cpu", "parallel": true},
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
- `work_per_thread`, per family, release or config: true where the program
  deals its trees out to the threads in equal shares when it starts, the
  remainder to one of them, so that its time is the time of the largest share.
  The harness then tries only multiples of the thread count. Random Jungle
  needs it: with fewer trees than threads, one thread grows them all.
- `method`: `"boosting"`, `"forest"` or `"bart"`.
- `parallel`, in each CPU config: whether it runs on more than one thread or
  process. The harness offers the same `T` threads to every driver, so this is
  a fact about the release: it is true where the package has threads and the
  driver hands `T` to it, and for the MPI codes. bartz on CPU counts as
  parallel, since XLA runs it on its own thread pool, although it keeps
  little more than one core busy. A package that parallelizes only what the
  benchmark does not use (chains, cross-validation) is not parallel here. The
  figure draws the two kinds with different markers.
- `date`: release date, `YYYY-MM-DD`, with `date_source` saying where it is from.
  The harness copies it into each result, but `plot.py` takes it from here, so
  that a date can be corrected after the timing.
- `label`, optional: the name of the release in the figure, where the package
  and the version would mislead (mpibart, Random Jungle 1.2.362: see the end
  of *Running*).
- `extrapolate`, optional: false where the time of the release grows much
  faster than `n`, so that `plot.py` leaves it out at the sizes it was not
  timed at instead of extrapolating (see *Machines*).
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
        xgboost/xgboost/0.7/gpu_hist xgboost/xgboost/0.80/gpu_hist \
        xgboost/xgboost/3.4.1/gpu_hist catboost/catboost/0.6.1/gpu \
        catboost/catboost/1.2.10/gpu lightgbm/lightgbm/4.7.0/gpu \
        lightgbm/lightgbm/4.7.0/cuda 'othertrees/thundergbm/*/gpu_hist'
done
```

The gaps on GPU, on a second machine set up the same way, in the order the
rule of *Which releases* asked for them:

```sh
bash poster/timeline/impls/bartz/setup.sh build 0.8.0 0.12.0 0.15.0
bash poster/timeline/impls/xgboost/setup.sh 1.2.0 2.0.0 3.4.1
bash poster/timeline/impls/catboost/setup.sh 0.6.1 0.7.2 0.8.1 0.9.1.1 0.10.2 0.26 1.2.10

harness() {
    uv run --no-project --python 3.14 poster/timeline/harness.py --threads 6 \
        --devices gpu --out poster/timeline/results/rtxpro5000-2.jsonl "$@"
}
for d in n10000000_p100 n1000000_p100 n100000_p100; do
    # the old catboost releases need a long run, see Precision
    harness --data poster/timeline/data/$d --target 60 --timeout 2700 --only \
        catboost/catboost/0.7.2/gpu catboost/catboost/0.8.1/gpu \
        catboost/catboost/0.9.1.1/gpu catboost/catboost/0.10.2/gpu \
        catboost/catboost/0.26/gpu
    harness --data poster/timeline/data/$d --target 20 --timeout 1800 --only \
        bartz/bartz/0.8.0/gpu bartz/bartz/0.12.0/gpu
    harness --data poster/timeline/data/$d --target 10 --timeout 1800 --only \
        xgboost/xgboost/1.2.0/gpu_hist xgboost/xgboost/2.0.0/gpu_hist
done
# catboost 0.6.1 again, over more trees than on the first machine
harness --data poster/timeline/data/n10000000_p100 --target 60 --timeout 2700 --only \
    catboost/catboost/0.6.1/gpu
```

The calibration file is the same commands for xgboost 3.4.1, catboost 1.2.10
(`--target 10`) and bartz 0.15.0 at 10^7. The `setup.sh` scripts of the GPU
families run each release once on the smallest dataset, to fill the cache of
the GPU code that old releases compile on a new card; `TL_NO_WARM=1` skips
that.

The CPU half, on the idle laptop. The `setup-mac.sh` scripts install nothing
outside `envs/` and a scratch directory, so they expect to find Apple clang,
git, `uv`, `micromamba`, and from Homebrew R, GCC (for gfortran, and for the
`g++-15` that compiles Random Jungle), cmake, Open MPI, libomp and the JDK
that R is configured with:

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
# the gaps. The `setup-mac.sh` scripts build these releases too, except dbarts:
bash poster/timeline/impls/dbarts/setup-mac.sh 0.9-8 0.9-11 0.9-23
for d in n100000_p100 n1000000_p100; do
    # --timeout 1800 at 10^6
    harness --data poster/timeline/data/$d --target 10 --timeout 900 --only \
        'dbarts/dbarts/0.9-8/*' 'dbarts/dbarts/0.9-11/*' 'dbarts/dbarts/0.9-23/*' \
        'xgboost/xgboost/0.32/*' 'xgboost/xgboost/0.40/*' 'xgboost/xgboost/0.47/*' \
        'xgboost/xgboost/0.60/*' 'othertrees/h2o/*' gbm/gbm/2.3.1/default \
        sklearn/sklearn-rf/1.9.0/exact
done
# from gbm to pgbrt
for d in n100000_p100 n1000000_p100; do
    # --timeout 1800 at 10^6, 3600 for bst, 7200 for weka-bagging 3.2;
    # weka-bagging 3.8.7 only at 10^5
    harness --data poster/timeline/data/$d --target 10 --timeout 900 --only \
        'weka/*' 'opencv/*' 'othertrees/jforests/*' 'rforest/randomjungle/*' \
        'gbm/bst/*'
done
# TMVA: at 10^6 over a longer difference, since each run spends a minute on
# its data before the first tree, and without the gradient boosting of ROOT
# 5.26, whose time grows like n^2
harness --data poster/timeline/data/n100000_p100 --target 10 --timeout 900 --only 'tmva/*'
harness --data poster/timeline/data/n1000000_p100 --target 60 --timeout 1800 --only \
    'tmva/tmva-bdt/*' 'tmva/tmva-rf/*' 'tmva/tmva-gbt/5.28.00/*' 'tmva/tmva-gbt/6.40.04/*'
# ipred, into the file that the figure does not read
uv run python poster/timeline/gen_data.py -n 10000
ipred() {
    caffeinate -is uv run python poster/timeline/harness.py --threads 6 \
        --out poster/timeline/results/m1pro-ipred.jsonl --target 10 "$@"
}
ipred --data poster/timeline/data/n10000_p100 --timeout 900 --only 'rforest/ipred/*'
ipred --data poster/timeline/data/n100000_p100 --timeout 3600 --only 'rforest/ipred/*'
# 2 hours are not enough for 2 trees
ipred --data poster/timeline/data/n1000000_p100 --timeout 7200 --only \
    rforest/ipred/0.9-16/nosurrogate
```

`'othertrees/h2o/*'` also takes h2o 3.6.0.2 and 3.8.1.1, which have an
environment but were only timed roughly, outside the harness: they are as fast
as the releases next to them.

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

The markers tell how a release used the processor: a triangle for one thread
on CPU, a circle for several (`parallel` in the catalog), a diamond for a
GPU. The legend names the machines, and the most threads a CPU config was
offered, from the result files.

The figure names the first and the last release of each frontier, and those
that lowered it 1.5 times or more by themselves (`LABEL_STEP` in `plot.py`),
always, in the least bad place it finds; the other releases on a frontier only
where a clean place is left, the larger steps first, so that a staircase of
small steps goes mostly unnamed. A name may go on any side of its marker, and
its place is clean if it stays inside the axes, covers no line, marker, other
name, legend or note, and leaves no doubt about which marker it names: its own
must be the nearest, every other frontier marker at least 1.5 times as far
plus 2 points (a marker level with the name, or straight above or below it,
counting as nearer), with no line or marker in between. A name that must be
placed and has no clean place next to its marker stands farther off, tied to
it by a thin line. Two releases go by the name of their package alone
(`label` in the catalog), since both are dated by their paper and timed in a
later copy of the code, the earliest that survives. mpibart has no version:
the "2013" of the catalog is the year of the paper. Random Jungle has one,
1.2.362, but it is not the release of the paper (see their notes).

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
