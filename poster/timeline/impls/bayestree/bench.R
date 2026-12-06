# BayesTree driver, see ../../README.md. One config: `default`.
#
# W = --work MCMC iterations, about half burn-in. The test-set prediction is
# the mean over the kept draws.
#
# bart() allocates n doubles per stored draw for the training fits even with
# keeptrainfits = FALSE, and stores burn-in draws too. To keep that memory
# bounded, store only every `keepevery`-th draw, with `keepevery` the largest
# divisor of W that still leaves min(W, 20) stored draws: bart() always runs
# keepevery * (floor(nskip / keepevery) + floor(ndpost / keepevery))
# iterations, so W must be a multiple of keepevery to run exactly W.
# Every iteration computes the test-set fits anyway, whether stored or not.

source(file.path(Sys.getenv("TL_COMMON"), "tl.R"))
args <- tl_args()
data <- tl_load(args$data)

# `run` puts the library of the requested release first in R_LIBS
library(BayesTree)

W <- args$work
min_draws <- min(W, 20L)
divisors <- seq_len(W)[W %% seq_len(W) == 0L]
keepevery <- max(divisors[W %/% divisors >= min_draws])
nctot <- W %/% keepevery
ncskip <- nctot %/% 2L
# bart() needs at least 2 kept draws to build its matrix of test draws
if (nctot - ncskip < 2L) ncskip <- 0L
nskip <- ncskip * keepevery
ndpost <- (nctot - ncskip) * keepevery
stopifnot(nskip + ndpost == W)

bart_args <- list(
    data$X, data$y, data$Xtest,
    ntree = 200L, numcut = 255L,
    nskip = nskip, ndpost = ndpost, keepevery = keepevery,
    keeptrainfits = FALSE, printevery = W + 1L
)
# 0.1-0 has no `verbose` and prints a fixed summary before and after the loop
if ("verbose" %in% names(formals(bart))) bart_args$verbose <- FALSE

fit_s <- tl_time(fit <- do.call(bart, bart_args))

tl_report(fit_s, W, getNamespaceVersion("BayesTree"), fit$yhat.test.mean, data$ytest,
          keepevery = keepevery)
