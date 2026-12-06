# dbarts driver, see ../../README.md. Configs: `default` (one thread) and
# `threads` (one chain on --threads threads, for releases with `nthread`).
#
# W = --work MCMC iterations: W %/% 2 burn-in, the rest kept. The test-set
# prediction is the mean over the kept draws; training-set draws and trees are
# not stored.

source(file.path(Sys.getenv("TL_COMMON"), "tl.R"))
args <- tl_args()
data <- tl_load(args$data)

# `run` puts the library of the requested release first in R_LIBS
library(dbarts)

nskip <- args$work %/% 2L
ndpost <- args$work - nskip
X <- data$X; y <- data$y; Xtest <- data$Xtest

# Called directly, not through do.call: 0.8-x inspects the function name in
# match.call(). 0.8-3 has no `nchain` and `nthread`: it always runs one chain
# on one thread. The later 0.8-x have `nthread` but still one chain.
# config `threads`: the threads dbarts can use within its single chain
nthread <- if (identical(args$config, "threads")) args$threads else 1L
if ("nchain" %in% names(formals(bart))) {
    fit_s <- tl_time(fit <- bart(
        X, y, Xtest, ntree = 200L, numcut = 255L, nskip = nskip, ndpost = ndpost,
        keeptrainfits = FALSE, verbose = FALSE, nchain = 1L, nthread = nthread
    ))
} else if ("nthread" %in% names(formals(bart))) {
    fit_s <- tl_time(fit <- bart(
        X, y, Xtest, ntree = 200L, numcut = 255L, nskip = nskip, ndpost = ndpost,
        keeptrainfits = FALSE, verbose = FALSE, nthread = nthread
    ))
} else {
    fit_s <- tl_time(fit <- bart(
        X, y, Xtest, ntree = 200L, numcut = 255L, nskip = nskip, ndpost = ndpost,
        keeptrainfits = FALSE, verbose = FALSE
    ))
}

tl_report(fit_s, args$work, getNamespaceVersion("dbarts"), fit$yhat.test.mean, data$ytest)
