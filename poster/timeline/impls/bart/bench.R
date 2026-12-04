# Driver for BART (CRAN) and BART3 (github.com/rsparapa/bnptools), see
# ../../README.md. One config: `default`, the single-chain continuous-outcome
# sampler wbart() (not the fork-based multi-chain mc.wbart()).
#
# W = --work MCMC iterations: W %/% 2 burn-in, the rest kept. The test-set
# prediction is the mean over the kept draws; training-set draws and trees are
# not stored.

source(file.path(Sys.getenv("TL_COMMON"), "tl.R"))
args <- tl_args()
data <- tl_load(args$data)

# `run` puts the library of the requested release first in R_LIBS
library(args$impl, character.only = TRUE)

W <- args$work
nskip <- W %/% 2L
fit_s <- tl_time(
    fit <- wbart(
        data$X, data$y, data$Xtest,
        ntree = 200L, numcut = 255L,
        nskip = nskip, ndpost = W - nskip,
        nkeeptrain = 0L, nkeeptreedraws = 0L,
        printevery = W + 1L
    )
)

tl_report(fit_s, W, getNamespaceVersion(args$impl), fit$yhat.test.mean, data$ytest)
