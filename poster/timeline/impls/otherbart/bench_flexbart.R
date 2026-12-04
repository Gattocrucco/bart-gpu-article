# flexBART driver, see ../../README.md. One config: `default`.

source(file.path(Sys.getenv("TL_COMMON"), "tl.R"))
args <- tl_args()
data <- tl_load(args$data)

# TL_RLIB is the library holding the requested release, set by `run`
lib <- Sys.getenv("TL_RLIB")
library(flexBART, lib.loc = if (nzchar(lib)) lib else NULL)

train <- data.frame(Y = data$y, data$X)
test <- data.frame(data$Xtest)
names(test) <- names(train)[-1]

# 200 trees and one chain instead of the defaults 50 and 4. W iterations: one
# burn-in (the minimum allowed) and W - 1 kept. The test set is predicted
# during the MCMC (as dbarts does with x.test); no per-draw output is kept
# (save_samples, save_trees), only the posterior means.
stopifnot(args$work >= 2)
fit_s <- tl_time(
    fit <- flexBART(
        Y ~ bart(.), train_data = train, test_data = test,
        M_vec = 200, n.chains = 1, burn = 1, nd = args$work - 1,
        save_samples = FALSE, save_trees = FALSE, verbose = FALSE
    )
)

tl_report(fit_s, args$work, packageVersion("flexBART"), fit$yhat.test.mean, data$ytest)
