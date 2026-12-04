# randomForest / ranger driver, see ../../README.md. One config: `default`.
#
# Settings: `W` trees, mtry 33, node size 5 (nodes with at most 5 cases are
# not split), bootstrap sample of size n with replacement, no importance, no
# proximity. randomForest is single-threaded; ranger gets `--threads`.

source(file.path(Sys.getenv("TL_COMMON"), "tl.R"))
args <- tl_args()
data <- tl_load(args$data)

# TL_RLIB is the library holding the requested release, set by `run`
lib <- Sys.getenv("TL_RLIB")
lib <- if (nzchar(lib)) lib else NULL
colnames(data$X) <- colnames(data$Xtest) <- paste0("x", seq_len(data$p))

if (args$impl == "randomForest") {
    library(randomForest, lib.loc = lib)
    version <- packageVersion("randomForest", lib.loc = lib)
    if (version >= "4.0") {
        fit_s <- tl_time(
            fit <- randomForest(
                data$X, data$y, ntree = args$work, mtry = 33L, nodesize = 5L,
                replace = TRUE, sampsize = data$n,
                importance = FALSE, proximity = FALSE, keep.forest = TRUE
            )
        )
    } else {
        # 3.x: sampling with replacement of n cases is hard-wired; the
        # forest is always kept
        fit_s <- tl_time(
            fit <- randomForest(
                data$X, data$y, ntree = args$work, mtry = 33L, nodesize = 5L,
                importance = FALSE, proximity = FALSE
            )
        )
    }
    pred <- predict(fit, data$Xtest)

} else if (args$impl == "ranger") {
    library(ranger, lib.loc = lib)
    version <- packageVersion("ranger", lib.loc = lib)
    fit_s <- tl_time(
        fit <- ranger(
            x = data$X, y = data$y, num.trees = args$work, mtry = 33L,
            min.node.size = 5L, replace = TRUE, sample.fraction = 1,
            importance = "none", write.forest = TRUE, oob.error = FALSE,
            num.threads = args$threads, verbose = FALSE
        )
    )
    pred <- predict(fit, data$Xtest, num.threads = args$threads)$predictions

} else {
    stop("unknown impl ", args$impl)
}

tl_report(fit_s, args$work, version, pred, data$ytest)
