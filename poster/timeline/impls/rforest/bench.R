# randomForest / ranger / ipred driver, see ../../README.md. One config,
# `default`, except for ipred (`bagging` and `nosurrogate`, see below).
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

} else if (args$impl == "ipred") {
    # bagging of rpart regression trees. The library of the release holds
    # the rpart of its time: load it first, so that ipred gets that one.
    # Config `bagging`: W trees on bootstrap samples of size n, fully grown
    # as randomForest grows them (nodes with 5 cases or fewer are not split,
    # no complexity threshold, rpart's maximum depth), no cross-validation,
    # surrogate and competitor splits at rpart's defaults (5 and 4); every
    # split looks at all 100 features. Config `nosurrogate`: the same
    # without surrogate and competitor splits. No out-of-bag error.
    # Single-threaded.
    library(rpart, lib.loc = lib)
    library(ipred, lib.loc = lib)
    version <- packageVersion("ipred", lib.loc = lib)
    rpart_version <- getNamespaceVersion("rpart")
    split_args <- if (args$config == "nosurrogate")
        list(maxsurrogate = 0L, maxcompete = 0L) else list()
    control <- do.call(rpart.control, c(list(
        minsplit = 6L, minbucket = 1L, cp = 0, xval = 0L, maxdepth = 30L
    ), split_args))
    X <- as.data.frame(data$X)
    Xtest <- as.data.frame(data$Xtest)
    if (version >= "0.5") {
        # ipredbagg.numeric grows one extra tree on the whole sample first
        # (irpart), a fixed cost
        fit_s <- tl_time(
            fit <- ipredbagg(data$y, X, nbagg = args$work, control = control,
                             coob = FALSE, ns = data$n, keepX = FALSE)
        )
    } else {
        # 0.4-0: bootstrap of size n with replacement is hard-wired
        fit_s <- tl_time(
            fit <- bagging(data$y, X, nbagg = args$work, coob = FALSE,
                           control = control)
        )
    }
    pred <- predict(fit, Xtest)
    tl_report(fit_s, args$work, version, pred, data$ytest,
              rpart = as.character(rpart_version))
    quit(save = "no")

} else {
    stop("unknown impl ", args$impl)
}

tl_report(fit_s, args$work, version, pred, data$ytest)
