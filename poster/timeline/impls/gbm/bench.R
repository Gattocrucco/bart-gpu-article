# gbm / gbm3 / bst driver, see ../../README.md. One config: `default`.
#
# Settings of gbm and gbm3 (bst: see its branch below): Gaussian loss, `W`
# trees, shrinkage 0.1, no subsampling, every row used for training (no
# held-out fraction), no cross-validation, model data not kept. gbm's
# `interaction.depth` counts splits, so 63 splits = 64 leaves;
# there is no separate depth limit (trees grow best-first). The minimum node
# size stays at the package default (10). gbm and gbm3 split on the raw
# values, there are no histogram bins.

source(file.path(Sys.getenv("TL_COMMON"), "tl.R"))
args <- tl_args()
data <- tl_load(args$data)

SPLITS <- 63L  # 64 leaves

# TL_RLIB is the library holding the requested release, set by `run`
lib <- Sys.getenv("TL_RLIB")
lib <- if (nzchar(lib)) lib else NULL

if (args$impl == "gbm") {
    library(gbm, lib.loc = lib)
    version <- packageVersion("gbm", lib.loc = lib)
    colnames(data$X) <- colnames(data$Xtest) <- paste0("x", seq_len(data$p))

    if (version >= "1.1") {
        # gbm.fit (from 1.1) skips the formula machinery; later releases
        # deprecate train.fraction in favour of nTrain
        holdout <- if ("nTrain" %in% names(formals(gbm.fit)))
            list(nTrain = data$n) else list(train.fraction = 1)
        fit_s <- tl_time(
            fit <- do.call(gbm.fit, c(list(
                data$X, data$y, distribution = "gaussian",
                n.trees = args$work, interaction.depth = SPLITS,
                shrinkage = 0.1, bag.fraction = 1,
                keep.data = FALSE, verbose = FALSE
            ), holdout))
        )
    } else {
        # before 1.1 only the formula interface exists; spelled out because
        # 0.6 calls terms(formula) without the data, which rejects `.`
        df <- data.frame(y = data$y, data$X)
        formula <- as.formula(paste("y ~", paste(colnames(data$X), collapse = " + ")))
        fit_s <- tl_time(
            fit <- gbm(
                formula, data = df, distribution = "gaussian",
                n.trees = args$work, interaction.depth = SPLITS,
                shrinkage = 0.1, bag.fraction = 1, train.fraction = 1,
                keep.data = FALSE
            )
        )
    }
    pred <- predict(fit, newdata = data.frame(data$Xtest), n.trees = args$work)

} else if (args$impl == "gbm3") {
    library(gbm3, lib.loc = lib)
    version <- packageVersion("gbm3", lib.loc = lib)
    colnames(data$X) <- colnames(data$Xtest) <- paste0("x", seq_len(data$p))
    params <- training_params(
        num_trees = args$work, interaction_depth = SPLITS,
        min_num_obs_in_node = 10, shrinkage = 0.1, bag_fraction = 1,
        id = seq_len(data$n), num_train = data$n, num_features = data$p
    )
    # gbmt_fit fails on a matrix (it indexes a converted copy as 2-d)
    fit_s <- tl_time(
        fit <- gbmt_fit(
            as.data.frame(data$X), data$y, distribution = gbm_dist("Gaussian"),
            train_params = params, keep_gbm_data = FALSE, cv_folds = 1,
            par_details = gbmParallel(num_threads = args$threads),
            is_verbose = FALSE
        )
    )
    pred <- predict(fit, newdata = data.frame(data$Xtest), n.trees = args$work)

} else if (args$impl == "bst") {
    # L2 boosting with rpart trees, an R loop over rpart(). The library of
    # the release holds the rpart of its time: load it first, so that bst
    # gets that one. Gaussian family, W iterations, nu = 0.1, depth 6 (at
    # most 64 leaves). bst hard-wires the rest of the rpart.control of its
    # tree learner: cp = 0, xval = 0, maxsurrogate = 0, maxcompete = 0, and
    # minsplit and minbucket at rpart's defaults (20 and 7); control.tree
    # only passes maxdepth. Training loss evaluated at each iteration, not
    # optional. Single-threaded.
    library(rpart, lib.loc = lib)
    library(bst, lib.loc = lib)
    version <- packageVersion("bst", lib.loc = lib)
    rpart_version <- getNamespaceVersion("rpart")
    colnames(data$X) <- colnames(data$Xtest) <- paste0("x", seq_len(data$p))
    fit_s <- tl_time(
        fit <- bst(data$X, data$y, family = "gaussian",
                   ctrl = bst_control(mstop = args$work, nu = 0.1),
                   control.tree = list(maxdepth = 6L), learner = "tree")
    )
    pred <- predict(fit, newdata = data$Xtest)
    tl_report(fit_s, args$work, version, pred, data$ytest,
              rpart = as.character(rpart_version))
    quit(save = "no")

} else {
    stop("unknown impl ", args$impl)
}

tl_report(fit_s, args$work, version, pred, data$ytest)
