# Random Jungle driver (the `rjungle` command-line program), see
# ../../README.md. One config: `default`.
#
# rjungle reads a text file, so the driver writes the training set to one
# (space-delimited, header row, `y` first, 9 significant digits: the values of
# the datasets are float32 numbers, which 9 digits tell apart, so the order of
# the values and hence the trees are those of the binary files) and runs
#
#   rjungle -f train.dat -D y -y 3 -t W -m 33 -l 6 -U T -w 2 -o fit
#
# -y 3: regression trees (CART, numeric y and x); -m 33: mtry; -l 6: a node
# with fewer than 6 distinct cases of the bootstrap sample is not split (nodes
# with 5 or fewer are leaves); -U: threads; -w 2: save the forest as XML. The
# bootstrap (n draws with replacement), the seed (-z 1), the memory mode (-M 0,
# double precision), the intrinsic importance and the out-of-bag accuracy are
# the program's defaults and cannot be switched off.
#
# fit_s is the wall time of writing the text file plus the whole rjungle run
# (reading the file, growing, out-of-bag accuracy, writing the XML forest):
# the harness subtracts what does not grow with W. write_s and rjungle_s are
# its two parts.
#
# Test predictions: rjungle -P takes the most frequent tree output, a class
# vote, for regression forests too, so the driver reads the saved XML forest
# and averages the trees itself, walking them as CmplFct::classifyT2 does
# (x[var] <= value goes to the first branch). The XML stores split values
# with 6 significant digits, as rjungle -P uses them.

source(file.path(Sys.getenv("TL_COMMON"), "tl.R"))
args <- tl_args()
data <- tl_load(args$data)

env <- Sys.getenv("TL_ENV")
rjungle <- if (nzchar(env)) file.path(env, "bin", "rjungle") else Sys.which("rjungle")

# the version compiled into the binary (config.h of the release)
out <- system2(rjungle, "--version", stdout = TRUE)
version <- sub(".*version: *", "", grep("version:", out, value = TRUE)[1])

# inside R's session directory, which R removes when it exits
tmp <- tempfile("rjungle-")
dir.create(tmp)

# write y and X as text, in blocks of rows to bound the memory of the strings
write_text <- function(path, X, y) {
    con <- file(path, "w")
    on.exit(close(con))
    writeLines(paste(c("y", paste0("x", seq_len(ncol(X)))), collapse = " "), con)
    block <- 10000L
    for (start in seq(1L, nrow(X), by = block)) {
        rows <- start:min(start + block - 1L, nrow(X))
        m <- matrix(sprintf("%.9g", cbind(y[rows], X[rows, , drop = FALSE])), length(rows))
        writeLines(do.call(paste, c(as.data.frame(m, stringsAsFactors = FALSE), sep = " ")), con)
    }
}

train <- file.path(tmp, "train.dat")
prefix <- file.path(tmp, "fit")
t0 <- proc.time()[["elapsed"]]
write_text(train, data$X, data$y)
write_s <- proc.time()[["elapsed"]] - t0
# R's copy of the training set is not needed any more: free it for rjungle
# (not timed)
data$X <- NULL
invisible(gc())
t1 <- proc.time()[["elapsed"]]
status <- system2(rjungle, c(
    "-f", train, "-D", "y", "-y", "3", "-t", args$work, "-m", "33", "-l", "6",
    "-U", args$threads, "-w", "2", "-o", prefix
), stdout = FALSE)
t2 <- proc.time()[["elapsed"]]
if (status != 0) stop("rjungle exited with status ", status)
rjungle_s <- t2 - t1
cat(readLines(paste0(prefix, ".verbose")), sep = "\n", file = stderr())
unlink(train)

# parse the trees of the XML forest: per tree the vectors varID, values and
# branches (pairs of child indices, (0,0) for a leaf), 0-based
numbers <- function(s) as.numeric(strsplit(gsub("[()]", " ", s), "[ ,]+")[[1]][-1])
field <- function(line, name) {
    m <- regmatches(line, regexpr(sprintf('<variable name="%s">[^<]*</variable>', name), line))
    numbers(sub(".*>([^<]*)<.*", "\\1", m))
}
predict_forest <- function(path, Xtest) {
    lines <- readLines(path)
    trees <- grep('<variable name="varID">', lines, value = TRUE)
    pred <- numeric(nrow(Xtest))
    # the sample of classifyT2 is the data row, column 0 being y
    Z <- cbind(NA_real_, Xtest)
    for (line in trees) {
        var <- field(line, "varID")
        value <- field(line, "values")
        br <- matrix(field(line, "branches"), nrow = 2)
        stopifnot(length(var) == length(value), ncol(br) == length(var))
        at <- rep(1L, nrow(Xtest))  # 1-based node index of each test row
        repeat {
            inner <- br[1, at] != 0
            if (!any(inner)) break
            i <- which(inner)
            node <- at[i]
            left <- Z[cbind(i, var[node] + 1)] <= value[node]
            at[i] <- ifelse(left, br[1, node], br[2, node]) + 1L
        }
        pred <- pred + value[at]
    }
    pred / length(trees)
}

pred <- predict_forest(paste0(prefix, ".jungle.xml"), data$Xtest)
unlink(tmp, recursive = TRUE)
tl_report(write_s + rjungle_s, args$work, version, pred, data$ytest,
          write_s = write_s, rjungle_s = rjungle_s)
