# Shared helpers for the R benchmark drivers. Base R only, so that it works
# with any R version and inside the library of any old release.

# Parse the `--key value` command line every driver receives from `run`.
tl_args <- function() {
    a <- commandArgs(trailingOnly = TRUE)
    out <- list(impl = "", version = "", config = "", threads = "1")
    i <- 1
    while (i < length(a)) {
        out[[sub("^--", "", a[i])]] <- a[i + 1]
        i <- i + 2
    }
    out$work <- as.integer(out$work)
    out$threads <- as.integer(out$threads)
    out
}

# Return list(X, y, Xtest, ytest, n, p, ntest), X as an n-by-p double matrix.
tl_load <- function(dir) {
    d <- scan(file.path(dir, "dims.txt"), quiet = TRUE)
    n <- d[1]; p <- d[2]; ntest <- d[3]
    read <- function(name, nr, nc) {
        v <- readBin(file.path(dir, name), what = "double", n = nr * nc,
                     size = 8, endian = "little")
        stopifnot(length(v) == nr * nc)
        if (nc > 1) dim(v) <- c(nr, nc)  # the files are column-major
        v
    }
    list(X = read("X.f64", n, p), y = read("y.f64", n, 1),
         Xtest = read("Xtest.f64", ntest, p), ytest = read("ytest.f64", ntest, 1),
         n = n, p = p, ntest = ntest)
}

# Wall-clock seconds taken by evaluating `expr`.
tl_time <- function(expr) {
    t0 <- proc.time()[["elapsed"]]
    force(expr)
    proc.time()[["elapsed"]] - t0
}

# Print the result line. Must be the last thing the driver prints. Extra named
# arguments are added as fields.
tl_report <- function(fit_s, work, version, pred_test = NULL, ytest = NULL, ...) {
    fields <- list(fit_s = fit_s, work = work, version = as.character(version),
                   rmse_test = NA_real_, ...)
    if (!is.null(pred_test))
        fields$rmse_test <- sqrt(mean((as.numeric(pred_test) - ytest)^2))
    enc <- function(v) {
        if (is.character(v))
            paste0('"', gsub('(["\\\\])', "\\\\\\1", v), '"')
        else if (is.na(v) || !is.finite(v))
            "null"
        else if (is.logical(v))
            tolower(as.character(v))
        else
            format(v, digits = 15, scientific = FALSE)
    }
    body <- paste0('"', names(fields), '": ', vapply(fields, enc, ""), collapse = ", ")
    cat("\n{", body, "}\n", sep = "")
}
