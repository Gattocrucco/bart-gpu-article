# bartMachine driver, see ../../README.md. Configs:
#   default   the package defaults, including mem_cache_for_speed = TRUE
#   nocache   mem_cache_for_speed = FALSE. The cache keeps, per tree node, the
#             predictors and split values valid there: about 40 KB of Java heap
#             per training row with 200 trees, against about 10 KB without
#             (measured at n = 10^5), so only `nocache` can be expected to fit
#             n = 10^6 in the 20 GB heap.
#
# W = --work MCMC iterations: W %/% 2 burn-in, the rest kept. The test-set
# prediction is the mean over the kept draws. One core (the package default),
# and no in-sample prediction (run_in_sample = FALSE: it would predict every
# kept draw on the training set). bartMachine has no cutpoint setting: it
# splits on the values of the predictor in the node.

source(file.path(Sys.getenv("TL_COMMON"), "tl.R"))
args <- tl_args()
data <- tl_load(args$data)

# The JVM reads its options only when it starts. 1.4 and later start it when
# the package is loaded, with the options in java.parameters; the package asks
# for exactly these three. 1.0 starts it in init_java_for_bart_machine_with_mem_in_mb(),
# which build_bart_machine() would otherwise call with 1500 MB.
# Heap limit: 20 GB, except where `run` sets TL_JAVA_HEAP_GB (macOS, 16 GB of
# RAM: the JVM grows the heap towards its limit before collecting hard, and a
# limit above the RAM sends it into compressed memory and swap).
heap_gb <- as.integer(Sys.getenv("TL_JAVA_HEAP_GB", "20"))
options(java.parameters = c(sprintf("-Xmx%dg", heap_gb),
                            "--add-modules=jdk.incubator.vector", "-XX:+UseZGC"))
# `run` puts the library of the requested release first in R_LIBS
suppressPackageStartupMessages(library(bartMachine))
if (exists("init_java_for_bart_machine_with_mem_in_mb"))
    init_java_for_bart_machine_with_mem_in_mb(heap_gb * 1024)
if ("verbose" %in% names(formals(set_bart_machine_num_cores))) {
    set_bart_machine_num_cores(1L, verbose = FALSE)
} else {
    set_bart_machine_num_cores(1L)
}

stopifnot(args$config %in% c("default", "nocache"))
W <- args$work
nskip <- W %/% 2L
# impute_missingness_with_x_j_bar_for_lm = FALSE: the data have no missing
# values, so this changes nothing but skips mean-imputing a copy of X for the
# lm() that estimates sigma, which 1.0 does with an R loop over all n * p
# elements (8 s at n = 10^4, so a quarter of an hour at n = 10^6).
fit_s <- tl_time({
    X <- as.data.frame(data$X)
    fit <- build_bart_machine(
        X, data$y,
        num_trees = 200L, num_burn_in = nskip, num_iterations_after_burn_in = W - nskip,
        run_in_sample = FALSE, impute_missingness_with_x_j_bar_for_lm = FALSE,
        mem_cache_for_speed = args$config != "nocache", verbose = FALSE
    )
})

pred <- predict(fit, as.data.frame(data$Xtest))
tl_report(fit_s, W, getNamespaceVersion("bartMachine"), pred, data$ytest,
          jvm_heap_gb = rJava::.jcall(rJava::.jnew("java/lang/Runtime"), "J", "maxMemory") / 2^30)
