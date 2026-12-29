# Compare one- and two-worker caps on mid-sized dense arrays. Smaller
# inputs and single-threaded builds may use one worker under both caps.
# Rscript --vanilla tools/benchmark-matrix-arithmetic.R
options(amatrix.optional_backends = FALSE)
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")

arithmetic_runs <- function(n, rounds) {
  a <- new("dgeMatrix", Dim = c(n, n), x = rnorm(n * n))
  b <- new("dgeMatrix", Dim = c(n, n), x = rnorm(n * n))
  cases <- function(x, y) list(scale = function() x * 2, add = function() x + y,
                               divide = function() 3 / x)
  ref <- cases(a, b)
  wrapped <- cases(adgeMatrix(a, mode = "exact"), adgeMatrix(b, mode = "exact"))
  old <- options(amatrix.cpu_threads = 1L)
  on.exit(options(old))
  do.call(rbind, lapply(names(ref), function(op) {
    f <- ref[[op]]
    g <- wrapped[[op]]
    for (k in 1:2) {
      options(amatrix.cpu_threads = k)
      stopifnot(identical(f()@x, g()@x))
    }
    # Set the cap outside each timed batch. Rotate the starting point,
    # including Matrix, so reuse and allocation order vary across rounds.
    elapsed <- matrix(NA_real_, rounds, 3L)
    for (i in seq_len(rounds)) {
      for (j in sample.int(3L)) {
        options(amatrix.cpu_threads = max(1L, j - 1L))
        run <- if (j == 1L) f else g
        tm <- bench::mark(run(), iterations = 12L, memory = FALSE, check = FALSE)
        elapsed[i, j] <- 1e6 * as.numeric(tm$median)
      }
    }
    data.frame(n, op, Matrix_us = median(elapsed[, 1L]),
               cap1_us = median(elapsed[, 2L]), cap2_us = median(elapsed[, 3L]),
               speedup = median(elapsed[, 1L] / elapsed[, 3L]),
               vs_one = median(elapsed[, 2L] / elapsed[, 3L]), rounds)
  }))
}

set.seed(447)
rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "12"))
stopifnot(rounds > 0L)
results <- lapply(c(256L, 512L, 513L, 768L), arithmetic_runs, rounds = rounds)
write.csv(do.call(rbind, results), row.names = FALSE)
