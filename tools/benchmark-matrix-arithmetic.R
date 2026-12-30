# Compare one- and two-worker caps on mid-sized dense arrays. Smaller
# inputs and single-threaded builds may use one worker under both caps.
# Rscript --vanilla tools/benchmark-matrix-arithmetic.R
# --division records individual scalar / matrix calls and whether the
# result reused an existing buffer. Set AMATRIX_BENCH_SEED for a new run.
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

division_runs <- function(n, rounds) {
  a <- new("dgeMatrix", Dim = c(n, n), x = rnorm(n * n))
  x <- adgeMatrix(a, mode = "exact")
  ref <- function() 3 / a
  candidate <- function() 3 / x
  old <- options(amatrix.cpu_threads = 1L)
  on.exit(options(old))
  expected <- ref()@x
  for (k in c(1L, 2L, 4L)) {
    options(amatrix.cpu_threads = k)
    stopifnot(identical(candidate()@x, expected))
  }
  # Measure the actual reuse counter outside each timed call. A cap is
  # an upper bound. Zero denotes the Matrix reference in this file only.
  stats <- amatrix:::.amatrix_workspace_stats
  caps <- sample(rep(c(0L, 1L, 2L, 4L), each = rounds))
  reused <- logical(length(caps))
  us <- numeric(length(caps))
  invisible(gc())
  for (i in seq_along(caps)) {
    options(amatrix.cpu_threads = max(1L, caps[i]))
    f <- if (caps[i]) candidate else ref
    before <- stats()$reuses
    us[i] <- 1e6 * bench::bench_time(f())[["real"]]
    reused[i] <- stats()$reuses > before
  }
  stopifnot(!any(reused[caps == 0L]))
  data.frame(n, request = seq_along(caps), cap = caps, reused, us)
}

division <- "--division" %in% commandArgs(trailingOnly = TRUE)
set.seed(as.integer(Sys.getenv("AMATRIX_BENCH_SEED", "447")))
rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", if (division) "240" else "12"))
stopifnot(rounds > 0L)
results <- if (division) {
  sizes <- c(384L, 448L, 512L, 513L, 608L, 640L, 768L, 896L, 1024L)
  lapply(sample(sizes), division_runs, rounds = rounds)
} else lapply(c(256L, 512L, 513L, 768L), arithmetic_runs, rounds = rounds)
write.csv(do.call(rbind, results), row.names = FALSE)
