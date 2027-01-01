#!/usr/bin/env Rscript
# Time direct S4 calls on an already constructed dense matrix. The two
# sides use the same generic and alternate order. Include GC in each batch.
# --single-pass visits 257 new inputs once per round. No measured input
# is used for warm-up, even by a different operation.
# On Apple Silicon use Rscript -e 'source("tools/benchmark-matrix-scalars.R")' --auto
args <- commandArgs(trailingOnly = TRUE)
auto <- "--auto" %in% args
single_pass <- "--single-pass" %in% args
if (!auto) options(amatrix.optional_backends = FALSE)
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")
if (packageVersion("Matrix") < "1.6-5")
  stop("This timing grid requires Matrix 1.6-5 or later for the dense coercion methods")
enabled <- if (auto) amatrix_use_gpu(quiet = TRUE, precision = "fast") else "cpu"
if (identical(enabled, FALSE)) stop("No accelerator enabled")
rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "7"))
stopifnot(rounds > 0L)
set.seed(as.integer(Sys.getenv("AMATRIX_BENCH_SEED", "89257")))

reductions <- list(sum = sum, prod = prod, min = min, max = max, range = range, mean = mean)
ops <- c(reductions, list(anyNA = anyNA, nnzero = Matrix::nnzero, is.na = is.na, is.nan = is.nan,
                          is.finite = is.finite, is.infinite = is.infinite, as.integer = as.integer,
                          as.logical = as.logical, rep = function(x) rep(x, 2L)))
time_batch <- function(f, x, calls) {
  force(x)
  elapsed <- bench::bench_time(for (i in seq_len(calls)) value <- f(x))[["real"]]
  as.numeric(elapsed) * 1e6 / calls
}
time_once <- function(f, batch) {
  force(batch)
  elapsed <- bench::bench_time(for (x in batch) value <- f(x))[["real"]]
  list(us = as.numeric(elapsed) * 1e6 / length(batch), value = value)
}
omit_missing <- function(f) {
  force(f)
  function(x) f(x, na.rm = TRUE)
}
make_input <- function(n, omit) {
  v <- runif(n * n, 0.95, 1.05)
  if (omit) {
    v[seq.int(1L, length(v), by = 11L)] <- NA_real_
  } else {
    v[1L] <- -0.75
  }
  new("dgeMatrix", Dim = c(n, n), x = v)
}
measure <- function(n, omit) {
  group <- ops
  if (omit) {
    group <- lapply(reductions, omit_missing)
    names(group) <- paste0(names(group), ".na.rm")
  }
  mode <- if (auto) "fast" else "exact"
  h <- make_input(n, omit)
  x <- adgeMatrix(h, mode = mode)
  do.call(rbind, lapply(names(group), function(op) {
    f <- group[[op]]
    for (i in 1:3) stopifnot(identical(f(x), f(h)))
    calls <- if (single_pass) 257L else if (startsWith(op, "is.")) 48L else 512L
    do.call(rbind, lapply(seq_len(rounds), function(round) {
      if (single_pass) {
        ordinary <- lapply(seq_len(calls), function(i) make_input(n, omit))
        wrapped_batch <- lapply(ordinary, adgeMatrix, mode = mode)
        a <- time_once(f, if (round %% 2L) ordinary else wrapped_batch)
        b <- time_once(f, if (round %% 2L) wrapped_batch else ordinary)
        stopifnot(identical(a$value, b$value))
        native <- if (round %% 2L) a$us else b$us
        wrapped <- if (round %% 2L) b$us else a$us
      } else if (round %% 2L) {
        native <- time_batch(f, h, calls)
        wrapped <- time_batch(f, x, calls)
      } else {
        wrapped <- time_batch(f, x, calls)
        native <- time_batch(f, h, calls)
      }
      data.frame(n, op, enabled, round, calls,
                 series = if (single_pass) "single-pass" else "repeated",
                 Matrix_us = native, amatrix_us = wrapped,
                 speedup = native / wrapped)
    }))
  }))
}
write.csv(do.call(rbind, lapply(c(2L, 4L, 16L, 32L, 64L), function(n) {
  rbind(measure(n, FALSE), measure(n, TRUE))
})), row.names = FALSE)
