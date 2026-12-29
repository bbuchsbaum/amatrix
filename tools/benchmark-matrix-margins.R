#!/usr/bin/env Rscript
# Compare direct S4 calls on one matrix and on a stream of 32 distinct
# matrices. Give both packages the same loop, data, and number of calls.
# The --auto run permits a real device. Use a fresh process and Rscript -e
# 'source("tools/benchmark-matrix-margins.R")' --auto on Apple Silicon.
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")
auto <- "--auto" %in% commandArgs(trailingOnly = TRUE)
if (auto) amatrix_use_gpu(quiet = TRUE)
rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "7"))
stopifnot(rounds > 0L)
set.seed(322L)

measure <- function(n) {
  ordinary <- lapply(seq_len(32L), function(i) new("dgeMatrix", Dim = c(n, n), x = rnorm(n * n)))
  wrapped <- lapply(ordinary, adgeMatrix, mode = if (auto) "fast" else "exact")
  functions <- list(rowSums = rowSums, colSums = colSums, rowMeans = rowMeans, colMeans = colMeans)
  do.call(rbind, lapply(names(functions), function(op) {
    fun <- functions[[op]]
    for (j in seq_along(ordinary)) {
      stopifnot(isTRUE(all.equal(fun(ordinary[[j]]), fun(wrapped[[j]]),
                                 tolerance = if (auto) 1e-4 else 1e-10)))
    }
    # A batch always crosses input boundaries, including between iterations.
    do.call(rbind, lapply(c(1L, 2L, 8L, 32L, NA_integer_), function(count) {
      run <- if (is.na(count)) {
        function(x) fun(x)
      } else if (count == 1L) {
        function(batch) {
          for (x in batch) answer <- fun(x)
          answer
        }
      } else {
        function(batch) {
          for (x in batch) for (i in seq_len(count)) answer <- fun(x)
          answer
        }
      }
      a <- if (is.na(count)) ordinary[[1L]] else ordinary
      b <- if (is.na(count)) wrapped[[1L]] else wrapped
      calls <- if (is.na(count)) 1L else length(a) * count
      stopifnot(isTRUE(all.equal(run(a), run(b), tolerance = if (auto) 1e-4 else 1e-10)))
      do.call(rbind, lapply(seq_len(rounds), function(round) {
        first <- if (round %% 2L) a else b
        second <- if (round %% 2L) b else a
        timing <- bench::mark(run(first), run(second), iterations = max(3L, 512L %/% calls),
                              check = FALSE)
        us <- as.numeric(timing$median) * 1e6 / calls
        if (!(round %% 2L)) us <- rev(us)
        data.frame(n, op, preferred = wrapped[[1L]]@preferred_backend,
                   round, series = if (is.na(count)) "repeated" else as.character(count),
                   Matrix_us = us[1L], amatrix_us = us[2L], speedup = us[1L] / us[2L])
      }))
    }))
  }))
}
write.csv(do.call(rbind, lapply(c(1L, 4L, 16L, 32L), measure)), row.names = FALSE)
