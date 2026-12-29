#!/usr/bin/env Rscript
# Compare direct S4 calls on one matrix and on a stream of 32 distinct
# matrices. Give both packages the same loop, data, and number of calls.
# --sparse uses compressed column storage. --na-rm places one missing
# entry in each input and times the explicit na.rm = TRUE call.
# The --auto run permits a real device. Use a fresh process and Rscript -e
# 'source("tools/benchmark-matrix-margins.R")' --auto on Apple Silicon.
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")
args <- commandArgs(trailingOnly = TRUE)
auto <- "--auto" %in% args
sparse <- "--sparse" %in% args
drop_na <- "--na-rm" %in% args
if (auto) amatrix_use_gpu(quiet = TRUE)
rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "7"))
stopifnot(rounds > 0L)
set.seed(322L)

measure <- function(n) {
  ordinary <- lapply(seq_len(32L), function(i) {
    v <- rnorm(n * n)
    if (sparse) v[runif(n * n) < 0.75] <- 0
    if (drop_na) v[1L + (i - 1L) %% length(v)] <- NA_real_
    a <- new("dgeMatrix", Dim = c(n, n), x = v)
    if (sparse) as(a, "CsparseMatrix") else a
  })
  wrapped <- lapply(ordinary, if (sparse) adgCMatrix else adgeMatrix,
                    mode = if (auto) "fast" else "exact")
  functions <- list(rowSums = rowSums, colSums = colSums, rowMeans = rowMeans, colMeans = colMeans)
  do.call(rbind, lapply(names(functions), function(op) {
    fun <- functions[[op]]
    # Create the measured function once. Neither side pays a per-call
    # branch to select the case, even inside the changing-input loop.
    one <- if (drop_na) function(x) fun(x, na.rm = TRUE) else function(x) fun(x)
    for (j in seq_along(ordinary)) {
      stopifnot(isTRUE(all.equal(one(ordinary[[j]]), one(wrapped[[j]]),
                                 tolerance = if (auto) 1e-4 else 1e-10)))
    }
    # A batch always crosses input boundaries, including between iterations.
    do.call(rbind, lapply(c(1L, 2L, 8L, 32L, NA_integer_), function(count) {
      run <- if (is.na(count)) {
        one
      } else if (count == 1L) {
        if (drop_na) function(batch) {
          for (x in batch) answer <- fun(x, na.rm = TRUE)
          answer
        } else function(batch) {
          for (x in batch) answer <- fun(x)
          answer
        }
      } else {
        if (drop_na) function(batch) {
          for (x in batch) for (i in seq_len(count)) answer <- fun(x, na.rm = TRUE)
          answer
        } else function(batch) {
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
                   storage = if (sparse) "sparse" else "dense", na_rm = drop_na,
                   round, series = if (is.na(count)) "repeated" else as.character(count),
                   Matrix_us = us[1L], amatrix_us = us[2L], speedup = us[1L] / us[2L])
      }))
    }))
  }))
}
write.csv(do.call(rbind, lapply(c(1L, 4L, 16L, 32L), measure)), row.names = FALSE)
