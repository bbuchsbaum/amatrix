#!/usr/bin/env Rscript
# Compare one matrix with a stream of 32 distinct inputs. The default
# uses direct S4 calls. --keep-classes and --scoped retain the operators
# from one block, excluding setup. --sparse uses compressed columns.
# --single-pass builds a separate batch for each round and reduces each
# input once. Its timings exclude construction and include any GC.
# --na-rm puts one missing value in each input and passes na.rm = TRUE.
# Use Rscript -e 'source("tools/benchmark-matrix-margins.R")' --auto
# in a fresh process on Apple Silicon.
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")
args <- commandArgs(trailingOnly = TRUE)
auto <- "--auto" %in% args
sparse <- "--sparse" %in% args
drop_na <- "--na-rm" %in% args
single_pass <- "--single-pass" %in% args
keep <- "--keep-classes" %in% args
scoped <- "--scoped" %in% args
if (keep && scoped) stop("Choose one type of block")
device <- if (auto) amatrix_use_gpu(quiet = TRUE, precision = "fast") else "cpu"
if (identical(device, FALSE)) stop("No accelerator enabled")
rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "7"))
stopifnot(rounds > 0L)
set.seed(as.integer(Sys.getenv("AMATRIX_BENCH_SEED", "322")))

reference <- list(rowSums = rowSums, colSums = colSums, rowMeans = rowMeans, colMeans = colMeans)
candidate <- if (keep) {
  with_amatrix(keep_classes = TRUE, code = list(rowSums, colSums, rowMeans, colMeans))
} else if (scoped) {
  with_amatrix(wrap = TRUE, code = list(rowSums, colSums, rowMeans, colMeans))
} else reference
if (keep || scoped) stopifnot(!any(mapply(identical, reference, candidate)))

# Give both sides the same loop and number of calls. Choose the function
# before timing so neither side pays a per-call branch inside the loop.
runner <- function(fun, count) {
  force(fun)
  if (is.na(count)) {
    if (drop_na) function(x) fun(x, na.rm = TRUE) else function(x) fun(x)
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
}

batch_inputs <- function(n, size) {
  ordinary <- lapply(seq_len(size), function(i) {
    v <- rnorm(n * n)
    if (sparse) v[runif(n * n) < 0.75] <- 0
    if (drop_na) v[1L + (i - 1L) %% length(v)] <- NA_real_
    a <- new("dgeMatrix", Dim = c(n, n), x = v)
    if (sparse) as(a, "CsparseMatrix") else a
  })
  inputs <- if (keep) ordinary else lapply(ordinary, if (sparse) adgCMatrix else adgeMatrix,
                                           mode = if (auto) "fast" else "exact")
  list(ordinary = ordinary, inputs = inputs)
}

measure <- function(n) {
  control <- batch_inputs(n, 32L)
  ordinary <- control$ordinary
  inputs <- control$inputs
  preferred <- if (keep) device else inputs[[1L]]@preferred_backend
  scope <- if (keep) "matrix" else if (scoped) "scoped" else "s4"
  do.call(rbind, lapply(seq_along(reference), function(k) {
    op <- names(reference)[k]
    ref <- runner(reference[[k]], NA_integer_)
    alt <- runner(candidate[[k]], NA_integer_)
    for (j in seq_along(ordinary)) {
      expected <- ref(ordinary[[j]])
      actual <- alt(inputs[[j]])
      stopifnot(identical(class(actual), class(expected)),
                isTRUE(all.equal(expected, actual, tolerance = if (auto) 1e-4 else 1e-10)))
    }
    # A batch always crosses input boundaries, including between iterations.
    counts <- if (single_pass) 1L else c(1L, 2L, 8L, 32L, NA_integer_)
    do.call(rbind, lapply(counts, function(count) {
      a <- if (is.na(count)) ordinary[[1L]] else ordinary
      b <- if (is.na(count)) inputs[[1L]] else inputs
      calls <- if (single_pass) 257L else if (is.na(count)) 1L else length(a) * count
      series <- if (single_pass) "single-pass" else if (is.na(count)) "repeated" else as.character(count)
      native <- runner(reference[[k]], count)
      block <- runner(candidate[[k]], count)
      stopifnot(isTRUE(all.equal(native(a), block(b), tolerance = if (auto) 1e-4 else 1e-10)))
      do.call(rbind, lapply(seq_len(rounds), function(round) {
        if (single_pass) {
          # bench::mark also evaluates its expressions during preparation.
          # Time a single traversal with no preflight on the measured data.
          batch <- batch_inputs(n, calls)
          a <- batch$ordinary
          b <- batch$inputs
        }
        first <- if (round %% 2L) a else b
        second <- if (round %% 2L) b else a
        f <- if (round %% 2L) native else block
        g <- if (round %% 2L) block else native
        if (single_pass) {
          left <- bench::bench_time(x <- f(first))[["real"]]
          right <- bench::bench_time(y <- g(second))[["real"]]
          stopifnot(identical(class(x), class(y)),
                    isTRUE(all.equal(x, y, tolerance = if (auto) 1e-4 else 1e-10)))
          us <- c(left, right) * 1e6 / calls
        } else {
          timing <- bench::mark(f(first), g(second), iterations = max(3L, 512L %/% calls),
                                check = FALSE)
          us <- as.numeric(timing$median) * 1e6 / calls
        }
        if (!(round %% 2L)) us <- rev(us)
        data.frame(n, op, preferred, scope, storage = if (sparse) "sparse" else "dense",
                   na_rm = drop_na, round, series,
                   Matrix_us = us[1L], amatrix_us = us[2L], speedup = us[1L] / us[2L])
      }))
    }))
  }))
}
write.csv(do.call(rbind, lapply(c(1L, 4L, 16L, 32L), measure)), row.names = FALSE)
