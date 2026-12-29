# Rscript --vanilla tools/benchmark-matrix-mixed.R [--edges]
# Time complete public CPU products of one prewrapped CSC and one dense
# operand. Argument order, operation and panel boundaries vary independently.
# Use AMATRIX_BENCH_SEED and AMATRIX_BENCH_ROUNDS for independent runs.
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")

measure_mixed <- function(n, k, width, nnz, side, op, rounds) {
  s <- Matrix::rsparsematrix(n, k, nnz = nnz)
  shape <- switch(op, crossprod = c(n, width), tcrossprod = c(width, k),
                  if (side == "left") c(k, width) else c(width, n))
  h <- new("dgeMatrix", Dim = shape, x = rnorm(prod(shape)))
  make_pair <- function(a, b) {
    switch(op, matmul = function() a %*% b,
           crossprod = function() crossprod(a, b),
           tcrossprod = function() tcrossprod(a, b))
  }
  x <- adgCMatrix(s, mode = "exact")
  y <- adgeMatrix(h, mode = "exact")
  reference <- if (side == "left") make_pair(s, h) else make_pair(h, s)
  candidate <- if (side == "left") make_pair(x, y) else make_pair(y, x)
  ref <- reference()
  ans <- candidate()
  stopifnot(is(ans, "adgeMatrix"), validObject(ans),
            identical(ans@Dim, ref@Dim), identical(ans@Dimnames, ref@Dimnames))
  err <- max(abs(ans@x - ref@x))
  stopifnot(is.finite(err), err <= 1e-10)
  batch <- if (n <= 32L) 100L else if (n <= 512L) 4L else 1L
  elapsed <- function(f) {
    t <- bench::bench_time(for (i in seq_len(batch)) f())
    unname(t[["real"]]) * 1e6 / batch
  }
  a <- b <- numeric(rounds)
  invisible(gc())
  for (i in seq_len(rounds)) {
    if (i %% 2L) a[i] <- elapsed(reference)
    b[i] <- elapsed(candidate)
    if (!(i %% 2L)) a[i] <- elapsed(reference)
  }
  data.frame(n, k, width, nnz, side, op, Matrix_us = median(a), amatrix_us = median(b),
             speedup = median(a / b), wins = sum(b < a), rounds, max_error = err)
}

benchmark_mixed <- function(edges = FALSE) {
  seed <- as.integer(Sys.getenv("AMATRIX_BENCH_SEED", "251219"))
  rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", if (edges) "19" else "11"))
  stopifnot(is.finite(rounds), rounds >= 1L)
  message(R.version.string, " / ", R.version$platform, " / Matrix ",
          packageDescription("Matrix")$Version, " / seed ", seed, " / rounds ", rounds)
  set.seed(seed)
  widths <- if (edges) c(1:17, 23L, 31L, 33L, 65L) else
    c(1L, 7L, 16L, 32L, 64L, 128L, 256L, 512L)
  sizes <- if (edges) 2048L else c(2L, 8L, 32L, 512L, 2048L)
  results <- list()
  for (n in sizes) {
    k <- if (n == 2048L) 3072L else n
    nnz <- if (n == 2048L) 333333L else max(2L, as.integer(n * n * 0.04))
    for (side in c("left", "right")) {
      for (op in c("matmul", "crossprod", "tcrossprod")) {
        for (width in if (n == 2048L) widths else n) {
          results[[length(results) + 1L]] <- measure_mixed(n, k, width, nnz, side, op, rounds)
        }
      }
    }
  }
  d <- do.call(rbind, results)
  message(sprintf("Faster in %d/%d cases. Median %.3fx, minimum %.3fx.",
                  sum(d$speedup > 1), nrow(d), median(d$speedup), min(d$speedup)))
  write.csv(d, row.names = FALSE)
}

benchmark_mixed("--edges" %in% commandArgs(trailingOnly = TRUE))
