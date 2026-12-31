# Rscript --vanilla tools/benchmark-matrix-mixed.R [--edges | --plain | --wide]
# Time complete public CPU products of one prewrapped CSC and one dense
# operand. Argument order, operation and panel boundaries vary independently.
# Use AMATRIX_BENCH_SEED and AMATRIX_BENCH_ROUNDS for independent runs.
# --plain keeps just one operand wrapped and includes the conversion cost
# of the ordinary argument on every call, if any.
# --wide checks CSC by dense products at one and six workers. The host
# and the amatrix thread limit can reduce the number of workers in use.
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")

product_call <- function(op, a, b) {
  force(a)
  force(b)
  switch(op, matmul = function() a %*% b,
         crossprod = function() crossprod(a, b),
         tcrossprod = function() tcrossprod(a, b))
}

time_products <- function(reference, candidate, n, rounds, expected = "aMatrix") {
  ref <- reference()
  ans <- candidate()
  stopifnot(is(ans, expected), validObject(ans),
            identical(ans@Dim, ref@Dim), identical(ans@Dimnames, ref@Dimnames))
  err <- if (is(ans, "adgeMatrix") && is(ref, "dgeMatrix")) max(abs(ans@x - ref@x))
         else max(abs(as.matrix(ans) - as.matrix(ref)))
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
  data.frame(Matrix_us = median(a), amatrix_us = median(b),
             speedup = median(a / b), wins = sum(b < a), rounds, max_error = err)
}

measure_mixed <- function(n, k, width, nnz, side, op, rounds) {
  s <- Matrix::rsparsematrix(n, k, nnz = nnz)
  shape <- switch(op, crossprod = c(n, width), tcrossprod = c(width, k),
                  if (side == "left") c(k, width) else c(width, n))
  h <- new("dgeMatrix", Dim = shape, x = rnorm(prod(shape)))
  x <- adgCMatrix(s, mode = "exact")
  y <- adgeMatrix(h, mode = "exact")
  reference <- if (side == "left") product_call(op, s, h) else product_call(op, h, s)
  candidate <- if (side == "left") product_call(op, x, y) else product_call(op, y, x)
  data.frame(n, k, width, nnz, side, op,
             time_products(reference, candidate, n, rounds, "adgeMatrix"))
}

measure_plain <- function(n, side, op, wrapper, plain, rounds) {
  k <- n + 1L
  width <- if (plain == "vector") 1L else n %/% 2L + 1L
  shape <- if (op == "crossprod" || (op == "matmul" && side == "right")) c(k, n) else c(n, k)
  other <- if (op == "crossprod" || (op == "matmul" && side == "left")) c(k, width) else c(width, k)
  input <- function(d, kind) switch(kind,
    sparse = , dgCMatrix = Matrix::rsparsematrix(d[1L], d[2L], nnz = max(1L, as.integer(prod(d) * 0.11))),
    dense = , dgeMatrix = new("dgeMatrix", Dim = d, x = rnorm(prod(d))),
    matrix = matrix(rnorm(prod(d)), d[1L], d[2L]), vector = rnorm(prod(d)))
  a <- input(shape, wrapper)
  b <- input(other, plain)
  x <- if (wrapper == "dense") adgeMatrix(a, mode = "exact") else adgCMatrix(a, mode = "exact")
  reference <- if (side == "left") product_call(op, a, b) else product_call(op, b, a)
  candidate <- if (side == "left") product_call(op, x, b) else product_call(op, b, x)
  data.frame(n, k, width, side, op, wrapper, plain, time_products(reference, candidate, n, rounds))
}

wide_products <- function(rounds) {
  shapes <- function(m = 512L, k = 512L, n = 385L, per_col = 6) {
    data.frame(m, k, n, nnz = as.integer(round(k * per_col)))
  }
  grid <- unique(rbind(
    shapes(n = c(32L, 48L, 56L, 63L, 64L, 80L, 96L, 128L, 160L, 191L, 192L,
                 224L, 256L, 288L, 320L, 384L, 511L, 512L, 513L, 640L, 768L, 1025L)),
    shapes(n = 512L, per_col = c(0.1, 0.5, 1:5, 8, 16, 32, 64, 96, 128)),
    shapes(m = c(32L, 64L, 96L, 128L, 192L, 255L, 256L, 257L, 384L,
                 767L, 1024L, 1535L, 2048L, 3072L)),
    shapes(k = c(64L, 128L, 192L, 255L, 256L, 257L, 320L, 768L,
                 1023L, 1024L, 1025L, 1536L, 2048L, 3072L)),
    shapes(c(64L, 128L, 256L, 512L, 1024L, 2048L, 2048L, 1024L, 512L, 256L, 128L, 64L),
           rep(c(2048L, 1024L, 512L, 256L, 128L, 64L), 2L), 512L, rep(c(2, 16), each = 6L)),
    shapes(c(128L, 256L, 384L, 768L, 1024L), c(1024L, 512L, 512L, 256L, 512L),
           c(192L, 256L, 192L, 320L, 384L), rep(c(4, 12), each = 5L)),
    shapes(c(511L, 511L, 1025L, 1025L, 257L, 255L, 2047L, 2049L),
           c(513L, 513L, 511L, 511L, 1023L, 1025L, 256L, 256L),
           c(255L, 257L, 1023L, 1025L, 191L, 193L, 257L, 257L), c(6, 6, 6, 6, 8, 8, 5, 5))
  ))
  stopifnot(nrow(grid) == 92L)
  old <- options("amatrix.cpu_threads")
  on.exit(options(old))
  do.call(rbind, lapply(sample(seq_len(nrow(grid))), function(i) {
    a <- grid[i, ]
    s <- Matrix::rsparsematrix(a$m, a$k, nnz = a$nnz)
    b <- new("dgeMatrix", Dim = c(a$k, a$n), x = rnorm(a$k * a$n))
    x <- adgCMatrix(s, mode = "exact")
    y <- adgeMatrix(b, mode = "exact")
    ref <- function() s %*% b
    alt <- function() x %*% y
    options(amatrix.cpu_threads = 1L)
    serial <- alt()@x
    do.call(rbind, lapply(sample(c(1L, 6L)), function(cap) {
      options(amatrix.cpu_threads = cap)
      stopifnot(identical(alt()@x, serial))
      data.frame(a, cap, time_products(ref, alt, max(a$m, a$n), rounds, "adgeMatrix"),
                 row.names = NULL)
    }))
  }))
}

benchmark_mixed <- function(edges = FALSE, plain = FALSE, wide = FALSE) {
  if (sum(edges, plain, wide) > 1L) stop("Choose one of --edges, --plain or --wide")
  seed <- as.integer(Sys.getenv("AMATRIX_BENCH_SEED", "251219"))
  rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", if (edges) "19" else "11"))
  stopifnot(is.finite(rounds), rounds >= 1L)
  message(R.version.string, " / ", R.version$platform, " / Matrix ",
          packageDescription("Matrix")$Version, " / seed ", seed, " / rounds ", rounds)
  set.seed(seed)
  if (wide) {
    d <- wide_products(rounds)
    message(sprintf("Faster in %d/%d cases.", sum(d$speedup > 1), nrow(d)))
    write.csv(d, row.names = FALSE)
    return(invisible(d))
  }
  widths <- if (edges) c(1:17, 23L, 31L, 33L, 65L) else
    c(1L, 7L, 16L, 32L, 64L, 128L, 256L, 512L)
  sizes <- if (plain) c(3L, 32L, 512L) else if (edges) 2048L else c(2L, 8L, 32L, 512L, 2048L)
  results <- list()
  for (n in sizes) {
    k <- if (n == 2048L) 3072L else n
    nnz <- if (n == 2048L) 333333L else max(2L, as.integer(n * n * 0.04))
    for (side in c("left", "right")) {
      for (op in c("matmul", "crossprod", "tcrossprod")) {
        if (plain) {
          for (wrapper in c("dense", "sparse")) {
            for (type in c("matrix", "dgeMatrix", "dgCMatrix", "vector")) {
              # On the right tcrossprod treats a vector as a column,
              # which is nonconformable with these multi-column inputs.
              if (type == "vector" && side == "left" && op == "tcrossprod") next
              results[[length(results) + 1L]] <- measure_plain(n, side, op, wrapper, type, rounds)
            }
          }
          next
        }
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

args <- commandArgs(trailingOnly = TRUE)
benchmark_mixed("--edges" %in% args, "--plain" %in% args, "--wide" %in% args)
