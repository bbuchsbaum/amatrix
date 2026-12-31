# Rscript --vanilla -e 'source("tools/benchmark-matrix-decompositions.R")'
# Evaluate ordinary Matrix calls in and outside one retained block. Use a
# separate host object for each fresh factorization. Input construction,
# class checks, first dispatch and optional package discovery are untimed.
options(amatrix.optional_backends = FALSE)
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")

operations <- function() {
  list(lu = function(x) lu(x), qr = function(x) qr(x), chol = function(x) chol(x),
       Cholesky = function(x) Cholesky(x),
       chol2inv = function(x) chol2inv(x),
       BunchKaufman = function(x) BunchKaufman(x),
       Schur = function(x) Schur(x))
}

reference <- operations()
scoped <- with_amatrix(keep_classes = TRUE, code = {
  f <- operations
  environment(f) <- environment()
  f()
})

measure <- function(x, op, n, reuse, rounds) {
  snapshot <- serialize(x, NULL)
  fresh <- function() unserialize(snapshot)
  f <- reference[[op]]
  g <- scoped[[op]]
  ref <- fresh()
  alt <- fresh()
  # Compare both initial and repeated results, including all factor slots.
  for (i in 1:2) {
    b <- f(ref)
    h <- g(alt)
    stopifnot(identical(class(h), class(b)), identical(dimnames(h), dimnames(b)),
              isTRUE(all.equal(h, b, tolerance = 1e-10)))
  }
  batch <- if (n <= 8L) 120L else if (n <= 32L) 36L else 6L
  inputs <- function(obj) {
    if (reuse) rep(list(obj), batch) else replicate(batch, fresh(), simplify = FALSE)
  }
  elapsed <- function(fun, cases) {
    force(fun)
    force(cases)
    t <- bench::bench_time(for (obj in cases) fun(obj))
    unname(t[["real"]]) * 1e6 / batch
  }
  native <- block <- numeric(rounds)
  invisible(gc())
  for (i in seq_len(rounds)) {
    a <- inputs(ref)
    d <- inputs(alt)
    if (i %% 2L) native[i] <- elapsed(f, a)
    block[i] <- elapsed(g, d)
    if (!(i %% 2L)) native[i] <- elapsed(f, a)
  }
  data.frame(n, op, input = class(x)[1L], result = class(b)[1L],
             use = if (reuse) "repeated" else "fresh",
             Matrix_us = median(native), amatrix_us = median(block),
             speedup = median(native / block), wins = sum(block < native), rounds)
}

by_size <- function(n, rounds) {
  a <- crossprod(matrix(rnorm(n * n), n)) / n
  # Keep the tridiagonal sparse case positive definite for any seed.
  diag(a) <- diag(a) + max(diag(a)) + 1
  labels <- paste0("x", seq_len(n))
  h <- new("dgeMatrix", Dim = c(n, n), Dimnames = list(labels, labels), x = as.double(a))
  sym <- Matrix::forceSymmetric(h)
  packed <- Matrix::pack(sym)
  s <- Matrix::band(as(h, "CsparseMatrix"), -1L, 1L)
  ss <- Matrix::forceSymmetric(s)
  tr <- new("dtrMatrix", Dim = h@Dim, Dimnames = h@Dimnames, x = as.double(base::chol(a)))
  cases <- list(lu = list(h, s), qr = list(s), chol = list(h, s, sym, packed, ss), Cholesky = list(ss),
                chol2inv = list(tr, Matrix::pack(tr)), BunchKaufman = list(sym, packed), Schur = list(h, sym))
  do.call(rbind, lapply(names(cases), function(op) {
    do.call(rbind, lapply(cases[[op]], function(x) {
      rbind(measure(x, op, n, FALSE, rounds), measure(x, op, n, TRUE, rounds))
    }))
  }))
}

rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "12"))
stopifnot(is.finite(rounds), rounds > 0L)
set.seed(as.integer(Sys.getenv("AMATRIX_BENCH_SEED", "519921")))
results <- do.call(rbind, lapply(c(2L, 8L, 32L, 128L), by_size, rounds))
stopifnot(all(is.finite(results$speedup)), !anyDuplicated(results[c("n", "op", "input", "use")]))
message(sprintf("Faster in %d/%d cases. Median %.3fx, minimum %.3fx.",
                sum(results$speedup > 1), nrow(results), median(results$speedup), min(results$speedup)))
write.csv(results, row.names = FALSE)
