# Rscript --vanilla tools/benchmark-matrix-factors.R [--named] [--keep-classes]
# Repeated CPU calls on preconstructed inputs. Both packages keep their
# own factor caches. Validation and host reads happen outside the timer.
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")

factor_cases <- function(x, s, y, lu_fit, lu_apply) {
  q <- qr(x)
  force(lu_fit)
  force(lu_apply)
  list(qr = function() qr(x),
       qr_sparse_reuse = function() qr(s),
       qr_Q = function() qr.Q(q),
       qr_R = function() qr.R(q),
       qr_qy = function() qr.qy(q, y),
       qr_qty = function() qr.qty(q, y),
       qr_coef = function() qr.coef(q, y),
       qr_solve = function() qr.solve(q, y),
       qr_fitted = function() qr.fitted(q, y),
       qr_resid = function() qr.resid(q, y),
       lu_solve = function() lu_apply(lu_fit, y))
}

measure_factors <- function(n, named, rounds, keep) {
  a <- matrix(rnorm(n * n), n)
  diag(a) <- n + 3
  y <- matrix(rnorm(n * 3L), n)
  if (named) {
    dimnames(a) <- list(paste0("r", seq_len(n)), paste0("c", seq_len(n)))
    dimnames(y) <- list(rownames(a), letters[1:3])
  }
  x <- new("dgeMatrix", Dim = dim(a), x = as.double(a),
           Dimnames = if (named) dimnames(a) else list(NULL, NULL))
  s <- rbind(Matrix::Diagonal(n, n + 3), Matrix::rsparsematrix(n, n, min(1, 3 / n)))
  if (named) dimnames(s) <- list(paste0("i", seq_len(2L * n)), colnames(a))
  # Give each implementation its own input and factor cache.
  d <- if (keep) new("dgeMatrix", Dim = x@Dim, x = x@x, Dimnames = x@Dimnames) else
    adgeMatrix(x, mode = "exact")
  z <- if (keep) new("dgCMatrix", Dim = s@Dim, i = s@i, p = s@p, x = s@x,
                     Dimnames = s@Dimnames) else adgCMatrix(s, mode = "exact")
  ref <- factor_cases(x, s, y, Matrix::lu(x), Matrix::solve)
  alt <- if (keep) with_amatrix(keep_classes = TRUE, code = {
    cases <- factor_cases
    environment(cases) <- environment()
    cases(d, z, y, Matrix::lu(d), solve)
  }) else factor_cases(d, z, y, am_lu_factor(d), am_lu_solve)
  batch <- if (n <= 8L) 300L else if (n <= 32L) 90L else 12L
  elapsed <- function(f) {
    t <- bench::bench_time(for (j in seq_len(batch)) f())
    unname(t[["real"]]) * 1e6 / batch
  }
  do.call(rbind, lapply(names(ref), function(op) {
    f <- ref[[op]]
    g <- alt[[op]]
    b <- f()
    h <- g()
    if (keep) stopifnot(identical(class(h), class(b)), identical(dimnames(h), dimnames(b)))
    if (op %in% c("qr", "qr_sparse_reuse")) {
      if (keep) stopifnot(identical(h, b)) else
        stopifnot(inherits(h, "amQR"), identical(amatrix_materialize_host(h), b))
      err <- 0
    } else {
      if (!keep && op != "lu_solve") stopifnot(is(h, "adgeMatrix"), validObject(h))
      h <- as.matrix(h)
      b <- as.matrix(b)
      err <- max(abs(h - b))
      stopifnot(isTRUE(all.equal(h, b, tolerance = 1e-10)), err < 1e-10)
    }
    for (i in 1:4) { invisible(f()); invisible(g()) }
    ta <- tb <- numeric(rounds)
    invisible(gc())
    for (i in seq_len(rounds)) {
      if (i %% 2L) ta[i] <- elapsed(f)
      tb[i] <- elapsed(g)
      if (!(i %% 2L)) ta[i] <- elapsed(f)
    }
    data.frame(n, op, named, Matrix_us = median(ta), amatrix_us = median(tb),
               speedup = median(ta / tb), wins = sum(tb < ta), rounds, max_error = err)
  }))
}

options(amatrix.optional_backends = FALSE)
rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "12"))
stopifnot(is.finite(rounds), rounds > 0L)
set.seed(as.integer(Sys.getenv("AMATRIX_BENCH_SEED", "736211")))
named <- "--named" %in% commandArgs(trailingOnly = TRUE)
keep <- "--keep-classes" %in% commandArgs(trailingOnly = TRUE)
results <- do.call(rbind, lapply(c(2L, 8L, 32L, 128L), measure_factors, named, rounds, keep))
if (keep) results$mode <- "matrix"
message(sprintf("Faster in %d/%d cases. Median %.3fx, minimum %.3fx.",
                sum(results$speedup > 1), nrow(results), median(results$speedup), min(results$speedup)))
write.csv(results, row.names = FALSE)
