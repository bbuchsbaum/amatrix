#!/usr/bin/env Rscript
# Rscript --vanilla tools/benchmark-matrix-short-products.R
# Alternate both implementations and rotate independent operands. Include
# result construction. "single" additionally pays for every block entry.
options(amatrix.optional_backends = FALSE)
suppressPackageStartupMessages(library(amatrix))
stopifnot(requireNamespace("bench", quietly = TRUE))
rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "11"))
stopifnot(rounds > 0L)
set.seed(23441L)

measure <- function(m, k, n, named) {
  make <- function(nr, nc) new("dgeMatrix", Dim = c(nr, nc), x = rnorm(nr * nc),
    Dimnames = if (named) list(paste0("r", seq_len(nr)), paste0("c", seq_len(nc))) else
      list(NULL, NULL))
  a <- replicate(8L, make(m, k), simplify = FALSE)
  b <- replicate(8L, make(k, n), simplify = FALSE)
  basic <- function(x, y) x %*% y
  methods <- list(s4 = basic,
                  keep = with_amatrix(keep_classes = TRUE, code = function(x, y) x %*% y),
                  single = function(x, y) with_amatrix(keep_classes = TRUE, code = x %*% y))
  idx <- rep(seq_along(a), 32L)
  run <- function(f, left, right) {
    for (j in idx) result <- f(left[[j]], right[[j]])
    result
  }
  do.call(rbind, lapply(names(methods), function(scope) {
    f <- methods[[scope]]
    x <- if (scope == "s4") lapply(a, adgeMatrix, mode = "exact") else a
    y <- if (scope == "s4") lapply(b, adgeMatrix, mode = "exact") else b
    error <- max(vapply(seq_along(a), function(j) {
      want <- basic(a[[j]], b[[j]])
      got <- f(x[[j]], y[[j]])
      stopifnot(validObject(got), identical(dimnames(got), dimnames(want)),
                if (scope == "s4") is(got, "adgeMatrix") else identical(class(got), class(want)))
      max(abs(got@x - want@x) / (1 + abs(want@x)))
    }, numeric(1L)))
    stopifnot(error <= 1e-10)
    run(basic, a, b)
    run(f, x, y)
    times <- vapply(seq_len(rounds), function(i) {
      if (i %% 2L) {
        u <- bench::bench_time(run(basic, a, b))[["real"]]
        w <- bench::bench_time(run(f, x, y))[["real"]]
      } else {
        w <- bench::bench_time(run(f, x, y))[["real"]]
        u <- bench::bench_time(run(basic, a, b))[["real"]]
      }
      c(u, w) * 1e6 / length(idx)
    }, numeric(2L))
    ratio <- times[1L, ] / times[2L, ]
    data.frame(m, k, n, named, scope, Matrix_us = median(times[1L, ]),
               amatrix_us = median(times[2L, ]), speedup = median(ratio),
               wins = sum(ratio > 1), rounds, error)
  }))
}

sizes <- c(1L, 2L, 4L, 8L, 12L, 16L, 24L, 32L)
shapes <- data.frame(m = c(sizes, 4L, 8L, 12L, 16L, 64L, 8L, 7L, 4L),
                     k = c(sizes, 1L, 7L, 16L, 16L, 4L, 8L, 9L, 96L),
                     n = c(sizes, 8L, 12L, 16L, 12L, 8L, 64L, 5L, 4L))
results <- do.call(rbind, lapply(c(FALSE, TRUE), function(named)
  do.call(rbind, Map(measure, shapes$m, shapes$k, shapes$n, named))))
stopifnot(nrow(results) == nrow(shapes) * 6L, all(is.finite(results$speedup)))
write.csv(results, row.names = FALSE)
