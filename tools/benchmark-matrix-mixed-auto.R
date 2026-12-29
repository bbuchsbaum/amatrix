# Rscript --vanilla -e 'source("tools/benchmark-matrix-mixed-auto.R")'
# Compare complete public operations, including a host read. The first
# operation on each pair pays both transfers. The next can reuse the keys.
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")

time_mixed <- function(n, k, nnz, width, side, op, rounds) {
  s <- Matrix::rsparsematrix(n, k, nnz = nnz)
  shape <- switch(op, crossprod = c(n, width), tcrossprod = c(width, k),
                  if (side == "left") c(k, width) else c(width, n))
  h <- new("dgeMatrix", Dim = shape, x = rnorm(prod(shape)))
  if (side == "left") {
    left <- s
    right <- h
    x <- adgCMatrix(s)
    y <- adgeMatrix(h)
    a <- adgCMatrix(s, mode = "exact")
    b <- adgeMatrix(h, mode = "exact")
  } else {
    left <- h
    right <- s
    x <- adgeMatrix(h)
    y <- adgCMatrix(s)
    a <- adgeMatrix(h, mode = "exact")
    b <- adgCMatrix(s, mode = "exact")
  }
  f <- switch(op, matmul = `%*%`, crossprod = crossprod, tcrossprod = tcrossprod)
  plan <- amatrix_backend_plan(x, op, y)
  ref <- as.matrix(f(left, right))
  norms <- sqrt(sum(ref * ref))
  elapsed <- function(expr) bench::bench_time(force(expr))[["real"]] * 1e6
  run <- function(i) {
    times <- numeric(4L)
    for (j in sample.int(3L)) {
      if (j == 1L) times[1L] <- elapsed(as.matrix(f(left, right)))
      if (j == 2L) times[2L] <- elapsed(cpu <- as.matrix(f(a, b)))
      if (j == 3L) {
        times[3L] <- elapsed({ cold <- f(x, y); first <- as.matrix(cold) })
        times[4L] <- elapsed({ warm <- f(x, y); second <- as.matrix(warm) })
      }
    }
    for (z in list(cold, warm)) {
      info <- amatrix_residency_info(z)
      backend <- if (isTRUE(info$live)) info$pinned_backend else "cpu"
      stopifnot(identical(backend, plan$chosen), is(z, "adgeMatrix"),
                identical(z@Dim, dim(ref)), length(z@x) == length(ref))
    }
    for (z in list(cold, warm, x, y)) amatrix_release_resident(z)
    error <- max(sqrt(sum((first - ref)^2)), sqrt(sum((second - ref)^2))) / max(norms, 1)
    stopifnot(error <= if (plan$chosen == "cpu") 1e-10 else 1e-4,
              max(abs(cpu - ref)) <= 1e-10, identical(cold@x, as.numeric(first)))
    c(times, error)
  }
  invisible(run(0L))
  invisible(gc())
  tab <- vapply(seq_len(rounds), run, numeric(5L))
  med <- apply(tab, 1L, median)
  data.frame(n, k, width, nnz, side, op, backend = plan$chosen,
             Matrix_us = med[1], cpu_us = med[2], cold_us = med[3], reuse_us = med[4],
             cold = median(tab[1, ] / tab[3, ]), reuse = median(tab[1, ] / tab[4, ]),
             cold_vs_cpu = median(tab[2, ] / tab[3, ]), max_error = max(tab[5, ]), rounds)
}

benchmark_mixed_auto <- function() {
  seed <- as.integer(Sys.getenv("AMATRIX_BENCH_SEED", "402719"))
  rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "9"))
  stopifnot(is.finite(rounds), rounds >= 1L)
  message(R.version.string, " / ", R.version$platform, " / Matrix ",
          packageDescription("Matrix")$Version, " / seed ", seed, " / rounds ", rounds)
  set.seed(seed)
  amatrix_use_gpu()
  amatrix_fallback_log_reset()
  cases <- expand.grid(op = c("matmul", "crossprod", "tcrossprod"),
                       side = c("left", "right"), width = c(64L, 128L, 256L, 512L),
                       nnz = c(500000L, 1000000L), stringsAsFactors = FALSE)
  rows <- vector("list", nrow(cases))
  for (i in seq_len(nrow(cases))) {
    rows[[i]] <- do.call(time_mixed, c(list(n = 4096L, k = 4096L, rounds = rounds),
                                      as.list(cases[i, ])))
    r <- rows[[i]]
    message(i, " ", r$side, " ", r$op, " ", r$width, " ", r$nnz, " ", r$backend,
            sprintf(" cold %.2fx reuse %.2fx", r$cold, r$reuse))
  }
  stopifnot(nrow(amatrix_fallback_log()) == 0L)
  write.csv(do.call(rbind, rows), row.names = FALSE)
}

benchmark_mixed_auto()
