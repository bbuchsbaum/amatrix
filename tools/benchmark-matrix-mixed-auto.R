# Rscript --vanilla -e 'source("tools/benchmark-matrix-mixed-auto.R")' [--plain]
# --plain uses a rectangular sparse operand and wraps just one argument.
# Compare complete public operations, including a host read. The first
# operation on each pair pays both transfers. The next can reuse the keys.
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")

time_mixed <- function(n, k, nnz, width, side, op, rounds, plain = NULL) {
  s <- Matrix::rsparsematrix(n, k, nnz = nnz)
  shape <- switch(op, crossprod = c(n, width), tcrossprod = c(width, k),
                  if (side == "left") c(k, width) else c(width, n))
  h <- new("dgeMatrix", Dim = shape, x = rnorm(prod(shape)))
  if (!is.null(plain)) {
    dimnames(s) <- list(Sr = as.character(seq_len(n)), Sc = as.character(seq_len(k)))
    dimnames(h) <- list(Dr = as.character(seq_len(shape[1L])), Dc = as.character(seq_len(shape[2L])))
    if (plain == "matrix") h <- as.matrix(h)
  }
  sparse <- if (identical(plain, "dgCMatrix")) s else adgCMatrix(s)
  dense <- if (is.null(plain) || plain == "dgCMatrix") adgeMatrix(h) else h
  exact_s <- if (identical(plain, "dgCMatrix")) s else adgCMatrix(s, mode = "exact")
  exact_h <- if (is.null(plain) || plain == "dgCMatrix") adgeMatrix(h, mode = "exact") else h
  if (side == "left") {
    left <- s
    right <- h
    x <- sparse
    y <- dense
    a <- exact_s
    b <- exact_h
  } else {
    left <- h
    right <- s
    x <- dense
    y <- sparse
    a <- exact_h
    b <- exact_s
  }
  f <- switch(op, matmul = `%*%`, crossprod = crossprod, tcrossprod = tcrossprod)
  plan <- amatrix_backend_plan(x, op, y)
  ref <- as.matrix(f(left, right))
  labels <- if (is.null(dimnames(ref))) list(NULL, NULL) else dimnames(ref)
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
                identical(z@Dim, dim(ref)), identical(z@Dimnames, labels),
                length(z@x) == length(ref))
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
  result <- data.frame(n, k, width, nnz, side, op, backend = plan$chosen,
             Matrix_us = med[1], cpu_us = med[2], cold_us = med[3], reuse_us = med[4],
             cold = median(tab[1, ] / tab[3, ]), reuse = median(tab[1, ] / tab[4, ]),
             cold_vs_cpu = median(tab[2, ] / tab[3, ]), max_error = max(tab[5, ]), rounds)
  if (!is.null(plain)) result$plain <- plain
  result
}

benchmark_mixed_auto <- function() {
  seed <- as.integer(Sys.getenv("AMATRIX_BENCH_SEED", "402719"))
  rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "9"))
  stopifnot(is.finite(rounds), rounds >= 1L)
  message(R.version.string, " / ", R.version$platform, " / Matrix ",
          packageDescription("Matrix")$Version, " / seed ", seed, " / rounds ", rounds)
  set.seed(seed)
  amatrix_use_gpu(precision = "fast")
  amatrix_fallback_log_reset()
  plain <- "--plain" %in% commandArgs(trailingOnly = TRUE)
  cases <- expand.grid(op = c("matmul", "crossprod", "tcrossprod"),
                       side = c("left", "right"),
                       width = if (plain) c(64L, 512L) else c(64L, 128L, 256L, 512L),
                       nnz = if (plain) 1000000L else c(500000L, 1000000L),
                       stringsAsFactors = FALSE)
  if (plain) {
    cases <- merge(cases, data.frame(plain = c("matrix", "dgeMatrix", "dgCMatrix"),
                                     stringsAsFactors = FALSE), by = NULL)
  }
  rows <- vector("list", nrow(cases))
  for (i in seq_len(nrow(cases))) {
    rows[[i]] <- do.call(time_mixed, c(list(n = if (plain) 3072L else 4096L, k = 4096L, rounds = rounds),
                                      as.list(cases[i, ])))
    r <- rows[[i]]
    message(i, " ", r$side, " ", r$op, " ", r$width, " ", r$nnz, " ", r$backend,
            sprintf(" cold %.2fx reuse %.2fx", r$cold, r$reuse))
  }
  stopifnot(nrow(amatrix_fallback_log()) == 0L)
  write.csv(do.call(rbind, rows), row.names = FALSE)
}

benchmark_mixed_auto()
