#!/usr/bin/env Rscript
# Rscript --vanilla tools/benchmark-matrix-dense-margins.R
# Time the same preconstructed inputs and loop on both sides. Each round
# alternates the package called first. The cap bounds amatrix workers,
# including when the platform or process requires single-threaded work.
options(amatrix.optional_backends = FALSE)
suppressPackageStartupMessages(library(amatrix))
stopifnot(requireNamespace("bench", quietly = TRUE))
rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "9"))
stopifnot(rounds > 0L)
set.seed(3728L)

measure <- function(m, n) {
  repetitions <- max(1L, as.integer(min(256, round(150000 / (m * n)))))
  values <- rnorm(m * n)
  rows <- list()
  for (scenario in c("default", "finite", "one", "several", "many")) {
    v <- values
    if (scenario == "one") v[1L] <- NA_real_
    if (scenario == "several") v[seq.int(1L, m * n, by = 31L)] <- NaN
    if (scenario == "many") v[sample.int(m * n, m * n %/% 3L)] <- NA_real_
    a <- new("dgeMatrix", Dim = c(m, n), x = v)
    x <- adgeMatrix(a, mode = "exact")
    for (op in c("rowSums", "colSums", "rowMeans", "colMeans")) {
      f <- get(op)
      run <- if (scenario == "default") function(z) {
        for (i in seq_len(repetitions)) result <- f(z)
        result
      } else function(z) {
        for (i in seq_len(repetitions)) result <- f(z, na.rm = TRUE)
        result
      }
      expected <- run(a)
      for (cap in if (m * n < 262144L) 1L else c(1L, 4L)) {
        options(amatrix.cpu_threads = cap)
        stopifnot(identical(run(x), expected))
        times <- vapply(seq_len(rounds), function(i) {
          if (i %% 2L) {
            u <- bench::bench_time(run(a))[["real"]]
            w <- bench::bench_time(run(x))[["real"]]
          } else {
            w <- bench::bench_time(run(x))[["real"]]
            u <- bench::bench_time(run(a))[["real"]]
          }
          c(u, w) * 1e6 / repetitions
        }, numeric(2L))
        ratio <- times[1L, ] / times[2L, ]
        rows[[length(rows) + 1L]] <- data.frame(
          m, n, op, scenario, cap, Matrix_us = median(times[1L, ]),
          amatrix_us = median(times[2L, ]), speedup = median(ratio),
          wins = sum(ratio > 1), rounds
        )
      }
    }
  }
  do.call(rbind, rows)
}

sizes <- c(4L, 16L, 32L, 64L, 128L, 256L, 512L, 1024L, 2048L)
results <- do.call(rbind, Map(measure, c(sizes, 8192L, 128L), c(sizes, 128L, 8192L)))
stopifnot(nrow(results) == 320L, all(is.finite(results$speedup)))
write.csv(results, row.names = FALSE)
