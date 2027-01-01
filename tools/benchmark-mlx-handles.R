#!/usr/bin/env Rscript
# Rscript --vanilla -e 'source("tools/benchmark-mlx-handles.R")'
# Compare installations in fresh processes with the same AMATRIX_BENCH_SEED.
# Time host answers and device keys separately. Materialize keyed answers
# for verification outside the timed loop. MLX evaluates the key on write.
suppressPackageStartupMessages(library(amatrix))
stopifnot(requireNamespace("bench", quietly = TRUE),
          identical(amatrix_use_gpu(quiet = TRUE, precision = "fast"), "mlx"),
          amatrix.mlx::amatrix_mlx_native_available())
driver <- amatrix.mlx::amatrix_mlx_backend()
amatrix_fallback_log_reset()
rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "9"))
stopifnot(rounds > 0L)
set.seed(as.integer(Sys.getenv("AMATRIX_BENCH_SEED", "68914")))

measure <- function(n, profile) {
  # Exact floats keep evaluation order and missing values observable.
  x <- matrix(rep_len(c(0, 2, -1, 4, -8, 0.5), n * n), n)
  v <- rep_len(c(0, 1, -1, 2), n)
  y <- matrix(v, n, n)
  if (profile != "finite") x[seq.int(1L, n * n, by = 107L)] <- NA_real_
  if (profile == "mixed") {
    x[seq.int(2L, n * n, by = 71L)] <- NaN
    v[1:2] <- c(NA_real_, NaN)
    y[1L, ] <- NaN
    y[2L, ] <- NA_real_
  }

  h <- resident_handle(x, "mlx")
  edit <- resident_handle(x, "mlx")
  a <- h$resident_key
  b <- tempfile("rhs")
  stats <- tempfile("stats")
  out <- tempfile("result")
  on.exit({
    for (key in c(a, edit$resident_key, b, stats, out))
      if (driver$resident_has(key)) driver$resident_drop(key)
  })
  driver$resident_store(b, y)
  driver$resident_store(stats, matrix(v))
  calls <- list(
    sweep_handle = function() am_sweep_inplace(edit, 1L, 0, "+"),
    sweep_key = function() driver$broadcast_ewise_resident_key(a, stats, 1L, "+", out, defer = TRUE),
    sweep_upload = function() driver$broadcast_ewise_resident(a, v, 1L, "+", out, defer = TRUE),
    ewise = function() driver$ewise(NULL, x, y, "+"),
    ewise_resident = function() driver$ewise_resident(a, b, "+", out, defer = TRUE),
    sums = function() am_rh_rowSums(h),
    columns = function() am_rh_colSums(h),
    sums_key = function() driver$rowSums_resident_key(a, out),
    columns_key = function() driver$colSums_resident_key(a, out),
    sums_omit = function() driver$rowSums_resident(a, na.rm = TRUE),
    columns_omit = function() driver$colSums_resident(a, na.rm = TRUE)
  )
  expected <- list(sweep_handle = x + 0, sweep_upload = base::sweep(x, 1L, v, "+"),
                   ewise = x + y, sums = base::rowSums(x), columns = base::colSums(x),
                   sums_omit = base::rowSums(x, na.rm = TRUE),
                   columns_omit = base::colSums(x, na.rm = TRUE))
  expected$ewise_resident <- expected$ewise
  expected$sweep_key <- expected$sweep_upload
  expected$sums_key <- matrix(expected$sums)
  expected$columns_key <- matrix(expected$columns)
  verify <- function(op) {
    value <- calls[[op]]()
    if (op %in% c("sweep_upload", "sweep_key", "ewise_resident", "sums_key", "columns_key"))
      value <- driver$resident_materialize(out)
    if (op == "sweep_handle") value <- as.matrix(edit)
    if (!identical(value, expected[[op]]))
      stop(sprintf("%s failed for %d x %d, %s", op, n, n, profile))
  }
  batch <- if (n < 512L) 20L else if (n <= 512L) 9L else 3L
  us <- matrix(0, rounds, length(calls), dimnames = list(NULL, names(calls)))
  for (op in names(calls)) verify(op)
  for (i in seq_len(rounds)) for (op in sample(names(calls))) {
    f <- calls[[op]]
    elapsed <- bench::bench_time(for (j in seq_len(batch)) ans <- f())[["real"]]
    us[i, op] <- as.numeric(elapsed) * 1e6 / batch
  }
  for (op in names(calls)) verify(op)
  stopifnot(identical(as.matrix(h), x))
  data.frame(n, profile, op = names(calls), rounds, batch, us = unname(apply(us, 2L, median)))
}

rows <- lapply(c(4L, 64L, 512L, 768L, 1024L, 1536L), function(n) {
  do.call(rbind, lapply(c("finite", "NA_only", "mixed"), function(p) measure(n, p)))
})
stopifnot(!nrow(amatrix_fallback_log()))
write.csv(do.call(rbind, rows), row.names = FALSE)
