#!/usr/bin/env Rscript
# Run on Apple Silicon in a fresh process with the installed MLX add-on.
# Rscript --vanilla -e 'source("tools/benchmark-matrix-resident-margins.R")'
# Add --propagate to include missing values. The download reference then
# converts to dgeMatrix to use the installed Matrix NA and NaN rules.
# Include the read of the output vector. Construction, binding and the
# operation producing the device-only input are outside the timed calls.
suppressPackageStartupMessages(library(amatrix))
suppressPackageStartupMessages(library(amatrix.mlx))
stopifnot(requireNamespace("bench", quietly = TRUE), amatrix_mlx_is_available())
amatrix_use_gpu(quiet = TRUE, precision = "fast")
amatrix_fallback_log_reset()
rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "11"))
remove <- !"--propagate" %in% commandArgs(trailingOnly = TRUE)
stopifnot(rounds > 0L, identical(amatrix_default_policy(), "auto"))
set.seed(833L)

measure <- function(m, n) {
  # Exactly representable sums distinguish denominator and missing-value
  # errors from float rounding. Include a wholly missing row and column.
  v <- (sample.int(511L, m * n, replace = TRUE) - 256) / 256
  v[seq.int(1L, length(v), 31L)] <- NA_real_
  v[seq.int(5L, length(v), 149L)] <- NaN
  v[seq_len(m)] <- NaN
  v[seq.int(1L, length(v), m)] <- NA_real_
  if (!remove) {
    # A computed NaN in each direction, distinct from an input NA or NaN.
    v[seq.int(2L, length(v), m)] <- 0.5
    v[m + seq_len(m)] <- 0.5
    v[2L + (2:3) * m] <- v[m + 3:4] <- c(Inf, -Inf)
  }
  a <- new("dgeMatrix", Dim = c(m, n), x = v)
  host <- adgeMatrix(a, mode = "exact")
  both <- amatrix_bind_resident(adgeMatrix(a, mode = "fast"), "mlx")
  on.exit(amatrix_release_resident(both), add = TRUE)
  old <- options(amatrix.defer_host = TRUE)
  on.exit(options(old), add = TRUE)
  device <- both * 1
  on.exit(amatrix_release_resident(device), add = TRUE)
  info <- amatrix_residency_info(device)
  stopifnot(info$live, identical(info$pinned_backend, "mlx"),
            isTRUE(device@finalizer_env$host_deferred))
  key <- info$resident_key
  driver <- amatrix_mlx_backend()
  results <- lapply(c("rowSums", "colSums", "rowMeans", "colMeans"), function(op) {
    f <- get(op)
    base_fun <- get(op, baseenv())
    sum_op <- if (startsWith(op, "row")) "rowSums" else "colSums"
    chosen <- amatrix_backend_plan(both, sum_op)$chosen
    stopifnot(amatrix_backend_plan(device, sum_op)$chosen == "mlx")
    calls <- list(
      Matrix = function() f(a, na.rm = remove),
      cpu = function() f(host, na.rm = remove),
      automatic = function() f(both, na.rm = remove),
      device = function() f(device, na.rm = remove),
      download = if (remove) function() base_fun(driver$resident_materialize(key), na.rm = TRUE)
                 else function() f(as(driver$resident_materialize(key), "generalMatrix"))
    )
    ref <- calls$Matrix()
    for (fn in calls) {
      got <- fn()
      missing <- is.na(ref) & !is.nan(ref)
      stopifnot(identical(got, ref), identical(got[missing], ref[missing], single.NA = FALSE))
    }
    us <- matrix(0, rounds, length(calls), dimnames = list(NULL, names(calls)))
    for (i in seq_len(rounds)) for (j in sample(names(calls))) {
      fn <- calls[[j]]
      us[i, j] <- 1e6 * bench::bench_time(fn())[["real"]]
    }
    stopifnot(is.null(device@finalizer_env$host_x))
    data.frame(m, n, op, chosen, round = seq_len(rounds), us)
  })
  do.call(rbind, results)
}

sizes <- c(4L, 32L, 128L, 256L, 512L, 768L, 1024L, 1536L, 2048L, 3072L, 4096L)
rows <- Map(measure, c(sizes, 8192L, 128L), c(sizes, 128L, 8192L))
stopifnot(!nrow(amatrix_fallback_log()))
write.csv(do.call(rbind, rows), row.names = FALSE)
