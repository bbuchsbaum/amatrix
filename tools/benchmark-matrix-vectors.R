# Rscript --vanilla -e 'source("tools/benchmark-matrix-vectors.R")'
# Time the public matrix product including the first request for each shape.
# Alternate right sides and randomize which package goes first in each pair.
options(amatrix.optional_backends = FALSE)
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")

seed <- as.integer(Sys.getenv("AMATRIX_BENCH_SEED", "187091"))
rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "41"))
stopifnot(is.finite(seed), is.finite(rounds), rounds > 0L)
set.seed(seed)
message(R.version.string, " / ", R.version$platform, " / Matrix ",
        packageDescription("Matrix")$Version, " / seed ", seed, " / rounds ", rounds)

shapes <- rbind(
  c(1280L, 1536L), c(1281L, 2049L), c(1344L, 1600L), c(1408L, 2048L),
  c(1536L, 1536L), c(1537L, 1536L), c(1600L, 3072L), c(1633L, 2048L),
  c(1728L, 2112L), c(1792L, 3072L), c(1919L, 4096L), c(1984L, 1664L),
  c(2047L, 2049L), c(2048L, 1024L), c(2048L, 2048L), c(2112L, 2049L),
  c(2560L, 2560L), c(3072L, 1280L), c(3072L, 3072L), c(4096L, 4096L)
)
multiply <- function(x, y) (x %*% y)@x
measure <- function(i) {
  m <- shapes[i, 1L]
  k <- shapes[i, 2L]
  a <- new("dgeMatrix", Dim = c(m, k), x = rnorm(m * k))
  b <- replicate(3L, new("dgeMatrix", Dim = c(k, 1L), x = rnorm(k)), simplify = FALSE)
  x <- adgeMatrix(a, mode = "exact")
  y <- lapply(b, adgeMatrix, mode = "exact")
  ref <- alt <- error <- numeric(rounds)
  first <- sample(rep(c(TRUE, FALSE), length.out = rounds))
  invisible(gc())
  for (r in seq_len(rounds)) {
    j <- 1L + (r - 1L) %% length(b)
    if (first[r]) ref[r] <- bench::bench_time(z <- multiply(a, b[[j]]))[["real"]]
    alt[r] <- bench::bench_time(h <- multiply(x, y[[j]]))[["real"]]
    if (!first[r]) ref[r] <- bench::bench_time(z <- multiply(a, b[[j]]))[["real"]]
    stopifnot(isTRUE(all.equal(z, h, tolerance = 1e-10)))
    error[r] <- max(abs(z - h))
  }
  data.frame(m, k, Matrix_us = 1e6 * median(ref), amatrix_us = 1e6 * median(alt),
             speedup = median(ref / alt), wins = sum(ref > alt), rounds,
             first_speedup = ref[1L] / alt[1L], max_error = max(error))
}

results <- do.call(rbind, lapply(sample(seq_len(nrow(shapes))), measure))
stopifnot(all(is.finite(results$speedup)), !anyDuplicated(results[1:2]))
message(sprintf("Faster in %d/%d cases. Median %.3fx, minimum %.3fx.",
                sum(results$speedup > 1), nrow(results), median(results$speedup), min(results$speedup)))
write.csv(results[order(results$m, results$k), ], row.names = FALSE)
