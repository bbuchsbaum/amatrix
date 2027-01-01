# Rscript --vanilla tools/benchmark-matrix-transpose.R
# Rscript --vanilla -e 'source("tools/benchmark-matrix-transpose.R")' --auto
# Use ordinary Matrix inputs and time the final slot read on both sides.
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")
auto <- "--auto" %in% commandArgs(trailingOnly = TRUE)
if (auto) amatrix_use_gpu(quiet = TRUE, precision = "fast") else options(amatrix.optional_backends = FALSE)
amatrix_fallback_log_reset()
force_data <- get("am_force_host", asNamespace("amatrix"))
values <- function(x) if (isS4(x)) x@x else x
read_result <- function(x) {
  .Call(force_data, values(x))
  x
}

transpose_cases <- function(x, y, v) {
  list(read = function() read_result(t(x)),
       rows = function() read_result(rowSums(t(x))),
       columns = function() read_result(colMeans(t(x))),
       left = function() read_result(t(x) %*% y),
       right = function() read_result(x %*% t(y)),
       vector = function() read_result(t(x) %*% v),
       gram = function() read_result(crossprod(t(x))))
}

measure <- function(n, rounds) {
  p <- if (n < 128L) n else n - 1L
  x <- new("dgeMatrix", x = rnorm(n * p), Dim = c(n, p))
  y <- new("dgeMatrix", x = rnorm(n * p), Dim = c(n, p))
  v <- rnorm(n)
  ref <- transpose_cases(x, y, v)
  obs <- with_amatrix(keep_classes = TRUE, policy = if (auto) "auto" else "cpu",
                      precision = if (auto) "fast" else "strict", code = {
    make <- transpose_cases
    environment(make) <- environment()
    make(x, y, v)
  })
  iters <- if (n <= 32L) 400L else if (n <= 128L) 80L else if (n <= 512L) 15L else 5L
  do.call(rbind, lapply(names(ref), function(op) {
    f <- ref[[op]]
    g <- obs[[op]]
    a <- f()
    b <- g()
    error <- sqrt(sum((values(a) - values(b))^2) / max(sum(values(a)^2), 1))
    stopifnot(identical(class(a), class(b)), identical(dim(a), dim(b)),
              identical(dimnames(a), dimnames(b)), identical(names(a), names(b)),
              is.finite(error), error <= if (auto) 1e-4 else 1e-10,
              !isS4(b) || validObject(b))
    times <- matrix(0, 2L, rounds)
    for (i in seq_len(rounds)) {
      first <- if (i %% 2L) f else g
      second <- if (i %% 2L) g else f
      tm <- bench::mark(first(), second(), iterations = iters, check = FALSE, memory = FALSE)
      us <- as.numeric(tm$median) * 1e6
      times[, i] <- if (i %% 2L) us else rev(us)
    }
    data.frame(n, p, op, Matrix_us = median(times[1, ]), amatrix_us = median(times[2, ]),
               speedup = median(times[1, ] / times[2, ]), wins = sum(times[2, ] < times[1, ]),
               rounds, relative_error = error)
  }))
}

set.seed(22175L)
rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "9"))
stopifnot(rounds > 0L)
sizes <- c(4L, 32L, 128L, 512L, 1024L, if (auto) 1536L)
results <- lapply(sizes, measure, rounds = rounds)
stopifnot(!nrow(amatrix_fallback_log()))
write.csv(do.call(rbind, results), row.names = FALSE)
