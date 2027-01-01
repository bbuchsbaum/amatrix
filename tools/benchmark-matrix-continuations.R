# Rscript --vanilla -e 'source("tools/benchmark-matrix-continuations.R")'
# Compare Matrix with ordinary class-preserving calls after a single GPU
# opt-in. Each invocation starts with cold inputs and reads the final
# output. Trace a separate preflight so timings contain no instrumentation.
suppressPackageStartupMessages(library(amatrix))
if (!requireNamespace("bench", quietly = TRUE)) stop("Install bench to run this script")
device <- amatrix_use_gpu(quiet = TRUE, precision = "fast")
amatrix_fallback_log_reset()
read_slot <- get("am_force_host", asNamespace("amatrix"))
values <- function(x) if (isS4(x)) x@x else x

continue_product <- function(a, b, y, op) {
  p <- a %*% b
  result <- switch(op,
    scale = p * 3, add = p + p, divide = 2 / p,
    cold_add = p + y, chain = (p + p) * 3 - 2,
    rows = rowSums(p), columns = colMeans(p))
  .Call(read_slot, values(result))
  result
}
accelerated <- with_amatrix(policy = "auto", precision = "fast", keep_classes = TRUE, code = {
  fn <- continue_product
  environment(fn) <- environment()
  fn
})

trace_run <- function(run) {
  if (identical(device, FALSE) || identical(device, "cpu"))
    return(list(result = run(), calls = "cpu"))
  backend <- get(".amatrix_get_backend", asNamespace("amatrix"))(device)
  methods <- c("matmul", "matmul_resident", "ewise", "ewise_resident", "ewise_resident_left",
               "rowSums", "colSums", "rowSums_resident", "colSums_resident")
  calls <- character()
  record <- function(action, name) {
    force(action)
    force(name)
    function(...) {
      calls <<- c(calls, name)
      action(...)
    }
  }
  for (name in intersect(names(backend), methods))
    if (is.function(backend[[name]])) backend[[name]] <- record(backend[[name]], name)
  result <- amatrix_with_test_backend(run(), backend, device)
  list(result = result, calls = if (length(calls)) paste(calls, collapse = "+") else "cpu")
}

measure <- function(n, rounds) {
  make <- function() new("dgeMatrix", Dim = c(n, n), x = runif(n * n, 0.125, 1))
  a <- make()
  b <- make()
  y <- make()
  iterations <- if (n <= 32L) 250L else if (n <= 512L) 12L else if (n <= 1024L) 6L else 3L
  cases <- c("scale", "add", "divide", "cold_add", "chain", "rows", "columns")
  do.call(rbind, lapply(cases, function(op) {
    f <- function() continue_product(a, b, y, op)
    g <- function() accelerated(a, b, y, op)
    ref <- f()
    traced <- trace_run(g)
    error <- 0
    for (z in list(traced$result, g())) {
      stopifnot(identical(class(z), class(ref)), identical(dimnames(z), dimnames(ref)),
                identical(dim(z), dim(ref)), identical(names(z), names(ref)),
                !isS4(z) || validObject(z))
      relative <- sqrt(sum((values(z) - values(ref))^2) / max(sum(values(ref)^2), 1))
      stopifnot(is.finite(relative), relative <= if (traced$calls == "cpu") 1e-10 else 1e-4)
      error <- max(error, relative)
    }
    times <- matrix(0, 2L, rounds)
    for (i in seq_len(rounds)) {
      u <- if (i %% 2L) f else g
      v <- if (i %% 2L) g else f
      t <- bench::mark(u(), v(), iterations = iterations, check = FALSE, memory = FALSE)
      us <- as.numeric(t$median) * 1e6
      times[, i] <- if (i %% 2L) us else rev(us)
    }
    data.frame(n, op, backend = if (traced$calls == "cpu") "cpu" else device,
               calls = traced$calls, Matrix_us = median(times[1, ]),
               amatrix_us = median(times[2, ]), speedup = median(times[1, ] / times[2, ]),
               wins = sum(times[2, ] < times[1, ]), rounds, relative_error = error)
  }))
}

set.seed(56714L)
rounds <- as.integer(Sys.getenv("AMATRIX_BENCH_ROUNDS", "9"))
sizes <- as.integer(strsplit(Sys.getenv("AMATRIX_ROUTE_SIZES", "32,512,1024,1536,2048"), ",")[[1L]])
stopifnot(rounds > 0L, length(sizes) > 0L, all(sizes > 0L))
results <- lapply(sizes, measure, rounds = rounds)
stopifnot(!nrow(amatrix_fallback_log()))
write.csv(do.call(rbind, results), row.names = FALSE)
