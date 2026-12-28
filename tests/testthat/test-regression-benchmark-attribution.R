# Mote bd-01MAYSDZ2ZHKZ086VHMWDY5F3Y. R 4.5.1 aarch64-apple-darwin20.
# Harness seeds 1 to 5. Dense 520 x 3, cold CPU double, 512-row distance
# sample and a fast recording backend supporting QR but not matmul.
.attribution_harness <- function(n) {
  tools <- testthat::test_path("..", "..", "tools")
  script <- file.path(tools, "benchmark-regression.R")
  skip_if_not(file.exists(script), "benchmark scripts require a source checkout")
  env <- new.env(parent = globalenv())
  withr::local_options(amatrix.benchmark_regression.autorun = FALSE)
  sys.source(file.path(tools, "benchmark-helpers.R"), envir = env)
  sys.source(script, envir = env)
  env$dense_sizes <- function() list(tiny = list(n = n, p = 3L, sink_n = 8L))
  env$benchmark_time_ms <- function(fn, reps = 7L, warmup = 1L) {
    fn()
    list(median = 1, mean = 1, sd = 0, p05 = 1, p95 = 1, n_reps = 1L, samples = 1)
  }
  env
}

test_that("canonical benchmarks probe the operation and shape that run", {
  env <- .attribution_harness(520L)
  d <- env$run_dense_case("cpu", "dist", "tiny", "cold")
  expect_identical(d$dispatch_probe_op, "tcrossprod")
  expect_identical(d$nrow, 512L)
  count <- new.env(parent = emptyenv())
  qr_only <- make_recording_backend(count, supported_ops = "qr", precision_modes = "fast")
  with_registered_backend("probe_qr", qr_only, {
    fit <- env$run_dense_case("probe_qr", "many_lm", "tiny", "cold")
    expect_identical(fit$dispatch_probe_op, "qr")
    expect_identical(fit$status, "ok")
    expect_identical(fit$dispatch_backend, "probe_qr")
    expect_identical(count$qr, 1L)
  })
})

test_that("fused covariance and resident Sinkhorn are not labeled as products", {
  env <- .attribution_harness(8L)
  count <- new.env(parent = emptyenv())
  fused <- make_recording_backend(count, supported_ops = "covariance", precision_modes = "fast")
  fused$covariance <- function(x, center, denom) {
    count$ran <- TRUE
    stats::cov(x)
  }
  with_registered_backend("probe_fused", fused, {
    fit <- env$run_dense_case("probe_fused", "covariance", "tiny", "cold")
    expect_identical(fit$dispatch_probe_op, "covariance")
    expect_identical(fit$status, "ok")
    expect_identical(fit$dispatch_backend, "probe_fused")
    expect_true(isTRUE(count$ran))
  })
  sink <- env$run_dense_case("cpu", "sinkhorn", "tiny", "cold")
  expect_identical(sink$dispatch_probe_op, "sinkhorn")
  expect_identical(sink$dispatch_backend, "cpu")
})
