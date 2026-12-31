# Mote bd-01MB1GHYG4EB2BQPTFFKSKABVZ. No RNG. R 4.5.1 aarch64-apple-darwin20.
# CPU strict, cold 4 x 4 synthetic timing. A 520266d installed-library run
# was labelled with the checkout's later HEAD when the last worker exited.
test_that("benchmark history identifies the installed build, independently of HEAD", {
  path <- testthat::test_path("..", "..", "tools", "benchmark-helpers.R")
  skip_if_not(file.exists(path), "source tree required")
  tmp <- withr::local_tempdir()
  withr::local_envvar(c(AMATRIX_BENCHMARK_LIBRARY = tmp, AMATRIX_BENCHMARK_GIT_SHA = "520266d"))
  ctx <- new.env(parent = globalenv())
  sys.source(path, envir = ctx)
  dest <- file.path(tmp, "history.csv")
  row <- data.frame(op = "matmul", size_label = "tiny", requested_backend = "cpu",
                    variant = "cold", median_ms = 0.05, sd_ms = 0.01, n_reps = 7L)
  ctx$append_benchmark_history(row, dest)
  Sys.unsetenv("AMATRIX_BENCHMARK_GIT_SHA")
  ctx$append_benchmark_history(row, dest)
  expect_identical(read.csv(dest)$git_sha, c("520266d", "unknown"))
  Sys.setenv(AMATRIX_BENCHMARK_GIT_SHA = "other-checkout")
  expect_error(ctx$.benchmark_git_sha(), "AMATRIX_BENCHMARK_GIT_SHA")
})
