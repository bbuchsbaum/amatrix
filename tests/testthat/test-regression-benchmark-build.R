# Mote bd-01MAWEB52MJYVPHSEYAQ8BD2B4. R 4.5.1, aarch64-apple-darwin20.
# CPU double, cold and resident SpMM, seed 1082, 4000x1000 at 5% × 1000x32.
# A clean worker compiled with -O0 even when R_LIBS contained a release build.
# Reproduce the loader mismatch without depending on hardware or elapsed time.
test_that("an explicitly pinned benchmark build cannot silently fall back", {
  helper <- testthat::test_path("..", "..", "tools", "benchmark-helpers.R")
  skip_if_not(file.exists(helper), "benchmark helpers require a source checkout")
  env <- new.env(parent = globalenv())
  sys.source(helper, envir = env)
  withr::local_envvar(c(AMATRIX_BENCHMARK_LIBRARY = withr::local_tempdir()))
  expect_error(env$load_benchmark_amatrix(), "AMATRIX_BENCHMARK_LIBRARY")
})
