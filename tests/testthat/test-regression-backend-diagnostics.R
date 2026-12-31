# Mote bd-01MAW8MSBBGA00XXNXB8SVQH4K
# Seed none. The cold/warm 256 x 32 by 32 x 32 fast ArrayFire worker
# failed during launch diagnostics, before allocating either operand.
# R 4.5.1, aarch64-apple-darwin20. No GPU is required to reproduce.
test_that("benchmark diagnostics tolerate unset and multivalued options", {
  tools_dir <- testthat::test_path("..", "..", "tools")
  helper <- file.path(tools_dir, "benchmark-helpers.R")
  skip_if_not(file.exists(helper), "benchmark tools unavailable in installed tests")
  withr::local_options(
    amatrix.benchmark_regression.autorun = FALSE,
    amatrix.enable_arrayfire = NULL,
    amatrix.arrayfire.available = c(TRUE, FALSE)
  )
  ctx <- new.env(parent = globalenv())
  sys.source(helper, envir = ctx)
  sys.source(file.path(tools_dir, "benchmark-regression.R"), envir = ctx)
  # Exercise the real spec without probing an installed GPU driver.
  spec <- ctx$.benchmark_optional_backend_specs(include_arrayfire = TRUE)$arrayfire
  ctx$.benchmark_optional_backend_specs <- function(...) list(diagnostics_only = spec)
  msg <- ctx$format_backend_diagnostics("diagnostics_only")
  expect_length(msg, 1L)
  expect_match(msg, "amatrix.enable_arrayfire=<unset>", fixed = TRUE)
  expect_match(msg, "amatrix.arrayfire.available=TRUE|FALSE", fixed = TRUE)
})
