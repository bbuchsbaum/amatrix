# Mote bd-01MAV087ZNMX53FCVW0VBSB3BE
# No seed or matrix. CPU cold CLI, R 4.5.1 aarch64-apple-darwin20.
# --help launched the entire benchmark including hardware probes.
test_that("direct benchmark help exits before initializing workers", {
  root <- testthat::test_path("..", "..")
  cli <- file.path(root, "tools", "benchmark-regression-cli.R")
  skip_if_not(file.exists(cli), "source checkout required")
  # Limit work on regression. No real suite should ever be scheduled.
  output <- suppressWarnings(system2(file.path(R.home("bin"), "Rscript"),
    c(shQuote(cli), "--help", "--suites=none", "--backends=cpu",
      shQuote(paste0("--output-dir=", tempfile()))),
    stdout = TRUE, stderr = TRUE))
  expect_true(any(grepl("Preferred entry point:", output, fixed = TRUE)))
  expect_false(any(grepl("Running canonical benchmark", output, fixed = TRUE)))
  expect_null(attr(output, "status"))
})
