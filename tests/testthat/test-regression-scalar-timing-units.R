# Mote bd-01MB2RBN1XE21TZPZ1QT1BQ9GF. Seed 89257, 2 to 64 square,
# direct strict CPU on host data. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. Preserve numeric microseconds across the CSV round trip.
test_that("scalar timing output can be checked by the paired report", {
  skip_if_not_installed("bench")
  skip_if(packageVersion("Matrix") < "1.6-5")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires installed amatrix")
  path <- testthat::test_path("..", "..", "tools")
  script <- file.path(path, "benchmark-matrix-scalars.R")
  skip_if_not(file.exists(script), "source tree required")
  env <- new.env(parent = globalenv())
  sys.source(file.path(path, "summarize-matrix-setup.R"), envir = env)
  withr::local_envvar(AMATRIX_BENCH_ROUNDS = "1")
  out <- withr::local_tempfile(fileext = ".csv")
  log <- withr::local_tempfile()
  result <- system2(file.path(R.home("bin"), "Rscript"), c("--vanilla", shQuote(script)),
                    stdout = out, stderr = log)
  expect_equal(result, 0L, info = paste(readLines(log), collapse = "\n"))
  expect_equal(nrow(env$summarize_setup(out, "scalars", 1L)), 105L)
})
