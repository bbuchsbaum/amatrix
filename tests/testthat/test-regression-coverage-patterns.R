# Mote bd-01MAW1J1N5PWMXWBMVM17M22BG. Deterministic namespace fixture.
# No matrix or GPU. R 4.5.1 aarch64-apple-darwin20. Version-dependent
# bindings use anchored exportPattern declarations resolved at load time.
test_that("coverage checks include each alternative in a literal export pattern", {
  root <- normalizePath(testthat::test_path("..", ".."))
  sync <- file.path(root, "tools", "sync-coverage-table.R")
  doc <- file.path(root, "planning_docs", "quality-tracking.md")
  skip_if_not(file.exists(sync) && file.exists(doc), "source tree required")
  withr::local_dir(withr::local_tempdir())
  dir.create("planning_docs")
  file.copy(doc, file.path("planning_docs", basename(doc)))
  writeLines('exportPattern("^(expand1|[.]notCovered)$")', "NAMESPACE")
  result <- suppressWarnings(system2(file.path(R.home("bin"), "Rscript"),
    c("--vanilla", shQuote(sync)), stdout = TRUE, stderr = TRUE))
  expect_identical(attr(result, "status"), 1L)
  expect_true(any(grepl("Missing coverage row for exported op(s): .notCovered ", result, fixed = TRUE)))
})
