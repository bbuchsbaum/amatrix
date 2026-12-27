# Mote bd-01MAW6QEJBNVTR4RAH24ANWP8D. Deterministic NAMESPACE and Markdown
# fixture, no seed, matrix data, backend or precision. R 4.5.1 aarch64-apple-darwin20.
test_that("the sync tool recognizes grouped exports and checks conditional exports", {
  root <- normalizePath(testthat::test_path("..", ".."))
  sync <- file.path(root, "tools", "sync-coverage-table.R")
  doc <- file.path(root, "planning_docs", "quality-tracking.md")
  skip_if_not(file.exists(sync) && file.exists(doc), "source tree required")
  withr::local_dir(withr::local_tempdir())
  dir.create("planning_docs")
  dest <- file.path("planning_docs", basename(doc))
  file.copy(file.path(root, "NAMESPACE"), "NAMESPACE")
  file.copy(doc, dest)
  check <- function() {
    suppressWarnings(system2(file.path(R.home("bin"), "Rscript"),
      c("--vanilla", shQuote(sync)), stdout = TRUE, stderr = TRUE))
  }
  result <- check()
  expect_null(attr(result, "status"), info = paste(result, collapse = "\n"))
  # Neither an incidental mention elsewhere in the row nor the presence
  # of the first alias should excuse a missing conditional export.
  lines <- readLines(dest, warn = FALSE)
  lines <- sub("`expand1`, `expand2` | ○", "`expand1` | ○ `expand2`", lines, fixed = TRUE)
  writeLines(lines, dest)
  result <- check()
  expect_identical(attr(result, "status"), 1L)
  expect_true(any(grepl("Missing coverage row for exported op(s): expand2 ", result, fixed = TRUE)))
})
