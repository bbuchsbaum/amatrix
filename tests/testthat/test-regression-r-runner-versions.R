# Mote bd-01MB0A08FVAE7YSTSNXF7BVMEP. Actions 52469404049, Ubuntu
# 26.04 and Windows x86_64, R 4.3.2 to release. All 42 setup jobs failed
# before CPU strict cold tests. No matrix, seed or GPU required.
test_that("Linux and Windows resolve R builds without the R-hub service", {
  skip_if_not(.Platform$OS.type == "unix")
  dir <- testthat::test_path("..", "..", ".github", "workflows")
  skip_if_not(file.exists(file.path(dir, "matrix-compatibility.yaml")),
              "workflow is only in the source checkout")
  script <- file.path(dir, "matrix-r-version.sh")
  expect_true(file.exists(script))
  if (!file.exists(script)) return(invisible(NULL))
  plan <- function(version, index = '<a href="R-4.6.2-win.exe">Download</a>')
    system2("bash", c(shQuote(script), version), input = index, stdout = TRUE, stderr = FALSE)
  for (version in c("4.3.2", "4.3.3", "4.4.3", "4.5.1", "release")) {
    actual <- plan(version)
    r <- if (version == "release") "4.6.2" else version
    tools <- switch(substr(r, 1L, 3L), "4.3" = 43L, "4.4" = 44L, 45L)
    expect_identical(actual[1], paste0("EXACT_R=", r))
    expect_identical(actual[2], paste0("RTOOLS=", tools))
  }
  for (index in list("", '<a href="https://example.org/R-4.6.2-win.exe">',
                     c('<a href="R-4.6.2-win.exe">', '<a href="R-4.5.1-win.exe">'))) {
    result <- suppressWarnings(plan("release", index))
    expect_true(isTRUE(attr(result, "status") > 0))
  }
})
