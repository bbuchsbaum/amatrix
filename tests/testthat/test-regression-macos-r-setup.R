# Mote bd-01MB09EYYJF0AD9HWZ6HFXFHS4, Actions run 52466692705.
# macOS ARM64 runners, R 4.3.3, 4.5.1 and release. Setup failed before
# the cold CPU strict tests. No input, dimensions, seed or GPU involved.
test_that("the macOS job can select official installers without the version service", {
  skip_if_not(.Platform$OS.type == "unix")
  dir <- testthat::test_path("..", "..", ".github", "workflows")
  skip_if_not(file.exists(file.path(dir, "matrix-compatibility.yaml")),
              "workflow is only in the source checkout")
  script <- file.path(dir, "macos-r-packages.sh")
  expect_true(file.exists(script))
  if (!file.exists(script)) return(invisible(NULL))
  for (v in c("4.3.2", "4.3.3", "4.4.3", "4.5.1", "release")) {
    index <- '<a href="sonoma-arm64/base/R-4.6.2-arm64.pkg">R package</a>'
    plan <- system2("bash", c(shQuote(script), v), input = index, stdout = TRUE)
    version <- if (v == "release") "4.6.2" else v
    archive <- if (v == "release") "sonoma" else "big-sur"
    compiler <- if (v %in% c("4.3.2", "4.3.3", "4.4.3")) "12.2" else "14.2"
    expect_identical(plan, c(
      sprintf("https://cran.r-project.org/bin/macosx/%s-arm64/base/R-%s-arm64.pkg",
              archive, version),
      sprintf("https://mac.r-project.org/tools/gfortran-%s-universal.pkg", compiler)
    ))
  }
})
