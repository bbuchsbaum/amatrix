# Mote bd-01MAW1J1N5PWMXWBMVM17M22BG. No RNG. R 4.5.1 arm64 on macOS,
# Matrix 1.7-3, installed namespace. Repeated initialization attempted to
# assign to locked bindings. The version swap failed on R 4.3.2 x86_64,
# Matrix 1.5-4.1 at build and 1.6-5 at runtime or vice versa. CPU, strict,
# cold dispatch. 2x3 dense and 2x2 sparse doubles, no accelerator required.
test_that("reinitialization leaves loaded Matrix methods in place", {
  skip_if_not_installed("callr")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires installed amatrix")
  expect_true(callr::r(function(lib) {
    options(warn = 2, amatrix.optional_backends = FALSE)
    ns <- loadNamespace("amatrix", lib.loc = lib)
    before <- ns[[".__T__colSums:base"]]
    ns$.onLoad(lib, "amatrix")
    identical(before, ns[[".__T__colSums:base"]])
  }, args = list(dirname(pkg))))
})

test_that("replacing Matrix preserves live methods before, during and after use", {
  other <- Sys.getenv("AMATRIX_OTHER_MATRIX_LIB")
  skip_if_not(file.exists(file.path(other, "Matrix", "DESCRIPTION")),
              "set AMATRIX_OTHER_MATRIX_LIB to an alternate Matrix library")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires installed amatrix")
  script <- testthat::test_path("..", "..", "tools", "check-matrix-runtime.R")
  skip_if_not(file.exists(script), "source tree required")
  cmd <- file.path(R.home("bin"), if (.Platform$OS.type == "windows") "R.exe" else "R")
  result <- suppressWarnings(system2(cmd,
    c("--slave", "--vanilla", "-f", shQuote(script), "--args", shQuote(dirname(pkg)), shQuote(other)),
    stdout = TRUE, stderr = TRUE))
  expect_null(attr(result, "status"), info = paste(result, collapse = "\n"))
})
