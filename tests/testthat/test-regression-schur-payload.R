# Mote bd-01MB2NQ4VVRPMW9V30FVS2MS7Z. No RNG. Cold strict CPU.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. A 2 x 2 dgeMatrix
# with a numeric subclass in its x slot. Matrix's Schur method uses
# the doubles directly, without invoking a dim replacement method.
test_that("Schur does not reshape a numeric subclass behind the caller's back", {
  skip_if_not_installed("callr")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires installed amatrix")
  matched <- callr::r(function(lib) {
    options(amatrix.optional_backends = FALSE)
    suppressPackageStartupMessages(library(amatrix, lib.loc = lib))
    setClass("schurNumeric", contains = "numeric", where = globalenv())
    setMethod("dim<-", "schurNumeric", function(x, value) stop("unexpected dim replacement"),
              where = globalenv())
    run <- with_amatrix(keep_classes = TRUE, code = function(x) Schur(x))
    vapply(list(c(3, 1, 2, 4), c(0, 1, -1, 0)), function(v) {
      x <- new("dgeMatrix", Dim = c(2L, 2L), x = new("schurNumeric", v))
      stopifnot(validObject(x))
      expected <- Matrix::Schur(x)
      identical(run(x), expected) && identical(x@x, new("schurNumeric", v))
    }, logical(1L))
  }, args = list(dirname(pkg)))
  expect_identical(matched, c(TRUE, TRUE))
})
