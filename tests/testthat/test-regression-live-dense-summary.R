# Mote bd-01MB2SQ0Z4BKQXQDJJE3E4JMWF. Literal 2 x 2 and 16 x 16 matrices, no RNG.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3, strict CPU.
# Direct S4 calls on a cold host, then with the methods already selected.
test_that("live summary methods see the caller's original arguments", {
  skip_if_not_installed("callr")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires installed amatrix")
  seen <- callr::r(function(lib) {
    options(amatrix.optional_backends = FALSE)
    suppressPackageStartupMessages(library(amatrix, lib.loc = lib))
    h <- new("dgeMatrix", Dim = c(2L, 2L), x = c(1, 0, 3, 4))
    x <- adgeMatrix(h, mode = "exact")
    run <- function(z) list(mean(z), sum(z), anyNA(z), Matrix::nnzero(z),
                            anyNA(z, recursive = FALSE), Matrix::nnzero(z, na.counted = NA))
    for (i in 1:2) stopifnot(identical(run(x), run(h)))
    large <- adgeMatrix(matrix(0.5, 16L, 16L), mode = "exact")
    for (i in 1:24) rep(large, 2L)
    setMethod("rep", "dgeMatrix", function(x, ...) 711L, where = globalenv())
    for (z in list(h, x, large))
      stopifnot(identical(rep(z, stop("forced an unused repeat count")), 711L))
    setMethod("mean", "dgeMatrix", function(x, ...) 712L, where = globalenv())
    setMethod("Summary", "dgeMatrix", function(x, ..., na.rm = FALSE) 713L,
              where = globalenv())
    setMethod("nnzero", "dgeMatrix", function(x, na.counted = NA) missing(na.counted),
              where = globalenv())
    setMethod("anyNA", "dgeMatrix", function(x, recursive = FALSE) missing(recursive),
              where = globalenv())
    setMethod("is.na", "dgeMatrix", function(x) 714L, where = globalenv())
    stopifnot(identical(mean(x, na.rm = stop("forced an unused argument")), 712L))
    expected <- c(run(h), list(is.na(h)))
    stopifnot(identical(expected, list(712L, 713L, TRUE, TRUE, FALSE, FALSE, 714L)))
    unlist(Map(identical, c(run(x), list(is.na(x))), expected))
  }, args = list(dirname(pkg)))
  expect_identical(seen, rep(TRUE, 7L))
})
