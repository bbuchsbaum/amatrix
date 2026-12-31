# Mote bd-01MB2M7DSNE9CQF055WKV4Y51P. No RNG. Cold strict CPU.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. A valid 2 x 2
# packed symmetric matrix can store a numeric subclass in its x slot.
# Test the preflight alone. Never send a non-finite pivot to DSPTRF.
test_that("packed factor checks read the doubles seen by LAPACK", {
  skip_if_not_installed("callr")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires installed amatrix")
  checked <- callr::r(function(lib) {
    options(amatrix.optional_backends = FALSE)
    suppressPackageStartupMessages(library(amatrix, lib.loc = lib))
    setClass("packedNumeric", contains = "numeric", where = globalenv())
    setMethod("is.finite", "packedNumeric", function(x) rep(TRUE, length(x)),
              where = globalenv())
    preflight <- get(".amatrix_checked_bk_input", asNamespace("amatrix"))
    vapply(c(NA_real_, NaN, Inf, -Inf), function(value) {
      x <- new("dspMatrix", Dim = c(2L, 2L), x = new("packedNumeric", c(2, value, 2)))
      stopifnot(validObject(x), all(is.finite(x@x)))
      tryCatch({ preflight(x); FALSE },
               error = function(e) grepl("non-finite", conditionMessage(e), fixed = TRUE))
    }, logical(1L))
  }, args = list(dirname(pkg)))
  expect_identical(checked, rep(TRUE, 4L))
})

test_that("packed preflight also protects inherited methods and explicit options", {
  run <- with_amatrix(keep_classes = TRUE, policy = "cpu", precision = "strict",
                      code = function(x) BunchKaufman(x, warnSing = FALSE))
  for (cls in c("dspMatrix", "dppMatrix")) for (u in c("L", "U")) {
    values <- if (u == "L") c(4, 1, 1, 4, 1, 4) else c(4, 1, 4, 1, 1, 4)
    x <- new(cls, Dim = c(3L, 3L), uplo = u, x = values)
    # Keep both fresh inputs independent of Matrix's factor cache.
    ref <- unserialize(serialize(x, NULL))
    expect_identical(run(x), Matrix::BunchKaufman(ref, warnSing = FALSE))
    bad <- new(cls, Dim = x@Dim, uplo = u, x = replace(x@x, 2L, -Inf))
    expect_error(.amatrix_checked_bk_input(bad), "non-finite")
  }
})
