# Mote bd-01MAZE9PCFCHE1FAKQS181VP2Y. No RNG. Labelled 2x2 general
# dense system with logical, integer, numeric and matrix right hand sides.
# Strict cold CPU. R 4.3.2 x86_64-apple-darwin20, Matrix 1.5-0 and
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
test_that("dense solve dispatch and shape follow the loaded Matrix release", {
  h <- new("dgeMatrix", Dim = c(2L, 2L), x = c(4, 2, 1, 5),
           Dimnames = list(rows = c("u", "v"), cols = c("a", "b")))
  x <- adgeMatrix(h, mode = "exact")
  for (b in list(c(1, 2), 1:2, c(j = 2, k = 3), c(j = TRUE, k = FALSE),
                 as.matrix(h), h, as(h, "CsparseMatrix"))) {
    expected <- solve(h, b)
    actual <- solve(x, b)
    if (inherits(expected, "Matrix")) {
      expect_s4_class(actual, "adgeMatrix")
      expect_true(validObject(actual))
      expect_equal(as.matrix(actual), as.matrix(expected), tolerance = 1e-10)
    } else {
      expect_identical(class(actual), class(expected))
      expect_equal(actual, expected, tolerance = 1e-10)
    }
  }
})
