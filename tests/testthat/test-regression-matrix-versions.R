# Mote bd-01MAW1J1N5PWMXWBMVM17M22BG
# Deterministic (no seed), 1x3 CSC by length 0, 1 or 2, CPU strict, cold.
# R 4.3.2, x86_64-apple-darwin20, Matrix 1.5-4.1 and 1.6-1.1.
test_that("left-vector crossprod follows the installed Matrix's one-row rule", {
  x <- adgCMatrix(matrix(c(2, 0, 3), 1, dimnames = list(NULL, letters[1:3])),
                  mode = "exact")
  host <- amatrix_materialize_host(x)
  for (v in list(numeric(), 2, 1:2)) {
    expected <- tryCatch(Matrix::crossprod(v, host), error = identity)
    if (inherits(expected, "error")) {
      expect_error(crossprod(v, x))
    } else {
      actual <- crossprod(v, x)
      expect_s4_class(actual, "aMatrix")
      expect_equal(as.matrix(actual), as.matrix(expected))
    }
  }
})
