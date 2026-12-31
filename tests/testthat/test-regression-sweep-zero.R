# Mote bd-01MB2ZXM0GXC1WH06TF3M14WK2. Fixed 3 x 2 input with implicit zeros, no RNG.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. Strict, cold CPU dispatch.
test_that("sweep handles recycling and honors check.margin on a dense wrapper", {
  m <- matrix(as.double(1:6), 3L, dimnames = list(rows = letters[1:3], cols = LETTERS[1:2]))
  x <- adgeMatrix(m, mode = "exact")
  want <- base::sweep(m, 1L, c(2, 4), check.margin = FALSE)
  expect_no_warning(y <- sweep(x, 1L, c(2, 4), check.margin = FALSE))
  expect_s4_class(y, "adgeMatrix")
  expect_identical(as.matrix(y), want)
  expect_warning(z <- sweep(x, 1L, c(2, 4)), "recycle")
  expect_s4_class(z, "adgeMatrix")
  expect_identical(as.matrix(z), want)
  expect_identical(as.matrix(sweep(x, "cols", c(2, 4))), base::sweep(m, "cols", c(2, 4)))
})

test_that("sparse scaling applies non-finite arithmetic to implicit zeros", {
  m <- matrix(c(0, 2, 3, 0, 0, 1), 3L, dimnames = list(rows = letters[1:3], cols = LETTERS[1:2]))
  x <- adgCMatrix(Matrix::Matrix(m, sparse = TRUE), mode = "exact")
  for (axis in 1:2) {
    for (stat in c(NA_real_, NaN, Inf, 0)) {
      v <- rep(2, dim(m)[axis])
      v[1L] <- stat
      for (op in c("*", "/")) {
        want <- base::sweep(m, axis, v, op)
        z <- sweep(x, axis, v, op)
        expect_identical(as.matrix(z), want)
        expect_identical(as.matrix(am_sweep(x, axis, v, op)), want)
        expect_true(validObject(z))
        if (op == "*") {
          scaled <- if (axis == 1L) am_rowscale(x, v) else am_colscale(x, v)
          expect_identical(as.matrix(scaled), want)
        }
      }
    }
  }
  expect_identical(as.matrix(x), m)
})
