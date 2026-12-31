# Mote bd-01MB2YC982HX1BVQDPJBAHJ34W. Fixed 3 x 2 matrices, no RNG.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3, native fast MLX.
# Writes to a resident alias discarded both missing-value maps.
test_that("binary resident writes keep NA distinct from NaN in both aliases", {
  skip_if_not_installed("amatrix.mlx")
  skip_if_not(isTRUE(try(amatrix.mlx::amatrix_mlx_is_available(), silent = TRUE)),
              "mlx backend not available")
  a <- matrix(c(NA_real_, NaN, 1, 2, NA_real_, NaN), 3L)
  b <- matrix(c(2, 3, NA_real_, NaN, NaN, NA_real_), 3L)
  for (defer in c(FALSE, TRUE)) {
    for (op in c("+", "-", "*", "/")) {
      x <- as_adgeMatrix.resident_handle(resident_handle(a, "mlx"), defer_host = defer)
      h <- resident_handle(x, "mlx")
      rhs <- resident_handle(b, "mlx")
      am_ewise_inplace(h, rhs, op)
      expected <- get(op)(a, b)
      expect_identical(as.matrix(h), expected)
      expect_identical(as.matrix(rhs), b)
      expect_identical(as.matrix(is.nan(x)), is.nan(expected))
      expect_true(amatrix_release_resident(x))
      expect_identical(as.matrix(x), expected)
    }
  }
})
