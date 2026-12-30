# Mote bd-01MB2VVR2WGFAQMAMPGG8Y7QM2. No RNG. Fixed 3 x 2, native fast MLX.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. A write through a
# resident handle updates the matrix alias, including after release.
test_that("scalar writes keep NA distinct from arithmetic NaN in matrix aliases", {
  skip_if_not_installed("amatrix.mlx")
  skip_if_not(isTRUE(try(amatrix.mlx::amatrix_mlx_is_available(), silent = TRUE)),
              "mlx backend not available")
  for (defer in c(TRUE, FALSE)) {
    m <- matrix(c(NA_real_, NaN, 0, Inf, 1, -1), 3L)
    h <- resident_handle(m, "mlx")
    x <- as_adgeMatrix.resident_handle(h, defer_host = defer)
    h <- resident_handle(x, "mlx")
    for (op in c("*", "+")) {
      am_ewise_inplace(h, 0, op)
      m <- get(op)(m, 0)
      expect_identical(as.matrix(h), m)
      expect_identical(as.matrix(is.nan(x)), is.nan(m))
    }
    expect_true(amatrix_release_resident(x))
    expect_identical(as.matrix(x), m)
  }
})
