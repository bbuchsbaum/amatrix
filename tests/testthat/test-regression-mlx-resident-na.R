# Mote bd-01MB2T3P444H783XM4QGNN0RH6. No RNG. Literal 3 x 2, FP32 MLX.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. Test the upload and
# readback before any arithmetic, including deferred and released handles.
test_that("unmodified MLX inputs preserve R NA separately from numeric NaN", {
  skip_if_not_installed("amatrix.mlx")
  skip_if_not(isTRUE(try(amatrix.mlx::amatrix_mlx_is_available(), silent = TRUE)),
              "mlx backend not available")
  m <- matrix(c(NA_real_, NaN, -Inf, Inf, 0, -1), 3L)
  ref <- new("dgeMatrix", Dim = dim(m), x = as.vector(m))
  for (defer in c(TRUE, FALSE)) {
    h <- resident_handle(m, "mlx")
    expect_identical(as.matrix(h), m)
    x <- as_adgeMatrix.resident_handle(h, defer_host = defer)
    expect_identical(is.nan(x), is.nan(ref))
    expect_identical(sum(x), sum(ref))
    expect_identical(is.na(x), is.na(ref))
    expect_true(amatrix_release_resident(x))
    expect_identical(as.matrix(x), m)
  }
})
