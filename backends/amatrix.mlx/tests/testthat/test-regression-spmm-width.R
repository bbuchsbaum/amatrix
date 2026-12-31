# Mote bd-01MAZMP3XG2A8XA7SXA555P8RT. R 4.5.1 aarch64-apple-darwin20.
# No seed. MLX, cold fast, 5x3 times the transpose of a 1x3 or 7x3 RHS.
test_that("MLX distinguishes a transposed vector from a block", {
  old <- options(amatrix.mlx.spmv_min_nnz = Inf, amatrix.mlx.spmm_min_nnz = 1L)
  on.exit(options(old))
  x <- amatrix::adgCMatrix(matrix(1, 5, 3), backend = "mlx", precision = "fast")
  b <- amatrix_mlx_backend()
  expect_false(b$supports("tcrossprod", x, matrix(1, 1, 3)))
  expect_true(b$supports("tcrossprod", x, matrix(1, 7, 3)))
  expect_false(b$supports("crossprod", x, matrix(1, 5, 1)))
  expect_true(b$supports("crossprod", x, matrix(1, 5, 7)))
  options(amatrix.mlx.spmm_min_nnz = Inf, amatrix.mlx.spmv_min_nnz = 1L)
  expect_true(b$supports("tcrossprod", x, matrix(1, 1, 3)))
  expect_false(b$supports("tcrossprod", x, matrix(1, 7, 3)))
})
