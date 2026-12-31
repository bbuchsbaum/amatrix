# Mote bd-01MAZMP3XG2A8XA7SXA555P8RT. R 4.5.1 aarch64-apple-darwin20.
# No seed. Cold, fast, 5x3 with 3 stored entries, 1 or 7 output columns.
test_that("sparse calibration counts the actual width of binary products", {
  x <- adgCMatrix(Matrix::sparseMatrix(i = 1:3, j = 3:1, x = 1:3,
                                      dims = c(5, 3)), backend = "cpu", precision = "fast")
  for (width in c(1L, 7L)) {
    args <- list(matmul = matrix(1, 3L, width), crossprod = matrix(1, 5L, width),
                 tcrossprod = matrix(1, width, 3L))
    sig <- if (width == 1L) "spmv:semi_dense" else "spmm:semi_dense"
    for (op in names(args)) {
      expect_identical(.amatrix_dispatch_signature(x, op, args[[op]]), sig)
      expect_identical(.amatrix_dispatch_workload(x, op, args[[op]]), 3 * width)
    }
  }
  for (op in c("crossprod", "tcrossprod")) {
    expect_identical(.amatrix_dispatch_signature(x, op), op)
    expect_identical(.amatrix_dispatch_signature(x, op, x), op)
  }
})
