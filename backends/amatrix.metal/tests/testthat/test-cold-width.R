test_that("cold Metal sparse support accounts for the width of the result", {
  old <- options(amatrix.metal.available = TRUE,
                 amatrix.metal.spmv_min_nnz = NULL, amatrix.metal.spmm_min_nnz = NULL)
  on.exit(options(old))
  b <- amatrix_metal_backend()
  x <- amatrix::adgCMatrix(
    Matrix::sparseMatrix(i = rep(seq_len(1000L), 1000L),
                         p = seq.int(0L, 1000000L, 1000L), x = rep(1, 1000000L)),
    backend = "metal", precision = "fast")
  narrow <- matrix(0, 1000L, 16L)
  wide <- matrix(0, 1000L, 64L)
  expect_false(b$supports("matmul", x, rep(1, 1000L)))
  expect_false(b$supports("matmul", x, narrow))
  expect_true(b$supports("matmul", x, wide))
  expect_true(b$supports_resident("matmul", x, narrow))
  expect_false(b$supports("tcrossprod", x, t(narrow)))
  expect_true(b$supports("tcrossprod", x, t(wide)))
  expect_false(b$supports("matmul", x, x))
  expect_false(b$supports_resident("matmul", x, x))
  options(amatrix.metal.spmv_min_nnz = 1L, amatrix.metal.spmm_min_nnz = 1L)
  expect_true(b$supports("matmul", x, rep(1, 1000L)))
  expect_true(b$supports("matmul", x, narrow))
})

test_that("cold sparse products account for packing and rectangular transfers", {
  ok <- function(op, nr, nc, width, nnz) {
    .amatrix_metal_cold_block(op, Matrix::sparseMatrix(i = integer(), j = integer(),
                                                       dims = c(nr, nc)), width, nnz)
  }
  expect_true(ok("matmul", 4096, 4096, 64, 1e6))
  expect_false(ok("matmul", 1024, 4096, 64, 1e6))
  expect_true(ok("matmul", 1024, 4096, 256, 1e6))
  expect_false(ok("crossprod", 2048, 16384, 256, 1e6))
  expect_true(ok("crossprod", 16384, 2048, 256, 1e6))
  expect_false(ok("tcrossprod", 4096, 4096, 128, 5e5))
  expect_true(ok("tcrossprod", 4096, 4096, 256, 5e5))
})
