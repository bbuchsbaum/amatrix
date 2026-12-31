# Mote bd-01MAWFGHEAXVM9GZ99M731YFRR. R 4.5.1 aarch64-apple-darwin20.
# Cold CPU double, deterministic 2x3 input, no seed. A local constructor
# was replaced inside with_amatrix even though ordinary lexical lookup
# and the corresponding scoped operators both honor local functions.
test_that("a wrapped block preserves the caller's Matrix factories", {
  Matrix <- function(data, ...) nrow(data)
  sparseMatrix <- function(i, j, ...) i + j
  rsparsematrix <- function(nrow, ncol, ...) nrow * ncol
  m <- matrix(1:6, 2, 3)
  with_amatrix(policy = "cpu", wrap = TRUE, code = {
    expect_identical(Matrix(m, sparse = FALSE), 2L)
    expect_identical(sparseMatrix(1L, 2L), 3L)
    expect_identical(rsparsematrix(2L, 3L, nnz = 1L), 6L)
    expect_identical(class(Matrix::Matrix(m, sparse = FALSE))[[1L]], "dgeMatrix")
  })
})
