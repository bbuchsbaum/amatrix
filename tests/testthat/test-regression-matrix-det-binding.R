# Mote bd-01MAWGB236G7JDY1FSV2P66YJA. R 4.5.1 aarch64-apple-darwin20.
# CPU double, cold 2x2 general dense and compressed inputs, no random seed.
# A separate det generic masked Matrix's function in the reverse attach order.
test_that("Matrix's det binding serves both ordinary and wrapped operands", {
  expect_identical(amatrix::det, Matrix::det)
  x <- matrix(c(4, 3, 1, 2), 2L)
  for (sparse in c(FALSE, TRUE)) {
    original <- Matrix::Matrix(x, sparse = sparse)
    wrapped <- if (sparse) adgCMatrix(original, mode = "exact") else adgeMatrix(original, mode = "exact")
    expect_identical(amatrix::det(original), Matrix::det(original))
    expect_equal(amatrix::det(wrapped), base::det(x), tolerance = 1e-10)
  }
  expect_equal(base::det(adgeMatrix(x, mode = "exact")), base::det(x), tolerance = 1e-10)
})
