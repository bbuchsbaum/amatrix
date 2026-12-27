# Mote bd-01MAWA8M76REVXNR283X8T2EV0. No RNG, 2 x 3, strict CPU, cold.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. S4 generics serialized
# during installation were not identical to the live Matrix generics.
test_that("the scoped methods recognize live Matrix summary generics", {
  rowSums <- Matrix::rowSums
  colSums <- Matrix::colSums
  rowMeans <- Matrix::rowMeans
  colMeans <- Matrix::colMeans
  before <- list(rowSums, colSums, rowMeans, colMeans)
  x <- adgeMatrix(matrix(1:6, 2L), mode = "exact")
  inside <- with_amatrix(wrap = TRUE, code = list(rowSums, colSums, rowMeans, colMeans))
  for (i in seq_along(before)) {
    expect_false(identical(inside[[i]], before[[i]]))
    expect_equal(inside[[i]](x), before[[i]](x))
  }
  expect_identical(list(rowSums, colSums, rowMeans, colMeans), before)
})
