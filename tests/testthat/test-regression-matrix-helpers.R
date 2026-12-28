# Mote bd-01MAW1J1N5PWMXWBMVM17M22BG
# Deterministic (no seed), 2 x 3 CSC and a three-element permutation.
# Matrix CPU, strict, cold. R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
test_that("specialized Matrix utilities retain their original bindings", {
  helpers <- c("rowScale", "colScale", "dimScale", "fac2Sparse", "facmul",
               "mat2triplet", "anyDuplicatedT", "qr2rankMatrix", "invPerm",
               "MatrixClass", "T2graph", "graph2T", "formatSparseM", "formatSpMatrix",
               "printSpMatrix", "printSpMatrix2", "abIseq", "abIseq1", "rep2abI",
               "Matrix.Version", "aggregateT", "asUniqueT", "isUniqueT", "expand1",
               "expand2", "asPerm", "invertPerm", "isPerm", "signPerm")
  for (name in intersect(helpers, getNamespaceExports("Matrix"))) {
    expect_identical(getExportedValue("amatrix", name), getExportedValue("Matrix", name))
  }
})

test_that("scaling and sparse coordinate helpers keep Matrix result classes", {
  x <- sparseMatrix(i = c(1, 1, 2), j = 1:3, x = c(2, 4, 6))
  api <- getNamespaceExports("Matrix")
  scales <- c("rowScale", "colScale", "dimScale")
  expect_identical(intersect(scales, getNamespaceExports("amatrix")), intersect(scales, api))
  if ("rowScale" %in% api) expect_identical(rowScale(x, 2:3), Matrix::rowScale(x, 2:3))
  if ("colScale" %in% api) expect_identical(colScale(x, 1:3), Matrix::colScale(x, 1:3))
  if ("dimScale" %in% api) expect_identical(dimScale(x, 2:3, 3:1), Matrix::dimScale(x, 2:3, 3:1))
  expect_identical(mat2triplet(x), Matrix::mat2triplet(x))
  expect_identical(invPerm(c(2L, 3L, 1L)), c(3L, 1L, 2L))
})
