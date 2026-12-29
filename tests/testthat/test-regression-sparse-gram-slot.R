# Mote bd-01MB04W480JVKYXAAMP7BQ33RQ. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. No seed. Cold strict CPU, 96x96 dense Gram reused as
# the 9216 stored entries of a general 96x192 sparse matrix.
test_that("a symmetric numeric vector in a sparse slot still follows its CSC indices", {
  x <- adgeMatrix(matrix(1, 2L, 96L), mode = "exact")
  s <- new("dgCMatrix", Dim = c(96L, 192L), p = (0L:192L) * 48L,
           i = rep(0L:47L, 192L), x = rep(2, 9216L))
  expected <- rowSums(s)
  s@x <- crossprod(x)@x
  actual <- with_amatrix(keep_classes = TRUE, code = rowSums(s))
  expect_identical(actual, expected)
  s@x <- crossprod(x)@x
  expect_identical(with_amatrix(keep_classes = TRUE, code = colMeans(s)), rep(1, 192L))
})
