# Mote bd-01MB6N5TQ5C4DFNGTKMK9ZTNG9. R 4.5.1, aarch64-apple-darwin20.
# No RNG. 8x8 identity and 8x1 response, CPU strict cold fast path.
test_that("a successful small CPU solve appears in the trace", {
  X <- adgeMatrix(diag(8), mode = "exact")
  Y <- adgeMatrix(matrix(1:8), mode = "exact")
  res <- amatrix_trace(solve(X, Y))
  expect_equal(as.matrix(res$value), matrix(1:8))
  expect_identical(res$events$op, "solve")
  expect_identical(res$events$device, "cpu")
})
