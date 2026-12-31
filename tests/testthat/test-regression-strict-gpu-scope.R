# Mote bd-01MB6N5TQ5C4DFNGTKMK9ZTNG9. R 4.5.1 aarch64-apple-darwin20.
# No seed. 2x2 cold, fast-only stand-in and explicit strict block.
test_that("an explicit strict scope bounds pre-existing inputs without altering them", {
  b <- amatrix_test_backend(precision_modes = "fast")
  amatrix_with_test_backend({
    X <- adgeMatrix(diag(2), backend = "amatrix_test", mode = "fast")
    before <- X@object_id
    expect_identical(with_amatrix(precision = "strict", wrap = "X",
      code = X@precision), "strict")
    expect_identical(with_amatrix(precision = "strict",
      code = amatrix_backend_plan(X, "matmul", X)$chosen), "cpu")
    expect_equal(as.matrix(with_amatrix(precision = "strict", code = X %*% X)), diag(2))
    expect_null(b$calls$matmul)
    expect_identical(X@object_id, before)
    expect_identical(X@precision, "fast")
    expect_identical(with_amatrix(wrap = "X", code = X@precision), "fast")
    Y <- adgeMatrix(diag(2), mode = "exact")
    expect_identical(with_amatrix(precision = "fast", wrap = "Y", code = Y@precision), "strict")
    expect_identical(with_amatrix(precision = "fast",
      code = amatrix_backend_plan(X, "matmul", Y)$chosen), "cpu")
  }, backend = b)
})
