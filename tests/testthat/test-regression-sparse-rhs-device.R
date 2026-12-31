# Mote bd-01MAWDCMRG6G7T93DDKY0P5X4A. No RNG. 3 x 3 compressed double
# times a 3 x 2 dense block, then another 3 x 3 compressed matrix.
# Fast precision, recording SpMM backend, cold and resident.
# R 4.5.1, aarch64-apple-darwin20.
test_that("a dense RHS device kernel cannot densify sparse-by-sparse products", {
  calls <- new.env(parent = emptyenv())
  ops <- c("matmul", "crossprod", "tcrossprod")
  b <- make_recording_backend(calls, supported_ops = ops,
                              supports_sparse_ops = ops, precision_modes = "fast")
  amatrix_with_test_backend({
    a <- sparseMatrix(i = 1:3, j = c(3, 1, 2), x = c(2, 4, 9))
    x <- adgCMatrix(a, backend = "spmm_only", precision = "fast")
    y <- adgCMatrix(a, backend = "spmm_only", precision = "fast")
    for (op in ops) expect_identical(amatrix_backend_plan(x, op, y)$chosen, "cpu")
    d <- adgeMatrix(matrix(1:6, 3), backend = "spmm_only", precision = "fast")
    z <- x %*% d
    expect_identical(calls$spmm_resident_key, 1L)
    expect_true(amatrix_residency_info(x)$live)
    for (op in ops) expect_identical(amatrix_backend_plan(x, op, y)$chosen, "cpu")
    for (rhs in list(a, y)) {
      for (f in list(`%*%`, crossprod, tcrossprod)) {
        out <- f(x, rhs)
        expect_s4_class(out, "adgCMatrix")
        expect_equal(as.matrix(out), as.matrix(f(a, a)))
      }
    }
    for (f in list(crossprod, tcrossprod)) {
      out <- f(x)
      expect_s4_class(out, "adgCMatrix")
      expect_equal(as.matrix(out), as.matrix(f(a)))
    }
    expect_null(calls$spmm_resident)
    expect_false(amatrix_residency_info(y)$live)
    for (obj in list(z, d, y, x)) amatrix_release_resident(obj)
  }, backend = b, name = "spmm_only")
})
