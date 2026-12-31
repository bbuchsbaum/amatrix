# Mote bd-01MAZHK35T4EE9ZEYV7SPZKFTE. No RNG. 3x3 CSC, 3x2 dense RHS.
# Recording sparse backend, fast precision, cold and resident operands.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
test_that("a failed sparse product cannot return a released output", {
  calls <- new.env(parent = emptyenv())
  b <- make_recording_backend(calls, supports_sparse_matmul = TRUE, precision_modes = "fast")
  saved <- b$spmm_resident_key
  b$spmm_resident_key <- function(sp_key, y_key, out_key, trans_lhs = FALSE, defer = FALSE) {
    calls$key <- out_key
    saved(sp_key, y_key, out_key)
    stop("device error after allocation")
  }
  amatrix_with_test_backend({
    s <- sparseMatrix(i = 1:3, j = c(3, 1, 2), x = c(2, 4, 9))
    h <- matrix(1:6 + 0, 3L)
    x <- adgCMatrix(s, backend = "broken_spmm", precision = "fast")
    y <- adgeMatrix(h, backend = "broken_spmm", precision = "fast")
    for (defer in c(FALSE, TRUE)) {
      z <- withr::with_options(list(amatrix.defer_host = defer), x %*% y)
      expect_false(b$resident_has(calls$key))
      expect_true(amatrix_residency_info(x)$live)
      expect_true(amatrix_residency_info(y)$live)
      expect_equal(as.matrix(z), as.matrix(s %*% h))
    }
    expect_identical(calls$spmm_resident, 2L)
    for (obj in list(x, y, z)) amatrix_release_resident(obj)
  }, backend = b, name = "broken_spmm")
})

test_that("a successful deferred sparse transpose product runs just once", {
  withr::local_options(list(amatrix.defer_host = TRUE))
  calls <- new.env(parent = emptyenv())
  ops <- c("matmul", "crossprod", "tcrossprod")
  b <- make_recording_backend(calls, supported_ops = ops,
                              supports_sparse_ops = ops, precision_modes = "fast")
  saved <- b$spmm_resident_key
  b$spmm_resident_key <- function(sp_key, y_key, out_key, trans_lhs = FALSE, defer = FALSE) {
    value <- saved(sp_key, y_key, out_key, trans_lhs)
    if (!defer) value
  }
  amatrix_with_test_backend({
    s <- sparseMatrix(i = 1:3, j = c(3, 1, 2), x = c(2, 4, 9))
    h <- matrix(1:6 + 0, 3L)
    x <- adgCMatrix(s, backend = "defer_spmm", precision = "fast")
    y <- adgeMatrix(h, backend = "defer_spmm", precision = "fast")
    yt <- adgeMatrix(t(h), backend = "defer_spmm", precision = "fast")
    a <- crossprod(x, y)
    b_out <- tcrossprod(x, yt)
    expect_null(calls$spmm_resident)
    expect_identical(calls$spmm_resident_key, 2L)
    expect_true(amatrix_residency_info(a)$live)
    expect_true(amatrix_residency_info(b_out)$live)
    expect_equal(as.matrix(a), as.matrix(crossprod(s, h)))
    expect_equal(as.matrix(b_out), as.matrix(tcrossprod(s, t(h))))
    for (obj in list(x, y, yt, a, b_out)) amatrix_release_resident(obj)
  }, backend = b, name = "defer_spmm")
})
