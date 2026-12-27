# Check dispatch decisions independently of hardware and timing. The two
# named values are lower bounds on cold SpMV and SpMM respectively. Only
# binary sparse products are eligible for this backend.
test_that("a declared sparse floor avoids cold device probes and respects options", {
  withr::local_options(list(amatrix.test.spmv = NULL, amatrix.test.spmm = NULL))
  b <- amatrix_test_backend()
  calls <- b$calls
  b$supports <- function(op, x, y = NULL) {
    calls$probe <- TRUE
    if (!inherits(x, "adgCMatrix") || op != "matmul") return(FALSE)
    cutoff <- if (NCOL(y) == 1L) getOption("amatrix.test.spmv", 10) else
      getOption("amatrix.test.spmm", 5)
    length(x@x) >= cutoff
  }
  attr(b$supports, "amatrix.sparse_min_nnz") <- c(amatrix.test.spmv = 10, amatrix.test.spmm = 5)
  amatrix_with_test_backend({
    h <- matrix(as.double(1:9), 3)
    m <- Matrix::sparseMatrix(i = 1:3, j = c(3, 1, 2), x = c(2, 4, 9))
    x <- adgeMatrix(h, backend = "sparse_limit", precision = "fast")
    s <- adgCMatrix(m, backend = "sparse_limit", precision = "fast")
    expect_equal(as.matrix(s %*% x), as.matrix(m %*% h))
    expect_equal(as.matrix(x %*% s), as.matrix(h %*% m))
    expect_equal(as.matrix(s %*% s), as.matrix(m %*% m))
    expect_equal(as.matrix(s %*% rep(1, 3)), as.matrix(m %*% rep(1, 3)))
    expect_equal(as.matrix(crossprod(s)), as.matrix(Matrix::crossprod(m)))
    expect_equal(rowSums(s), Matrix::rowSums(m))
    expect_equal(as.matrix(s * 2), as.matrix(m * 2))
    expect_identical((x %*% s)@preferred_backend, "sparse_limit")
    expect_identical((x[, 2:3])@precision, "fast")
    expect_s4_class(.Call(am_cpu_columns, .amatrix_state, x, 2:3, TRUE), "adgeMatrix")
    expect_null(calls$probe)

    withr::with_options(list(amatrix.test.spmv = 0), {
      z <- s %*% rep(1, 3)
      expect_identical(calls$matmul, 1L)
    })
    withr::with_options(list(amatrix.test.spmm = 0), {
      z <- s %*% x
      expect_identical(calls$matmul, 2L)
      expect_null(.Call(am_cpu_product, .amatrix_state, x, s, 0L))
    })
    larger <- adgCMatrix(Matrix::Matrix(h, sparse = TRUE), backend = "sparse_limit",
                         precision = "fast")
    z <- larger %*% x
    expect_identical(calls$matmul, 3L)
    expect_null(.Call(am_cpu_product, .amatrix_state, adgeMatrix(h), s, 0L))
    with_amatrix(policy = "opencl", code = {
      expect_null(.Call(am_cpu_product, .amatrix_state, s, x, 0L))
    })
    b$supports <- function(op, x, y = NULL) TRUE
    amatrix_register_backend("sparse_limit", b, overwrite = TRUE)
    z <- s %*% x
    expect_identical(calls$matmul, 4L)
  }, backend = b, name = "sparse_limit")
})

test_that("a sparse cold floor cannot override a live device binding", {
  calls <- new.env(parent = emptyenv())
  b <- make_recording_backend(calls, supported_ops = "matmul",
    cold_supported_ops = character(), supports_sparse_matmul = TRUE)
  attr(b$supports, "amatrix.sparse_min_nnz") <- c(amatrix.test.spmv = Inf, amatrix.test.spmm = Inf)
  amatrix_with_test_backend({
    h <- matrix(as.double(1:9), 3)
    m <- Matrix::sparseMatrix(i = 1:3, j = c(3, 1, 2), x = c(2, 4, 9))
    x <- adgeMatrix(h, backend = "sparse_limit", precision = "fast")
    s <- adgCMatrix(m, backend = "sparse_limit", precision = "fast")
    .amatrix_prepare_resident_arg(s, "sparse_limit")
    expect_null(.Call(am_cpu_product, .amatrix_state, x, s, 0L))
    expect_null(.Call(am_cpu_product, .amatrix_state, s, x, 0L))
    z <- s %*% x
    expect_equal(as.matrix(z), as.matrix(m %*% h))
    expect_identical(calls$spmm_resident_key, 1L)
    for (obj in list(z, s, x)) amatrix_release_resident(obj)
  }, backend = b, name = "sparse_limit")
})
