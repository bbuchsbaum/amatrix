test_that("a Metal host slot keeps the original result through key reuse", {
  skip_if_not(amatrix_metal_native_available(), "Metal GPU unavailable")
  b <- amatrix_metal_backend()
  key <- "metal-host-view"
  on.exit(b$resident_drop(key), add = TRUE)
  h <- matrix(1:35 + 0, 7L)
  b$resident_store(key, h)
  expect_error(b$resident_view(key, rev(dim(h))), "shape")
  first <- b$resident_view(key, dim(h))
  second <- b$resident_view(key, dim(h))
  b$resident_store(key, -h)
  third <- b$resident_view(key, dim(h))
  b$resident_drop(key)
  gc()
  expect_error(b$resident_view(key, dim(h)), "not found")
  expect_null(dim(first))
  expect_identical(first[29L], h[29L])
  expect_identical(unserialize(serialize(second, NULL)), as.vector(h))
  expect_identical(third, -as.vector(h))
  alias <- first
  alias[1L] <- -1
  expect_identical(first, as.vector(h))
})

test_that("automatic Metal chains download only the requested results", {
  skip_if_not(amatrix_metal_native_available(), "Metal GPU unavailable")
  old <- options(amatrix.defer_host = NULL, amatrix.metal.spmm_min_nnz = 1L)
  on.exit(options(old), add = TRUE)
  amatrix_metal_profile_enable(TRUE, reset = TRUE)
  on.exit(amatrix_metal_profile_enable(FALSE), add = TRUE)
  count <- function() amatrix_metal_profile()[["materialize_count"]]
  amatrix::amatrix_with_test_backend({
    s <- Matrix::sparseMatrix(i = 1:4, j = c(4, 1, 2, 3), x = c(1, -2, 3, 5))
    h <- matrix(1:12 + 0, 4L)
    x <- amatrix::adgCMatrix(s, backend = "metal", precision = "fast")
    y <- amatrix::adgeMatrix(h, backend = "metal", precision = "fast")
    p <- x %*% y
    z <- x %*% p
    expect_true(amatrix::amatrix_residency_info(z)$live)
    expect_identical(amatrix_metal_profile()[["spmm_submit_count"]], 2)
    expect_identical(count(), 0)
    expect_identical(length(z@x), length(h))
    expect_identical(count(), 0)
    expect_identical(as.matrix(z), as.matrix(s %*% (s %*% h)))
    expect_identical(count(), 1)
    expect_identical(as.matrix(z), as.matrix(s %*% (s %*% h)))
    expect_identical(count(), 1)
    expect_identical(unserialize(serialize(p@x, NULL)), as.numeric(s %*% h))
    expect_identical(count(), 2)
    for (obj in list(z, p, y, x)) amatrix::amatrix_release_resident(obj)
    expect_identical(as.matrix(p), as.matrix(s %*% h))
  }, backend = amatrix_metal_backend(), name = "metal")
})

test_that("Metal transfers preserve layout across complete and partial strips", {
  skip_if_not(amatrix_metal_native_available(), "Metal GPU unavailable")
  b <- amatrix_metal_backend()
  key <- "metal-transfer"
  on.exit(b$resident_drop(key), add = TRUE)
  for (shape in list(c(3L, 1L), c(17L, 33L), c(2048L, 64L), c(1023L, 137L),
                     c(241L, 987L), c(0L, 7L), c(9L, 0L))) {
    h <- matrix(as.double(seq_len(prod(shape))), shape[1L], shape[2L])
    b$resident_store(key, h)
    expect_identical(b$resident_materialize(key), h)
    expect_identical(b$resident_view(key, shape), as.vector(h))
    b$resident_drop(key)
  }
})

test_that("Metal builds the row index once without disturbing column order", {
  skip_if_not(amatrix_metal_native_available(), "Metal GPU unavailable")
  b <- amatrix_metal_backend()
  amatrix_metal_profile_enable(TRUE, reset = TRUE)
  on.exit(amatrix_metal_profile_enable(FALSE), add = TRUE)
  on.exit({
    b$sparse_resident_drop("rows")
    b$resident_drop("rhs")
    b$resident_drop("out")
  }, add = TRUE)
  set.seed(419)
  for (nnz in c(262144L, 524291L)) {
    # Uneven column ranges and empty rows. Bounded integer values permit
    # an exact check of every output value even at device precision.
    s <- Matrix::rsparsematrix(1027L, 997L, nnz = nnz,
                               rand.x = function(n) sample(-4:4, n, replace = TRUE) + 0)
    s <- rbind(s, Matrix::sparseMatrix(i = integer(), j = integer(), x = double(),
                                       dims = c(2L, ncol(s))))
    expect_length(s@x, nnz)
    amatrix_metal_profile_reset()
    b$sparse_resident_store("rows", s)
    expect_identical(amatrix_metal_profile()[["sparse_upload_count"]], 0)
    uploads <- reuses <- numeric()
    for (trans in c(TRUE, FALSE, FALSE, TRUE)) {
      lhs <- if (trans) Matrix::t(s) else s
      width <- if (nnz == 262144L) 33L else 64L
      h <- matrix(sample(-3:3, ncol(lhs) * width, replace = TRUE) + 0, ncol(lhs))
      b$resident_store("rhs", h)
      value <- b$spmm_resident_key("rows", "rhs", "out", trans)
      expect_identical(value, as.matrix(lhs %*% h))
      uploads <- c(uploads, amatrix_metal_profile()[["sparse_upload_count"]])
      reuses <- c(reuses, amatrix_metal_profile()[["sparse_upload_reuse_count"]])
    }
    # CSC and CSR each upload once, at first use of that orientation.
    expect_identical(uploads, c(1, 2, 2, 2))
    expect_identical(reuses, c(0, 0, 1, 2))
  }
})

test_that("the dense by sparse path supports automatic host reads and eager opt-out", {
  skip_if_not(amatrix_metal_native_available(), "Metal GPU unavailable")
  old <- options(amatrix.metal.spmm_min_nnz = 1L, amatrix.defer_host = NULL)
  on.exit(options(old), add = TRUE)
  amatrix::amatrix_with_test_backend({
    s <- Matrix::sparseMatrix(i = 1:3, j = c(2, 1, 2), x = c(1, -4, 2))
    h <- matrix(1:15 + 0, 5L)
    x <- amatrix::adgeMatrix(h, backend = "metal", precision = "fast")
    y <- amatrix::adgCMatrix(s, backend = "metal", precision = "fast")
    for (option in list(NULL, FALSE)) {
      options(amatrix.defer_host = option)
      z <- x %*% y
      expect_true(amatrix::amatrix_residency_info(z)$live)
      expect_identical(isTRUE(z@finalizer_env$host_view), is.null(option))
      amatrix::amatrix_release_resident(z)
      expect_identical(as.matrix(z), as.matrix(h %*% s))
    }
    amatrix::amatrix_release_resident(x)
    amatrix::amatrix_release_resident(y)
  }, backend = amatrix_metal_backend(), name = "metal")
})
