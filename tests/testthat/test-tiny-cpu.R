# Compare public dispatch with the installed Matrix implementation. Shapes
# straddle BLAS vector promotions, sparse panel widths and bitset boundaries.
test_that("dense and compressed products preserve labels, shape and storage", {
  set.seed(932L)
  input <- function(m, n, label) {
    x <- matrix(rnorm(m * n), m, n)
    x[abs(x) < 1.4] <- 0
    dimnames(x) <- list(paste0(label, seq_len(m))[seq_len(m)], NULL)
    x
  }
  host <- amatrix_materialize_host
  for (shape in list(c(0, 3, 4), c(2, 0, 3), c(3, 4, 0), c(1, 1, 1),
                     c(3, 2, 7), c(63, 7, 8), c(64, 9, 9), c(65, 5, 17),
                     c(257, 21, 33))) {
    a <- input(shape[1], shape[2], "a")
    b <- input(shape[2], shape[3], "b")
    for (left in list(adgeMatrix, adgCMatrix)) {
      x <- left(a, mode = "exact")
      for (right in list(adgeMatrix, adgCMatrix)) {
        y <- right(b, mode = "exact")
        z <- x %*% y
        ref <- host(x) %*% host(y)
        expect_true(validObject(z))
        expect_equal(as.matrix(z), as.matrix(ref), tolerance = 1e-10)
        expect_identical(is(z, "sparseMatrix"), is(ref, "sparseMatrix"))
      }
      for (f in list(crossprod, tcrossprod)) {
        z <- f(x)
        expect_true(validObject(z))
        # Older Matrix calls DSYRK with lda = 0 on a zero-row dgeMatrix.
        ref <- if (!nrow(x) && is(x, "adgeMatrix") && identical(f, crossprod)) {
          base::crossprod(a)
        } else as.matrix(f(host(x)))
        expect_equal(as.matrix(z), ref, tolerance = 1e-10)
      }
      for (f in list(rowSums, colSums, rowMeans, colMeans)) {
        expect_equal(f(x), f(host(x)), tolerance = 1e-10)
      }
    }
  }
})

test_that("sparse cancellation preserves explicit zeros and canonical CSC slots", {
  a <- sparseMatrix(i = c(1, 2, 1, 3), j = c(1, 1, 2, 2), x = c(2, 0, -2, 1))
  b <- sparseMatrix(i = c(1, 2, 1), j = c(1, 1, 2), x = c(1, 1, 0))
  x <- adgCMatrix(a, mode = "exact")
  y <- adgCMatrix(b, mode = "exact")
  z <- x %*% y
  expected <- a %*% b
  expect_identical(z@p, expected@p)
  expect_identical(z@i, expected@i)
  expect_equal(z@x, expected@x)
  expect_true(validObject(z))
  scaled <- x * 0
  expect_identical(scaled@p, x@p)
  expect_identical(scaled@i, x@i)
  scaled@x[1L] <- 99
  expect_equal(x@x, a@x)
  expect_equal(rowSums(x, sparseResult = TRUE), rowSums(a, sparseResult = TRUE))
})

test_that("summary and scalar operations keep missing-value and recycling rules", {
  x <- matrix(c(NA_real_, NaN, 1, 2, Inf, -Inf, 0, 4), 4, 2,
              dimnames = list(letters[1:4], LETTERS[1:2]))
  for (make in list(adgeMatrix, adgCMatrix)) {
    a <- make(x, mode = "exact")
    h <- amatrix_materialize_host(a)
    for (fun in list(rowSums, colSums, rowMeans, colMeans)) {
      for (remove in c(FALSE, TRUE)) {
        z <- fun(a, na.rm = remove)
        ref <- fun(h, na.rm = remove)
        expect_equal(z, ref)
        expect_identical(is.nan(z), is.nan(ref))
      }
    }
    for (f in list(function(m) 2 * m, function(m) m / 2, function(m) m * Inf,
                   function(m) 3 - m, function(m) m + 1:4)) {
      expect_equal(as.matrix(f(a)), as.matrix(f(h)))
    }
  }
})

test_that("results own distinct identities and never borrow input factors", {
  a <- adgeMatrix(matrix(1:12, 3L), mode = "exact")
  a@factors <- list(test = diag(1))
  attr(a, "user_attribute") <- "private"
  results <- list(a * 2, 2 / a, a + a, a - a, a %*% rep(1, 4),
                  crossprod(a), tcrossprod(a), a[, c(2L, 2L, 1L)])
  ids <- vapply(c(list(a), results), function(z) z@object_id, character(1))
  expect_false(anyDuplicated(ids) > 0L)
  for (z in results) {
    expect_true(validObject(z))
    expect_identical(z@factors, list())
    expect_null(attr(z, "user_attribute"))
    expect_identical(z@finalizer_env$object_id, z@object_id)
    expect_false(identical(z@finalizer_env, a@finalizer_env))
    expect_identical(z@precision, "strict")
  }
  expect_equal(as.matrix(results[[8L]]), as.matrix(a)[, c(2, 2, 1)])
  expect_equal(a[, 3L], as.matrix(a)[, 3L])
  expect_equal(as.matrix(a[, integer()]), as.matrix(a)[, integer()])
})

test_that("only the matrix owning a cached weighted QR is retained for cleanup", {
  key <- local({
    x <- adgeMatrix(cbind(1, 1:6), mode = "exact") * 2
    expect_null(x@finalizer_env$cleanup_token)
    y <- matrix(c(1, 1, 3, 4, 6, 9), ncol = 1)
    fit <- am_wls_fit(x, y, 1:6, method = "qr", cache = TRUE)
    expect_identical(x@finalizer_env$cleanup_token, .amatrix_cleanup_token)
    gc()
    expect_false(is.null(.amatrix_cache_get(fit$cache_key)))
    fit$cache_key
  })
  gc()
  gc()
  expect_null(.amatrix_cache_get(key))
})
