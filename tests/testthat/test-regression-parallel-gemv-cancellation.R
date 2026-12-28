# Mote bd-01MAZFS8N7N7Y2DCWSSNVFM1M7. No RNG. 1536-square dense
# matrix and 1536-vector, plus 2048-square, 1301x2083 and 2069x2083
# matrices with matching vectors.
# CPU strict, cold on Accelerate. R 4.5.1
# aarch64-apple-darwin20, Matrix 1.7-3. Column splitting in the initial
# parallel prototype gave 3 where the installed BLAS gave 0.
test_that("a large cancelling pair cannot hide the accumulated prefix", {
  skip_if_not(isTRUE(.amatrix_state$accelerate_narrow), "requires Accelerate on Apple Silicon")
  for (n in c(1536L, 2048L)) {
    m <- matrix(0, n, n)
    m[, 1L] <- 3
    m[, 370L] <- 1e20
    m[, 371L] <- -1e20
    x <- adgeMatrix(m, mode = "exact")
    y <- rep(1, n)
    reference <- as.matrix(amatrix_materialize_host(x) %*% y)
    expect_identical(as.matrix(x %*% y), reference)
    expect_identical(as.matrix(x %*% adgeMatrix(matrix(y), mode = "exact")), reference)
  }
})

test_that("partial row blocks preserve the host order of accumulation", {
  skip_if_not(isTRUE(.amatrix_state$accelerate_narrow), "requires Accelerate on Apple Silicon")
  for (nr in c(1301L, 2069L)) {
    m <- matrix(0, nr, 2083L)
    m[, 1L] <- 3
    m[, 370L] <- 1e20
    m[, 372L] <- -1e20
    x <- adgeMatrix(m, mode = "exact")
    y <- rep(1, ncol(m))
    expect_identical(as.matrix(x %*% y), as.matrix(amatrix_materialize_host(x) %*% y))
  }
})

test_that("single-column products preserve special values and thread limits", {
  skip_if_not(isTRUE(.amatrix_state$accelerate_narrow), "requires Accelerate on Apple Silicon")
  n <- 2048L
  m <- matrix(1, n, n)
  m[c(1L, 512L, 768L, n), 3L] <- c(Inf, NA_real_, NaN, -Inf)
  x <- adgeMatrix(m, mode = "exact")
  y <- rep(1, n)
  host <- amatrix_materialize_host(x)
  expect_identical(as.matrix(x %*% y), as.matrix(host %*% y))
  y[3L] <- 0
  expect_identical(as.matrix(x %*% y), as.matrix(host %*% y))
  withr::with_envvar(c(VECLIB_MAXIMUM_THREADS = "1"), {
    expect_identical(as.matrix(x %*% y), as.matrix(host %*% y))
  })
})
