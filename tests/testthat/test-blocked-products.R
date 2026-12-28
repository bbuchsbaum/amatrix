test_that("portable double products cover tile, panel and transpose boundaries", {
  old <- .amatrix_state$host_blas_class
  on.exit(.amatrix_state$host_blas_class <- old)
  .amatrix_state$host_blas_class <- "reference"
  withr::local_options(list(amatrix.host_blas = NULL))
  set.seed(5017L)
  make <- function(m) adgeMatrix(m, mode = "exact")
  check <- function(a, b) {
    expect_true(validObject(a))
    expect_equal(as.matrix(a), as.matrix(b), tolerance = 1e-10)
  }
  for (dims in list(c(31, 33, 32), c(32, 32, 32), c(36, 33, 64), c(37, 41, 43),
                    c(127, 128, 129), c(129, 131, 133), c(139, 257, 132))) {
    m <- dims[1L]
    k <- dims[2L]
    n <- dims[3L]
    a <- matrix(rnorm(m * k), m, dimnames = list(as.character(seq_len(m)), NULL))
    b <- matrix(rnorm(k * n), k, dimnames = list(NULL, as.character(seq_len(n))))
    x <- make(a)
    y <- make(b)
    check(x %*% y, a %*% b)
    if (m == k) check(x %*% x, a %*% a)
    check(crossprod(make(t(a)), y), crossprod(t(a), b))
    check(tcrossprod(x, make(t(b))), tcrossprod(a, t(b)))
    g <- crossprod(x)
    check(g %*% y, crossprod(a) %*% b)
    check(g, crossprod(a))
    check(tcrossprod(x), tcrossprod(a))
    expect_identical(as.matrix(x), a)
    expect_identical(as.matrix(y), b)
  }
})

test_that("special values and an optimized BLAS override retain linked BLAS semantics", {
  old <- .amatrix_state$host_blas_class
  on.exit(.amatrix_state$host_blas_class <- old)
  .amatrix_state$host_blas_class <- "reference"
  withr::local_options(list(amatrix.host_blas = NULL))
  make <- function(h) adgeMatrix(h, mode = "exact")
  set.seed(5018L)
  h <- matrix(rnorm(35L * 35L), 35L)
  b <- make(h)
  for (value in c(NA_real_, NaN, Inf, -Inf)) {
    a <- make(replace(h, length(h), value))
    calc <- function() lapply(list(a %*% b, b %*% a, crossprod(a), tcrossprod(a)), as.matrix)
    expect_identical(calc(), withr::with_options(list(amatrix.host_blas = "optimized"), calc()))
  }
})
