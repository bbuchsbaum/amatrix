# On a Mac, large products call Accelerate unless the option says "reference".
# Everywhere else the two settings run the same portable kernels.
for (setting in list(NULL, "reference")) {
test_that("portable double products cover tile, panel and transpose boundaries", {
  old <- .amatrix_state$host_blas_class
  on.exit(.amatrix_state$host_blas_class <- old)
  .amatrix_state$host_blas_class <- "reference"
  withr::local_options(list(amatrix.host_blas = setting))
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
  withr::local_options(list(amatrix.host_blas = setting))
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

test_that("reference BLAS vector products use the correct stride in both orders", {
  old <- .amatrix_state$host_blas_class
  on.exit(.amatrix_state$host_blas_class <- old)
  .amatrix_state$host_blas_class <- "reference"
  withr::local_options(list(amatrix.host_blas = setting))
  set.seed(45693L)
  products <- function(h, u, v) lapply(list(
    h %*% v, crossprod(h, u), u %*% h, crossprod(u, h), tcrossprod(v, h),
    tcrossprod(h, matrix(v, 1L)), crossprod(h, matrix(u, ncol = 1L))
  ), as.matrix)
  for (m in c(31L, 32L, 33L, 36L, 39L, 257L)) {
    k <- m + 3L
    a <- matrix(rnorm(m * k), m, dimnames = list(paste0("r", seq_len(m)), paste0("c", seq_len(k))))
    x <- adgeMatrix(a, mode = "exact")
    u <- rnorm(m)
    v <- rnorm(k)
    expect_equal(products(x, u, v), products(amatrix_materialize_host(x), u, v),
                 tolerance = 1e-10)
  }
  # Every result must accumulate its own terms from left to right.
  a <- matrix(rep(c(3, 1e20, -1e20, 2, numeric(35)), each = 37L), nrow = 37L)
  x <- adgeMatrix(a, mode = "exact")
  expect_identical(as.numeric(x %*% rep(1, 39)), rep(2, 37))
  expect_identical(as.numeric(crossprod(adgeMatrix(t(a), mode = "exact"), rep(1, 39))),
                   rep(2, 37))
  u <- rep(1, 37)
  v <- rep(1, 39)
  u[3] <- v[4] <- 0
  for (value in c(NA_real_, NaN, Inf, -Inf)) {
    a[3, 4] <- value
    x <- adgeMatrix(a, mode = "exact")
    expect_identical(products(x, u, v),
                     withr::with_options(list(amatrix.host_blas = "optimized"), products(x, u, v)))
  }
})
}
