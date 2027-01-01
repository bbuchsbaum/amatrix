.rsvd <- getFromNamespace("amatrix_mlx_rsvd", "amatrix.mlx")

.signal <- function(m, n) {
  u <- matrix(rnorm(m * 20L), m)
  v <- matrix(rnorm(n * 20L), n)
  u %*% ((20:1) * t(v)) + matrix(rnorm(m * n), m)
}

.use_native <- function() {
  skip_if_not(amatrix_mlx_native_available(), "mlx native backend not available")
  options(amatrix.mlx.available = TRUE, amatrix.mlx.safe_spectral = FALSE)
}

test_that("vectors match the exact decomposition, not only the values", {
  old <- .use_native()
  on.exit(options(old), add = TRUE)
  set.seed(1)
  # Tall, wide, and square. An earlier version transposed the small factor, so
  # its values were right and its vectors were mixed with one another.
  for (d in list(c(300L, 90L), c(90L, 300L), c(150L, 150L))) {
    x <- .signal(d[1L], d[2L])
    ref <- svd(x, nu = 5L, nv = 5L)
    fit <- .rsvd(x, k = 5L, n_iter = 4L)
    expect_equal(fit$d, ref$d[1:5], tolerance = 1e-5)
    expect_equal(crossprod(fit$u), diag(5), tolerance = 1e-6)
    expect_equal(crossprod(fit$v), diag(5), tolerance = 1e-6)
    expect_equal(abs(diag(crossprod(fit$u, ref$u))), rep(1, 5), tolerance = 1e-5)
    expect_equal(fit$u %*% (fit$d * t(fit$v)), ref$u %*% (ref$d[1:5] * t(ref$v)),
                 tolerance = 1e-4)
  }
})

test_that("rank-deficient, zero, narrow and badly scaled input stays orthonormal", {
  old <- .use_native()
  on.exit(options(old), add = TRUE)
  set.seed(2)
  low <- matrix(rnorm(360L), 120L) %*% matrix(rnorm(180L), 3L)
  for (x in list(low, low * 1e-25, low * 1e25, matrix(0, 50L, 40L))) {
    fit <- .rsvd(x, k = 6L)
    expect_equal(fit$d / max(fit$d, 1e-300), svd(x)$d[1:6] / max(svd(x)$d, 1e-300),
                 tolerance = 1e-5)
    expect_equal(crossprod(fit$u), diag(6), tolerance = 1e-6)
    expect_equal(crossprod(fit$v), diag(6), tolerance = 1e-6)
  }
  one <- matrix(rnorm(100L), ncol = 1L)
  for (x in list(one, t(one))) {
    fit <- .rsvd(x, k = 1L)
    expect_equal(fit$d, sqrt(sum(one^2)), tolerance = 1e-6)
    expect_equal(fit$u %*% (fit$d * t(fit$v)), x, tolerance = 1e-6)
  }
})

test_that("missing, infinite and too large values stop with an error", {
  old <- .use_native()
  on.exit(options(old), add = TRUE)
  x <- matrix(rnorm(2000L), 50L)
  for (bad in c(NA, Inf, 1e60)) {
    y <- x
    y[7L] <- bad
    expect_error(.rsvd(y, k = 3L), "missing values|too large")
  }
})

test_that("set.seed fixes the result and a wrapped matrix is uploaded once", {
  old <- .use_native()
  on.exit(options(old), add = TRUE)
  set.seed(3)
  x <- .signal(200L, 80L)
  X <- amatrix::adgeMatrix(x, preferred_backend = "mlx", precision = "fast")
  set.seed(4)
  first <- .rsvd(X, k = 4L)
  key <- amatrix::amatrix_residency_info(X)$resident_key
  expect_false(is.na(key))
  set.seed(4)
  expect_identical(.rsvd(X, k = 4L), first)
  expect_identical(amatrix::amatrix_residency_info(X)$resident_key, key)
  expect_identical(as.matrix(X), x)

  # A changed matrix must not reuse the old copy.
  X[1L, 1L] <- 1e4
  expect_equal(.rsvd(X, k = 1L)$d, svd(as.matrix(X))$d[1L], tolerance = 1e-5)
})

test_that("small problems go to the CPU and the option changes that", {
  old <- .use_native()
  on.exit(options(old), add = TRUE)
  set.seed(5)
  device <- function(x, k) {
    X <- amatrix::adgeMatrix(x, preferred_backend = "mlx", precision = "fast")
    events <- amatrix::amatrix_trace(amatrix::am_rsvd(X, k = k))$events
    events$device[events$op == "rsvd"]
  }
  small <- .signal(100L, 50L)
  expect_identical(device(small, 3L), "cpu")
  expect_identical(device(.signal(1000L, 600L), 3L), "gpu")
  limit <- options(amatrix.mlx.rsvd_min_work = 0)
  on.exit(options(limit), add = TRUE, after = FALSE)
  expect_identical(device(small, 3L), "gpu")
})

test_that("one vector, no extra columns and no extra passes keep the shape", {
  old <- .use_native()
  on.exit(options(old), add = TRUE)
  set.seed(6)
  x <- .signal(60L, 40L)
  exact <- svd(x)$d
  for (safe in c(FALSE, TRUE)) {
    options(amatrix.mlx.safe_spectral = safe)
    fit <- .rsvd(x, k = 1L)
    expect_identical(dim(fit$u), c(60L, 1L))
    expect_identical(dim(fit$v), c(40L, 1L))
  }
  options(amatrix.mlx.safe_spectral = FALSE)
  # A sketch as wide as the matrix is exact without any passes.
  fit <- .rsvd(x, k = 40L, n_oversamples = 0L, n_iter = 0L)
  expect_equal(fit$d, exact, tolerance = 1e-5)
  expect_equal(fit$u %*% (fit$d * t(fit$v)), x, tolerance = 1e-5)
})

test_that("a plain matrix leaves nothing on the device", {
  old <- .use_native()
  on.exit(options(old), add = TRUE)
  x <- matrix(rnorm(2000L), 50L)
  entries <- function() length(amatrix:::.amatrix_state$residency)
  invisible(gc())
  before <- entries()
  .rsvd(x, k = 3L)
  x[1L] <- NA
  expect_error(.rsvd(x, k = 3L))
  expect_identical(entries(), before)
})
