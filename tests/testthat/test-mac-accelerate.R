# Pretend that R links its reference BLAS. Without the option, large products
# on a Mac call Accelerate. With "reference" they use the portable kernels.
local_reference_blas <- function(env = parent.frame()) {
  old <- .amatrix_state$host_blas_class
  withr::defer(.amatrix_state$host_blas_class <- old, envir = env)
  .amatrix_state$host_blas_class <- "reference"
  withr::local_options(list(amatrix.host_blas = NULL, amatrix.optional_backends = FALSE),
                       .local_envir = env)
}
portable <- function(expr) withr::with_options(list(amatrix.host_blas = "reference"), expr)
products <- function(a, b) {
  make <- function(x) adgeMatrix(x, mode = "exact")
  x <- make(a)
  y <- make(b)
  lapply(list(x %*% y, crossprod(make(t(a)), y), tcrossprod(x, make(t(b))),
              crossprod(x), tcrossprod(x)), as.matrix)
}

test_that("direct Accelerate products agree with the portable kernels", {
  local_reference_blas()
  set.seed(8101L)
  # Output smaller than the inputs, larger than them, and matrix-vector shapes.
  for (d in list(c(32, 32, 32), c(33, 70, 41), c(200, 5, 200), c(200, 200, 5), c(5, 200, 200),
                 c(257, 300, 1), c(1, 300, 257))) {
    a <- matrix(rnorm(d[1L] * d[2L]), d[1L])
    b <- matrix(rnorm(d[2L] * d[3L]), d[2L])
    expect_equal(products(a, b), portable(products(a, b)), tolerance = 1e-10)
  }
})

test_that("non-finite values next to zeros match the BLAS that R links", {
  local_reference_blas()
  set.seed(8102L)
  # Products of finite inputs may differ from the linked BLAS in the last digit.
  check <- function(a, b) {
    got <- products(a, b)
    ref <- withr::with_options(list(amatrix.host_blas = "optimized"), products(a, b))
    for (kind in list(is.na, is.nan, is.infinite)) {
      expect_identical(lapply(got, kind), lapply(ref, kind))
    }
    expect_equal(got, ref, tolerance = 1e-10)
  }
  for (d in list(c(40, 41, 42), c(200, 5, 200), c(200, 200, 5), c(257, 300, 1), c(1, 300, 257))) {
    for (value in c(NA_real_, NaN, Inf, -Inf)) {
      a <- matrix(rnorm(d[1L] * d[2L]), d[1L])
      b <- matrix(rnorm(d[2L] * d[3L]), d[2L])
      left <- replace(a, length(a), value)
      zeros <- b
      zeros[d[2L], ] <- 0
      check(left, zeros)
      right <- replace(b, length(b), value)
      zeros <- a
      zeros[, d[2L]] <- 0
      check(zeros, right)
    }
  }
  # A finite input can still overflow.
  huge <- matrix(1e200, 40L, 40L)
  check(huge, huge)
})

test_that("a forked process doesn't use Accelerate", {
  skip_on_cran()
  skip_on_os("windows")
  local_reference_blas()
  set.seed(8103L)
  a <- matrix(rnorm(300L * 300L), 300L)
  parent <- products(a, a)
  planned <- .amatrix_host_blas_class("matmul")
  expect_identical(.Call(am_uses_accelerate, .amatrix_state), .Call(am_has_accelerate))
  child <- parallel::mclapply(1:2, function(i) {
    list(used = .Call(am_uses_accelerate, .amatrix_state), values = products(a, a),
         planned = .amatrix_host_blas_class("matmul"))
  }, mc.cores = 2L)
  for (result in child) {
    expect_false(result$used)
    # The child inherits the parent's cached rules, so the plan must not change.
    expect_identical(result$planned, planned)
    expect_equal(result$values, parent, tolerance = 1e-10)
  }
})

test_that("the planner treats only products as fast", {
  local_reference_blas()
  expect_identical(.amatrix_host_blas_class(), "reference")
  expect_identical(.amatrix_host_blas_class("solve"), "reference")
  expected <- if (.Call(am_has_accelerate)) "optimized" else "reference"
  for (op in c("matmul", "crossprod", "tcrossprod")) {
    expect_identical(.amatrix_host_blas_class(op), expected)
    expect_identical(portable(.amatrix_host_blas_class(op)), "reference")
  }
  expect_false(portable(.Call(am_uses_accelerate, .amatrix_state)))
  # A calibration saved when these products were slow no longer applies.
  changed <- .amatrix_sys_hash()
  .amatrix_state$host_blas_class <- "optimized"
  expect_identical(changed != .amatrix_sys_hash(), .Call(am_has_accelerate))
})

test_that("Accelerate is found on every Mac", {
  skip_if_not(identical(Sys.info()[["sysname"]], "Darwin"))
  expect_true(.Call(am_has_accelerate))
})
