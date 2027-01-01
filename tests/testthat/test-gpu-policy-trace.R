# Deterministic CPU stand-in exercises the contract, never certifies hardware.
.policy_driver <- function() {
  b <- amatrix_test_backend(ops = "matmul", precision_modes = "fast")
  b$is_gpu <- function() TRUE
  b$execution_device <- function(op, path) if (op == "matmul" && path == "cold") "gpu" else "unknown"
  b$supports <- function(op, x, y = NULL, ignore_size = FALSE) {
    op == "matmul" && (ignore_size || nrow(x) > 16)
  }
  b
}

test_that("trace returns actual completed operations, preserving values and nesting", {
  X <- adgeMatrix(matrix(1:6, 3), mode = "exact")
  count <- 0L
  run <- amatrix_trace({
    count <- count + 1L
    amatrix_trace(crossprod(X))
  })
  expect_identical(count, 1L)
  expect_identical(run$events, run$value$events)
  expect_identical(run$events$op, "crossprod")
  expect_equal(as.matrix(run$value$value), crossprod(matrix(1:6, 3)))
  expect_identical(run$events$device, "cpu")
  expect_identical(amatrix_trace(amatrix_backend_plan(X, "matmul"))$events$op, character())
  expect_error(amatrix_trace(stop("original")), "original")
  expect_null(.amatrix_state$execution)
})

test_that("gpu-required checks participation across a mixed block, not just a plan", {
  withr::local_options(amatrix.optional_backends = FALSE)
  X <- matrix(1:6, 3)
  Y <- diag(2)
  before <- c(amatrix_default_precision(), amatrix_default_policy())
  amatrix_with_test_backend({
    b <- with_amatrix(policy = "gpu", precision = "fast", wrap = c("X", "Y"),
                      code = amatrix_trace(X %*% Y))
    expect_identical(b$events$device, "cpu")
    res <- amatrix_trace(with_amatrix(policy = "gpu-required", precision = "fast",
                                     wrap = c("X", "Y"), code = {
      Z <- X %*% Y
      solve(Y, crossprod(Z))
    }))
    expect_equal(as.matrix(res$value), crossprod(X))
    expect_identical(res$events$op, c("matmul", "crossprod", "solve"))
    expect_identical(res$events$device, c("gpu", "cpu", "cpu"))
    expect_true(all(res$events$success))
    expect_error(with_amatrix(policy = "gpu-required", precision = "strict",
                              code = stop("not evaluated")), "strict precision")
    expect_error(with_amatrix(policy = "gpu-required", precision = "fast",
                              wrap = "X", code = crossprod(X)), "no confirmed GPU operation")
    expect_error(with_amatrix(policy = "gpu-required", precision = "fast",
                              code = stop("original")), "original")
    expect_error(with_amatrix(policy = "gpu-required", precision = "fast",
                              code = NULL), "no confirmed GPU operation")
  }, backend = .policy_driver())
  expect_identical(c(amatrix_default_precision(), amatrix_default_policy()), before)
  expect_null(.amatrix_state$execution)
})

test_that("unconfirmed kernels and runtime failures cannot satisfy gpu-required", {
  withr::local_options(amatrix.optional_backends = FALSE)
  X <- diag(20)
  b <- .policy_driver()
  b$execution_device <- function(op, path) "unknown"
  amatrix_with_test_backend({
    expect_error(with_amatrix(policy = "gpu-required", precision = "fast",
                              wrap = "X", code = X %*% X), "no confirmed GPU operation")
  }, backend = b)
  b <- .policy_driver()
  b$matmul <- function(...) stop("device failed")
  old <- .amatrix_state$fallback_log
  on.exit(.amatrix_state$fallback_log <- old, add = TRUE)
  amatrix_with_test_backend({
    run <- amatrix_trace(with_amatrix(policy = "gpu", precision = "fast",
                                     wrap = "X", code = X %*% X))
    expect_identical(run$events$path, c("fallback", "cold"))
    expect_identical(run$events$success, c(FALSE, TRUE))
    expect_match(run$events$reason[1L], "device failed")
  }, backend = b)
  amatrix_with_test_backend({
    expect_error(with_amatrix(policy = "gpu-required", precision = "fast",
                              wrap = "X", code = X %*% X), "runtime fallback.*device failed")
  }, backend = b)
})

test_that("required preflight checks availability before evaluating code", {
  withr::local_options(amatrix.optional_backends = FALSE)
  evaluated <- FALSE
  expect_error(with_amatrix(policy = "gpu-required", precision = "fast",
                            code = { evaluated <- TRUE }), "no confirmed GPU available")
  expect_false(evaluated)
  expect_null(.amatrix_state$execution)
})

test_that("a strict outer block controls nested fast requests", {
  X <- diag(20)
  amatrix_with_test_backend({
    res <- amatrix_trace(with_amatrix(precision = "strict", code =
      with_amatrix(precision = "fast", policy = "gpu", wrap = "X", code = X %*% X)))
    expect_identical(res$events$device, "cpu")
    expect_identical(res$events$precision, "strict")
    expect_error(with_amatrix(precision = "strict", code =
      with_amatrix(precision = "fast", policy = "gpu-required", code = NULL)),
      "strict precision")
  }, backend = .policy_driver())
})
