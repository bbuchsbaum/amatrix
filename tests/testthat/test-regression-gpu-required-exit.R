# R 4.5.1, aarch64-apple-darwin20. No RNG. Small dense matrices with a CPU
# stand-in driver, so this checks the contract and needs no GPU.
.exit_driver <- function() {
  b <- amatrix_test_backend(ops = "matmul", precision_modes = "fast")
  b$is_gpu <- function() TRUE
  b$execution_device <- function(op, path) if (op == "matmul") "gpu" else "unknown"
  b
}

test_that("leaving a required block early does not skip its check", {
  withr::local_options(amatrix.optional_backends = FALSE)
  X <- diag(4)
  fast <- function(x) adgeMatrix(x, mode = "fast")
  early <- function(work) {
    with_amatrix(policy = "gpu-required", precision = "fast", code = {
      if (work) fast(X) %*% X
      return("early")
    })
    "not reached"
  }
  in_loop <- function(work) {
    for (i in 1) with_amatrix(policy = "gpu-required", precision = "fast", code = {
      if (work) fast(X) %*% X
      break
    })
    "after"
  }
  wrapped <- function() {
    with_amatrix(policy = "gpu-required", precision = "fast", wrap = "X", code = return("early"))
  }
  amatrix_with_test_backend({
    expect_error(early(FALSE), "gpu-required")
    expect_error(in_loop(FALSE), "gpu-required")
    expect_error(wrapped(), "gpu-required")
    # With confirmed work, control flow is unchanged.
    expect_identical(early(TRUE), "early")
    expect_identical(in_loop(TRUE), "after")
    # An error the block handled itself does not excuse it.
    expect_error(with_amatrix(policy = "gpu-required", precision = "fast",
                              code = try(stop("handled"), silent = TRUE)), "gpu-required")
  }, backend = .exit_driver())
  expect_null(.amatrix_state$execution)
  expect_identical(amatrix_default_policy(), "auto")
})

test_that("a required block keeps the message of an error, setup failure or skip", {
  withr::local_options(amatrix.optional_backends = FALSE)
  amatrix_with_test_backend({
    block <- function(...) with_amatrix(policy = "gpu-required", precision = "fast", ...)
    expect_error(block(code = stop("original")), "^original$")
    X <- diag(2)
    expect_error(block(wrap = "X", code = stop("original")), "^original$")
    expect_error(block(wrap = "no_such_input", code = 1), "no_such_input")
    expect_condition(block(code = testthat::skip("no device")), class = "skip")
  }, backend = .exit_driver())
  expect_null(.amatrix_state$execution)
})

test_that("a failed check lists what ran and why it was on the CPU", {
  withr::local_options(amatrix.optional_backends = FALSE)
  X <- diag(4)
  message_of <- function(code) conditionMessage(tryCatch(
    with_amatrix(policy = "gpu-required", precision = "fast", code = code),
    error = identity))
  amatrix_with_test_backend({
    strict <- adgeMatrix(X, mode = "exact")
    pinned <- adgeMatrix(X, mode = "fast", policy = "cpu")
    fast <- adgeMatrix(X, mode = "fast", backend = "amatrix_test")
    expect_match(message_of({ strict %*% X; strict %*% X }), "matmul: cpu (strict input) x2",
                 fixed = TRUE)
    expect_match(message_of(fast %*% strict), "matmul: cpu (strict second input)", fixed = TRUE)
    expect_match(message_of(pinned %*% X), "matmul: cpu (CPU policy)", fixed = TRUE)
    expect_match(message_of(crossprod(fast)), "crossprod: cpu (no suitable GPU kernel",
                 fixed = TRUE)
    expect_match(message_of(sum(1:3)), "No traced operation ran", fixed = TRUE)
    b <- .exit_driver()
    b$execution_device <- function(op, path) "unknown"
    amatrix_with_test_backend(
      expect_match(message_of(fast %*% X), "matmul: amatrix_test, device not confirmed",
                   fixed = TRUE), backend = b)
  }, backend = .exit_driver())
})

test_that("a CPU reason is not carried over to another operation", {
  withr::local_options(amatrix.optional_backends = FALSE)
  pinned <- adgeMatrix(diag(3), mode = "fast", policy = "cpu")
  run <- amatrix_trace({
    try(pinned %*% diag(9), silent = TRUE)
    am_addmm(diag(3), diag(3))
    am_rowargmax(pinned)
    rowMeans(pinned, na.rm = TRUE)
  })
  expect_identical(run$events$op, c("addmm", "rowargmax", "rowMeans"))
  expect_identical(run$events$reason, c(NA, "CPU policy", "CPU policy"))
})

test_that("a strict block does not look for a GPU for a plain matrix", {
  testthat::local_mocked_bindings(.amatrix_gpu_preference = function() stop("looked for a GPU"),
                                  .package = "amatrix")
  x <- matrix(as.double(1:6), 3)
  old <- .amatrix_state$default_policy
  withr::defer(.amatrix_state$default_policy <- old)
  .amatrix_state$default_policy <- "gpu"
  expect_identical(.am_metric_backend_spec(x)$name, "cpu")
})

test_that("a warning caught outside a required block does not hide the failure", {
  withr::local_options(amatrix.optional_backends = FALSE)
  amatrix_with_test_backend({
    expect_error(tryCatch(
      with_amatrix(policy = "gpu-required", precision = "fast", code = warning("note")),
      warning = function(w) "caught"), "gpu-required")
  }, backend = .exit_driver())
  expect_null(.amatrix_state$execution)
})
