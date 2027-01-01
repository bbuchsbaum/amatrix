# A driver that runs on the host. It checks the contract, not hardware.
.rsvd_driver <- function(worthwhile = NULL) {
  b <- amatrix_test_backend(precision_modes = "fast")
  capabilities <- b$capabilities()
  b$capabilities <- function() unique(c(capabilities, "rsvd"))
  b$is_gpu <- function() TRUE
  b$execution_device <- function(op, path) "gpu"
  b$rsvd <- function(x, k, n_oversamples, n_iter) {
    s <- svd(as.matrix(x), nu = k, nv = k)
    list(u = s$u, d = s$d[seq_len(k)], v = s$v)
  }
  b$rsvd_worthwhile <- worthwhile
  b
}

.rsvd_events <- function(code) {
  events <- amatrix_trace(code)$events
  events[events$op == "rsvd", c("backend", "device", "reason")]
}

test_that("am_rsvd records where it ran and keeps to strict and CPU requests", {
  withr::local_options(amatrix.optional_backends = FALSE)
  x <- matrix(as.double((1:80 * 7) %% 11), 10)
  amatrix_with_test_backend({
    X <- adgeMatrix(x, precision = "fast", preferred_backend = "amatrix_test")
    expect_identical(.rsvd_events(am_rsvd(X, k = 2L))$device, "gpu")
    fit <- with_amatrix(policy = "gpu-required", precision = "fast", code = am_rsvd(X, k = 2L))
    expect_equal(fit$d, svd(x)$d[1:2])

    strict <- .rsvd_events(with_amatrix(precision = "strict", code = am_rsvd(X, k = 2L)))
    expect_identical(strict$backend, "cpu")
    expect_identical(strict$reason, "strict block")
    strict <- .rsvd_events(with_amatrix(
      precision = "strict", code = am_svd_factor(X, k = 2L, method = "rsvd")
    ))
    expect_identical(strict$backend, "cpu")

    pinned <- adgeMatrix(x, precision = "fast", preferred_backend = "amatrix_test", policy = "cpu")
    expect_identical(.rsvd_events(am_rsvd(pinned, k = 2L))$backend, "cpu")
    expect_identical(.rsvd_events(am_rsvd(x, k = 2L))$backend, "cpu")
  }, backend = .rsvd_driver())
})

test_that("a backend can leave small problems to the CPU, except when required", {
  withr::local_options(amatrix.optional_backends = FALSE)
  x <- matrix(as.double((1:80 * 7) %% 11), 10)
  widths <- numeric()
  amatrix_with_test_backend({
    X <- adgeMatrix(x, precision = "fast", preferred_backend = "amatrix_test")
    expect_identical(.rsvd_events(am_rsvd(X, k = 2L, n_oversamples = 3L))$backend, "cpu")
    expect_identical(.rsvd_events(am_rsvd(X, k = 2L))$backend, "cpu")
    # The sketch is never wider than the matrix.
    expect_equal(widths, c(5, 8))
    required <- .rsvd_events(with_amatrix(
      policy = "gpu-required", precision = "fast", code = am_rsvd(X, k = 2L)
    ))
    expect_identical(required$device, "gpu")
  }, backend = .rsvd_driver(function(x, width) {
    widths <<- c(widths, width)
    FALSE
  }))
})
