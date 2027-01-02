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

test_that("am_svd_factor keeps strict blocks and CPU matrices off the device", {
  withr::local_options(
    amatrix.optional_backends = FALSE,
    amatrix.svd_factor.rsvd_min_dim = 20L, amatrix.svd_factor.subspace_min_dim = 20L
  )
  set.seed(1)
  x <- matrix(rnorm(40 * 30), 40)
  wrap <- function(...) {
    adgeMatrix(x, precision = "fast", preferred_backend = "amatrix_test", ...)
  }
  ran_on <- function(code) unique(amatrix_trace(code)$events$device)
  amatrix_with_test_backend({
    for (method in c("auto", "rsvd", "subspace")) for (k in c(2L, 9L)) {
      case <- paste(method, k)
      fit <- NULL
      seen <- ran_on(with_amatrix(
        precision = "strict", code = fit <- am_svd_factor(wrap(), k = k, method = method)
      ))
      expect_false("gpu" %in% seen, label = case)
      expect_identical(fit@backend, "cpu", label = case)
      expect_false("gpu" %in% ran_on(
        am_svd_factor(wrap(policy = "cpu"), k = k, method = method)
      ), label = case)
      # The same call outside the block does use the device.
      expect_true("gpu" %in% ran_on(am_svd_factor(wrap(), k = k, method = method)), label = case)
    }
  }, backend = .rsvd_driver())
})

test_that("a saved factor is not shared between strict and fast calls", {
  withr::local_options(amatrix.optional_backends = FALSE)
  x <- matrix(as.double((1:80 * 7) %% 11), 10)
  amatrix_with_test_backend({
    for (method in c("rsvd", "subspace")) {
      fit <- function(X) am_svd_factor(X, k = 2L, method = method)
      wrap <- function() adgeMatrix(x, precision = "fast", preferred_backend = "amatrix_test")
      X <- wrap()
      expect_identical(fit(X)@backend, "amatrix_test")
      expect_identical(with_amatrix(precision = "strict", code = fit(X))@backend, "cpu")
      X <- wrap()
      expect_identical(with_amatrix(precision = "strict", code = fit(X))@backend, "cpu")
      expect_identical(fit(X)@backend, "amatrix_test")
      # Needs the work to run now, not a saved result.
      expect_no_error(with_amatrix(policy = "gpu-required", precision = "fast", code = fit(X)))
    }
  }, backend = .rsvd_driver())
})

test_that("am_rsvd checks its arguments and always returns matrices", {
  x <- matrix(as.double((1:80 * 7) %% 11), 10)
  fit <- am_rsvd(x, k = 1L)
  expect_identical(dim(fit$u), c(10L, 1L))
  expect_identical(dim(fit$v), c(8L, 1L))
  for (bad in list(-1L, NA, 1:2)) {
    expect_error(am_rsvd(x, k = 2L, n_oversamples = bad), "n_oversamples must be")
    expect_error(am_rsvd(x, k = 2L, n_iter = bad), "n_iter must be")
  }
  expect_no_warning(fit <- am_rsvd(x, k = 2L, n_oversamples = .Machine$integer.max))
  expect_equal(fit$d, svd(x)$d[1:2], tolerance = 1e-6)
})
