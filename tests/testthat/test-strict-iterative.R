# Functions with their own `mode` argument must not override a strict block.

.strict_events <- function(code) {
  events <- suppressWarnings(amatrix_trace(code)$events)
  unique(events$backend)
}

test_that("iterative solvers take their precision from the block or session", {
  for (fn in list(am_irlba, am_irlba_native, am_block_lanczos, am_block_svd, am_sinkhorn)) {
    expect_null(formals(fn)$mode)
  }
  withr::local_options(amatrix.optional_backends = FALSE)
  x <- matrix(as.double((1:80 * 7) %% 11), 10) + 1
  expect_identical(am_sinkhorn(x[1:8, ], max_iter = 2L)@precision, amatrix_default_precision())
  fast <- with_amatrix(precision = "fast", code = am_sinkhorn(x[1:8, ], max_iter = 2L))
  expect_identical(fast@precision, "fast")
})

test_that("strict blocks and CPU matrices keep iterative solvers on the CPU", {
  withr::local_options(amatrix.optional_backends = FALSE)
  x <- matrix(as.double((1:64 * 7) %% 11), 8) + 1
  b <- make_recording_backend(
    new.env(parent = emptyenv()),
    supported_ops = c("matmul", "crossprod", "rowSums", "colSums", "broadcast_ewise")
  )
  b$rowSums_resident <- function(key, ...) base::rowSums(b$resident_materialize(key))
  b$colSums_resident <- function(key, ...) base::colSums(b$resident_materialize(key))
  b$broadcast_ewise_resident <- function(key, stats, margin, op, out, ...) {
    b$resident_store(out, base::sweep(b$resident_materialize(key), margin, stats, op))
  }
  with_registered_backend("amatrix_test", b, {
    X <- adgeMatrix(x, mode = "fast", backend = "amatrix_test")
    pinned <- adgeMatrix(x, mode = "fast", backend = "amatrix_test", policy = "cpu")
    runs <- list(
      lanczos = function(A, ...) am_block_lanczos(A, nv = 2L, n_steps = 2L, ...),
      sinkhorn = function(A, ...) am_sinkhorn(A, max_iter = 2L, ...)
    )
    for (name in names(runs)) {
      run <- runs[[name]]
      expect_true("amatrix_test" %in% .strict_events(run(X)), info = name)
      expect_identical(.strict_events(run(pinned)), "cpu", info = name)
      # Also when a copy is already on the device.
      bound <- amatrix_bind_resident(
        adgeMatrix(x, mode = "fast", backend = "amatrix_test", policy = "cpu"), "amatrix_test")
      expect_identical(.strict_events(run(bound)), "cpu", info = name)
      expect_identical(.strict_events(with_amatrix(precision = "strict", code = run(X))),
                       "cpu", info = name)
      # A strict block also wins over the function's own argument.
      expect_identical(.strict_events(with_amatrix(precision = "strict", code =
        run(x, mode = "fast", backend = "amatrix_test"))), "cpu", info = name)
      expect_true("amatrix_test" %in%
        .strict_events(run(x, mode = "fast", backend = "amatrix_test")), info = name)
    }
  })
})

test_that("am_irlba_native() needs permission for single precision", {
  skip_if_not_installed("irlba")
  x <- matrix(as.double((1:200 * 7) %% 11), 20)
  local_mocked_bindings(.am_af_ok = function() stop("asked for ArrayFire"))
  expect_error(am_irlba_native(x, nv = 2L, mode = "fast"), "asked for ArrayFire")
  quiet <- function(code) suppressWarnings(code)
  expect_silent(fit <- quiet(am_irlba_native(x, nv = 2L, mode = "exact")))
  expect_equal(fit$d, svd(x)$d[1:2], tolerance = 1e-6)
  expect_silent(quiet(with_amatrix(precision = "strict", code =
    am_irlba_native(x, nv = 2L, mode = "fast"))))
})
