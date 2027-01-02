# Mote bd-01MAYT8B7H8FY9S5GQPEYSYD79. R 4.5.1 aarch64-apple-darwin20.
# No seed. 2x2 dense doubles, pinned and cold in fast mode. A backend
# with device reductions, reusable vector keys and in-place broadcasts.
test_that("Sinkhorn leaves a resident argument intact and floors both divisors", {
  count <- new.env(parent = emptyenv())
  backend <- make_recording_backend(count, supported_ops = c("rowSums", "colSums", "broadcast_ewise"))
  store <- backend$resident_store
  read <- backend$resident_materialize
  backend$rowSums_resident <- function(key, ...) base::rowSums(read(key))
  backend$colSums_resident <- function(key, ...) base::colSums(read(key))
  backend$rowSums_resident_key <- function(key, out, ...) store(out, base::rowSums(read(key)))
  backend$colSums_resident_key <- function(key, out, ...) store(out, base::colSums(read(key)))
  backend$broadcast_ewise_resident_inplace_key <- function(key, v, margin, op) {
    store(key, base::sweep(read(key), margin, as.numeric(read(v)), op))
  }
  backend$broadcast_ewise_resident_key <- function(key, v, margin, op, out, ...) {
    store(out, base::sweep(read(key), margin, as.numeric(read(v)), op))
  }
  backend$broadcast_ewise_resident <- function(key, v, margin, op, out, ...) {
    val <- base::sweep(read(key), margin, v, op)
    store(out, val)
    val
  }
  data <- matrix(c(0.02, 0.04, 0.12, 0.09), 2,
                 dimnames = list(c("a", "b"), c("c", "d")))
  name <- "record_balance"
  with_registered_backend(name, backend, {
    x <- adgeMatrix(data, preferred_backend = name, precision = "fast")
    pinned <- as_adgeMatrix.resident_handle(resident_handle(x), defer_host = TRUE)
    input_key <- amatrix:::.amatrix_resident_entry(pinned)$resident_key
    z <- am_sinkhorn(pinned, max_iter = 1L, tol = 0, eps = 2, return_info = TRUE)
    expect_identical(z$backend, name)
    expect_equal(as.matrix(z$result), data / 4, tolerance = 1e-12)
    expect_equal(as.matrix(pinned), data, tolerance = 1e-12)
    expect_equal(read(input_key), data, tolerance = 1e-12)
    expect_true(is.finite(z$row_error) && is.finite(z$col_error))
    expect_equal(z$row_error, max(abs(base::rowSums(data / 4) - 1)))
    expect_equal(z$col_error, max(abs(base::colSums(data / 4) - 1)))
    expect_false(z$converged)
    amatrix_release_resident(z$result)
    expect_true(backend$resident_has(input_key))
    amatrix_release_resident(pinned)
    expect_false(backend$resident_has(input_key))
  })
})

# Same issue and platform. Deterministic, CPU double, cold. A finite 2x2
# can have sums outside double range, and an empty input needs no sweeps.
test_that("Sinkhorn keeps positive support when the first row sums overflow", {
  x <- matrix(1e308, 2, 2)
  expect_equal(as.matrix(am_sinkhorn(x, backend = "cpu", max_iter = 1L)),
               matrix(0.5, 2, 2))
  empty <- matrix(numeric(), 0, 0)
  fit <- expect_silent(am_sinkhorn(empty, backend = "cpu", return_info = TRUE))
  expect_identical(as.matrix(fit$result), empty)
  expect_identical(fit$iterations, 0L)
  expect_identical(c(fit$row_error, fit$col_error), c(0, 0))
  expect_error(am_sinkhorn(x, max_iter = 1.5), "positive integer")
  expect_error(am_sinkhorn(x, check_every = -Inf), "positive integer")
})

test_that("a keyed resident method never receives host statistics by partial matching", {
  backend <- make_recording_backend(new.env(), supported_ops = c("rowSums", "colSums", "broadcast_ewise"))
  keyed <- function(...) stop("used keyed method with host arguments")
  backend$rowSums_resident_key <- backend$colSums_resident_key <- keyed
  backend$broadcast_ewise_resident_inplace_key <- keyed
  backend$broadcast_ewise_resident_key <- keyed
  backend$rowSums_resident <- backend$colSums_resident <- NULL
  backend$broadcast_ewise_resident_inplace <- backend$broadcast_ewise_resident <- NULL
  x <- matrix(c(1, 3, 2, 4), 2)
  with_registered_backend("key_only", backend, {
    h <- resident_handle(x, backend = "key_only")
    expect_equal(am_rh_rowSums(h), c(3, 7))
    expect_equal(am_rh_colSums(h), c(4, 6))
    expect_error(am_sweep_inplace(h, 1L, c(3, 7), "/"), "does not support")
  })
})

# A transparent result must also be readable by Matrix methods that access @x.
# Deterministic 2x2, MLX and OpenCL fast, cold. As above, R 4.5.1 on arm64.
for (target in c("mlx", "opencl")) {
  test_that(paste("default Sinkhorn result on", target, "has readable inherited slots"), {
    specs <- optional_backend_specs()
    spec <- specs[[match(target, vapply(specs, `[[`, character(1), "backend"))]]
    skip_if_backend_package_missing(spec)
    skip_if_not(isTRUE(backend_package_available(spec)), "native backend unavailable")
    withr::local_options(amatrix.defer_host = NULL)
    with_optional_backend_available(spec, {
      ns <- optional_backend_namespace(spec$package)
      get(spec$register_fun, envir = ns, inherits = FALSE)(overwrite = TRUE)
      x <- matrix(c(1, 2, 2, 1), 2)
      z <- am_sinkhorn(x, mode = "fast", backend = target, max_iter = 1L, return_info = TRUE)
      expect_identical(z$backend, target)
      expect_equal(z$result@x, as.double(x / 3), tolerance = 1e-5)
      expect_equal(as.matrix(unserialize(serialize(z$result, NULL))), x / 3, tolerance = 1e-5)
      amatrix_release_resident(z$result)
    })
  })
}

# Densely positive 512 x 512, cold, fast policy. No RNG. Use the session
# preference set by amatrix_use_gpu without requiring any device in CI.
test_that("plain Sinkhorn uses a fast session for substantial work only", {
  counter <- new.env(parent = emptyenv())
  b <- make_recording_backend(counter, supported_ops = c("rowSums", "colSums", "broadcast_ewise"))
  b$rowSums_resident <- function(key, ...) base::rowSums(b$resident_materialize(key))
  b$colSums_resident <- function(key, ...) base::colSums(b$resident_materialize(key))
  b$broadcast_ewise_resident <- function(key, stats, margin, op, out, ...) {
    b$resident_store(out, base::sweep(b$resident_materialize(key), margin, stats, op))
  }
  with_registered_backend("mlx", b, {
    with_amatrix(policy = "mlx", precision = "fast", code = {
      x <- matrix(1, 512L, 512L)
      fit <- am_sinkhorn(x, max_iter = 5L, return_info = TRUE)
      expect_identical(fit$backend, "mlx")
      expect_equal(as.matrix(fit$result), x / 512)
      amatrix_release_resident(fit$result)
      expect_identical(am_sinkhorn(x, mode = "exact", return_info = TRUE)$backend, "cpu")
      expect_identical(am_sinkhorn(x, backend = "cpu", return_info = TRUE)$backend, "cpu")
      expect_identical(am_sinkhorn(matrix(1, 8, 8), return_info = TRUE)$backend, "cpu")
    })
  })
})
