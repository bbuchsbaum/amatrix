# Mote bd-01MB311PAVS0BC1DVZSSPY9PJV. No RNG. Named 4 x 3 and 3 x 4 inputs.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. Native fast MLX, auto,
# deferred resident input. Every non-omitting margin downloaded the input.
test_that("a shared callback must match installed Matrix and the live driver", {
  withr::local_options(amatrix.optional_backends = FALSE, amatrix.test.force = NULL)
  a <- matrix(c(NA_real_, NaN, Inf, 1, 2, -Inf), 3L)
  ref <- new("dgeMatrix", Dim = dim(a), x = as.vector(a))
  counters <- new.env(parent = emptyenv())
  counters$called <- 0L
  b <- make_recording_backend(counters, "rowSums", precision_modes = "fast")
  b$rowSums_resident <- function(...) rep(NaN, 3L)
  attr(b, "amatrix.fast_probe") <- list(
    available = b$available, precision_modes = b$precision_modes,
    ready = b$available, override = quote(amatrix.test.force)
  )
  attr(b, "amatrix.shared_margin") <- list(
    methods = b["rowSums_resident"],
    reduce = function(...) rep(NaN, 3L),
    reduce_matrix = function(...) {
      counters$called <- counters$called + 1L
      c(NA_real_, NA_real_, NaN)
    }
  )
  amatrix_with_test_backend(local({
    x <- amatrix_bind_resident(adgeMatrix(a, mode = "fast", policy = "auto"), "mlx")
    on.exit(amatrix_release_resident(x), add = TRUE)
    expect_identical(rowSums(x), Matrix::rowSums(ref))
    before <- as.integer(isTRUE(.amatrix_state$nan_as_missing))
    expect_identical(counters$called, before)
    b$rowSums_resident <- function(...) rep(42, 3L)
    amatrix_register_backend("mlx", b, overwrite = TRUE)
    expect_identical(rowSums(x), rep(42, 3L))
    expect_identical(counters$called, before)
  }), backend = b, name = "mlx")
})

test_that("automatic S4 margins handle missing inputs without a full download", {
  skip_if_not_installed("amatrix.mlx")
  withr::local_options(amatrix.mlx.available = NULL)
  skip_if_not(isTRUE(try(amatrix.mlx::amatrix_mlx_is_available(), silent = TRUE)),
              "mlx backend not available")
  old <- amatrix_default_policy()
  on.exit(amatrix_set_default_policy(old), add = TRUE)
  amatrix_set_default_policy("auto")
  # Automatic dispatch needs a positive health probe, even on a usable GPU.
  expect_identical(amatrix_backend_health_probe("mlx")$status, "healthy")
  m <- matrix(c(Inf, -Inf, NaN, 1, -Inf, 2, 3, 4, 0, NA_real_, Inf, 1), 4L,
              dimnames = list(rows = letters[1:4], cols = LETTERS[1:3]))
  for (a in list(m, t(m))) {
    ref <- new("dgeMatrix", Dim = dim(a), Dimnames = dimnames(a), x = as.vector(a))
    h <- resident_handle(adgeMatrix(a, mode = "fast", policy = "auto"), "mlx")
    x <- as_adgeMatrix.resident_handle(h, defer_host = TRUE)
    for (f in list(rowSums, colSums, rowMeans, colMeans)) {
      expect_identical(f(x), f(ref))
      expect_identical(f(x, na.rm = TRUE), f(ref, na.rm = TRUE))
      if (isTRUE(.amatrix_state$nan_as_missing)) expect_null(x@finalizer_env$host_x)
    }
    expect_true(amatrix_release_resident(x))
    expect_identical(as.matrix(x), a)
  }
})
