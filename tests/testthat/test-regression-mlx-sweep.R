# Mote bd-01MB2Z6G1R776D2B9D1W3J5XVB. Seed 35279, fixed 3 x 2 and 1 x 2 inputs.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. Native fast MLX,
# resident eager and deferred. The failure cleanup uses a strict mock.
test_that("sweep rejects incompatible writes before replacing a resident buffer", {
  b <- make_recording_backend(new.env(parent = emptyenv()), "broadcast_ewise")
  calls <- 0L
  b$broadcast_ewise_resident_inplace <- function(...) {
    calls <<- calls + 1L
    stop("unexpected invocation")
  }
  with_registered_backend("sweep_check", b, {
    m <- matrix(c(1, 2), 1L)
    h <- resident_handle(m, "sweep_check")
    expect_error(am_sweep_inplace(h, 1L, 1:3), "STATS")
    expect_error(am_sweep_inplace(h, 2L, numeric()), "STATS")
    for (axis in list(3L, NA_integer_, 1:2, 1.5, NULL))
      expect_error(am_sweep_inplace(h, axis, 1), "MARGIN")
    expect_identical(calls, 0L)
    expect_identical(as.matrix(h), m)
  })
})

test_that("a failed sweep drops its temporary input and partial output", {
  b <- make_recording_backend(new.env(parent = emptyenv()), "broadcast_ewise")
  keys <- character()
  b$broadcast_ewise_resident <- function(lhs_key, v, margin, op, out_key, ...) {
    keys <<- c(lhs_key, out_key)
    b$resident_store(out_key, matrix(0, 1L, 2L))
    stop("injected sweep failure")
  }
  with_registered_backend("sweep_cleanup", b, {
    expect_error(amatrix:::.amatrix_try_resident_broadcast_ewise(
      matrix(c(1, 2), 1L), 1, 1L, "+", "sweep_cleanup"), "injected sweep failure")
    expect_length(keys, 2L)
    expect_false(any(vapply(keys, b$resident_has, logical(1L))))
  })
})

test_that("resident sweep preserves the random stream, missing values and labels", {
  skip_if_not_installed("amatrix.mlx")
  skip_if_not(isTRUE(try(amatrix.mlx::amatrix_mlx_is_available(), silent = TRUE)),
              "mlx backend not available")
  withr::local_seed(35279)
  withr::local_options(amatrix.mlx.available = TRUE, amatrix.uncalibrated_min_elements = 0,
                      amatrix.defer_host = FALSE)
  m <- matrix(c(NA_real_, NaN, 0, 2, NA_real_, NaN), 3L,
              dimnames = list(rows = letters[1:3], cols = LETTERS[1:2]))
  for (axis in 1:2) {
    v <- c(2, 4, NA_real_)[seq_len(dim(m)[axis])]
    want <- base::sweep(m, axis, v, "+")
    h <- resident_handle(unname(m), "mlx")
    before <- .GlobalEnv$.Random.seed
    am_sweep_inplace(h, axis, v)
    expect_identical(.GlobalEnv$.Random.seed, before)
    expect_identical(as.matrix(h), unname(want))
    for (defer in c(FALSE, TRUE)) {
      options(amatrix.defer_host = defer)
      x <- amatrix_bind_resident(adgeMatrix(m, mode = "fast"), "mlx")
      y <- am_sweep(x, axis, v, "+")
      expect_identical(dimnames(y), dimnames(m))
      expect_identical(as.matrix(y), want)
      expect_identical(as.matrix(x), m)
    }
  }
  x <- amatrix_bind_resident(adgeMatrix(m, mode = "fast"), "mlx")
  expect_warning(y <- am_sweep(x, 1L, c(2, 4)), "recycle")
  expect_identical(as.matrix(y), suppressWarnings(base::sweep(m, 1L, c(2, 4))))
  h <- resident_handle(matrix(c(1, 2), 1L), "mlx")
  expect_error(am_sweep_inplace(h, 1L, 1:3), "STATS")
  expect_identical(as.matrix(h), matrix(c(1, 2), 1L))
  am_sweep_inplace(h, 2L, 2)
  expect_identical(as.matrix(h), matrix(c(3, 4), 1L))
})
