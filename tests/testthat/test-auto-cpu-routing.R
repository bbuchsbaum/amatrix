# Force backend decisions without relying on optional GPU packages or timing.
local_cold_routing <- function(env = parent.frame()) {
  state <- .amatrix_state
  old <- state$calibration
  key <- state$calibration_absent_key
  limits <- state$cold_limits
  withr::defer({
    state$calibration <- old
    state$calibration_absent_key <- key
    state$cold_limits <- limits
  }, envir = env)
  withr::local_options(list(amatrix.optional_backends = FALSE,
                            amatrix.host_blas = "optimized",
                            amatrix.uncalibrated_min_elements = NULL), .local_envir = env)
  withr::local_envvar(R_USER_CACHE_DIR = withr::local_tempdir(.local_envir = env),
                      .local_envir = env)
  state$calibration <- NULL
  state$cold_limits <- new.env(hash = FALSE, parent = emptyenv())
  invisible(state)
}

test_that("small host work follows policy, changed options and calibration", {
  state <- local_cold_routing()
  b <- amatrix_test_backend(precision_modes = "fast")
  amatrix_with_test_backend({
    h <- matrix(as.double(1:9), 3L)
    x <- adgeMatrix(h, preferred_backend = "mlx", policy = "auto", precision = "fast")
    for (i in 1:2) {
      z <- x %*% x
      expect_equal(as.matrix(z), h %*% h)
      expect_identical(z@preferred_backend, "mlx")
      expect_identical(z@precision, "fast")
      expect_equal(rowSums(z), rowSums(h %*% h))
      expect_equal(as.matrix(z * 2), (h %*% h) * 2)
    }
    expect_null(b$calls$matmul)
    expect_null(b$calls$ewise)
    expect_null(b$calls$rowSums)
    withr::with_options(list(amatrix.uncalibrated_min_elements = 0), {
      expect_identical(amatrix_backend_plan(x, "matmul", x)$chosen, "mlx")
      z <- x %*% x
      expect_identical(b$calls$matmul, 1L)
    })
    state$calibration <- list(version = "2", thresholds = list(mlx = list(gemm = 0)))
    z <- x %*% x
    expect_identical(b$calls$matmul, 2L)
    x_cpu <- adgeMatrix(h, mode = "exact")
    z <- x_cpu %*% x_cpu
    expect_identical(b$calls$matmul, 2L)
    expect_identical(z@precision, "strict")
    state$calibration <- NULL
    withr::with_envvar(c(R_USER_CACHE_DIR = withr::local_tempdir()), {
      path <- .amatrix_calibration_path()
      dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
      saveRDS(list(version = "1", thresholds = list(mlx = list(gemm = 0))), path)
      z <- x %*% x
      expect_identical(b$calls$matmul, 3L)
    })
  }, backend = b, name = "mlx")
})

test_that("a warm CPU threshold cannot displace a resident operand", {
  local_cold_routing()
  calls <- new.env(parent = emptyenv())
  b <- make_recording_backend(calls, supported_ops = "matmul", precision_modes = "fast")
  attr(b$supports, "amatrix.dense_min_dim") <- list(
    override = quote(amatrix.test.force), matmul = 512)
  amatrix_with_test_backend({
    h <- matrix(1:9 + 0, 3)
    x <- adgeMatrix(h, preferred_backend = "mlx", precision = "fast")
    expect_identical(amatrix_backend_plan(x, "matmul", x)$chosen, "cpu")
    expect_equal(as.matrix(x %*% x), h %*% h)
    expect_null(calls$matmul)
    .amatrix_prepare_resident_arg(x, "mlx")
    z <- x %*% x
    expect_identical(calls$matmul_resident, 1L)
    expect_true(amatrix_residency_info(z)$live)
    expect_equal(as.matrix(z), h %*% h)
    amatrix_release_resident(z)
    amatrix_release_resident(x)
    expect_equal(as.matrix(x %*% x), h %*% h)
    expect_identical(calls$matmul_resident, 1L)
  }, backend = b, name = "mlx")
})

test_that("cold product routing accounts for both operands and honors calibration", {
  state <- local_cold_routing()
  x <- adgeMatrix(matrix(0, 2048L, 1024L), preferred_backend = "mlx", precision = "fast")
  ok <- .amatrix_calibration_ok
  v <- rep(1, 1024L)
  narrow <- matrix(0, 1024L, 8L)
  wide <- matrix(0, 1024L, 1024L)
  expect_false(ok(x, "matmul", "mlx", v))
  expect_false(ok(x, "matmul", "mlx", narrow))
  expect_equal(as.matrix(.Call(am_cpu_product, state, x, adgeMatrix(narrow), 0L)),
               matrix(0, 2048L, 8L))
  expect_null(.Call(am_cpu_product, state, x, adgeMatrix(wide), 0L))
  expect_false(ok(x, "crossprod", "mlx", matrix(0, 2048L, 8L)))
  expect_false(ok(x, "tcrossprod", "mlx", t(narrow)))
  # A decision for a narrow operand must not suppress the next wide one.
  expect_true(ok(x, "matmul", "mlx", wide))
  expect_null(.Call(am_cpu_product, state, x, adgeMatrix(wide), 0L))
  expect_true(ok(x, "crossprod", "mlx"))
  expect_true(ok(x, "tcrossprod", "mlx"))
  withr::with_options(list(amatrix.uncalibrated_min_elements = 0), {
    expect_true(ok(x, "matmul", "mlx", v))
  })
  state$calibration <- list(version = "2", thresholds = list(mlx = list(gemv = 0, gemm = 0)))
  expect_true(ok(x, "matmul", "mlx", v))
  expect_true(ok(x, "matmul", "mlx", narrow))
})

test_that("replacing the CPU registration disables the native shortcut", {
  local_cold_routing()
  registry <- .amatrix_state$backends
  old <- registry$cpu
  on.exit(registry$cpu <- old, add = TRUE)
  b <- amatrix_test_backend()
  registry$cpu <- b
  x <- adgeMatrix(matrix(1:9, 3), mode = "exact")
  z <- x %*% x
  expect_identical(b$calls$matmul, 1L)
  expect_equal(rowSums(z), rowSums(as.matrix(z)))
  expect_identical(b$calls$rowSums, 1L)
})

test_that("MLX cold products must cover both launch and transfer costs", {
  local_cold_routing()
  for (n in c(1536L, 2048L, 3072L)) {
    a <- adgeMatrix(matrix(0, n, n), precision = "fast", backend = "mlx")
    ok <- function(width) .amatrix_uncalibrated_ok(a, "matmul", "mlx", matrix(0, n, width))
    expect_false(ok(256L))
    expect_true(ok(512L))
    expect_identical(ok(384L), n >= 2048L)
    expect_identical(ok(320L), n >= 3072L)
    expect_true(.amatrix_uncalibrated_ok(a, "crossprod", "mlx"))
  }
})

test_that("an unrelated device buffer does not disable CPU kernels for the session", {
  state <- local_cold_routing()
  calls <- new.env(parent = emptyenv())
  b <- make_recording_backend(calls, supported_ops = "matmul", precision_modes = "fast")
  amatrix_with_test_backend({
    h <- matrix(1:9 + 0, 3)
    x <- adgeMatrix(h, preferred_backend = "mlx", precision = "fast")
    y <- adgeMatrix(h, preferred_backend = "mlx", precision = "fast")
    other <- adgeMatrix(h, preferred_backend = "mlx", precision = "fast")
    .amatrix_prepare_resident_arg(other, "mlx")
    # A first lookup can consult the registry. Repeated host work must
    # stay fast while the unrelated object remains on the device.
    expect_equal(as.matrix(x %*% y), h %*% h)
    expect_equal(as.matrix(.Call(am_cpu_product, state, x, y, 0L)), h %*% h)
    expect_equal(rowSums(x), rowSums(h))
    expect_equal(.Call(am_cpu_reduce, state, x, 0L), rowSums(h))
    expect_true(amatrix_residency_info(other)$live)
    alias <- unserialize(serialize(x, NULL))
    .amatrix_prepare_resident_arg(alias, "mlx")
    expect_null(.Call(am_cpu_product, state, x, y, 0L))
    expect_null(.Call(am_cpu_product, state, y, x, 0L))
    expect_null(.Call(am_cpu_reduce, state, x, 0L))
    z <- x %*% y
    expect_identical(calls$matmul_resident, 1L)
    expect_equal(as.matrix(z), h %*% h)
    for (obj in list(z, y, alias, other)) amatrix_release_resident(obj)
  }, backend = b, name = "mlx")
})

test_that("per-operation device floors apply only to unsupported cold shapes", {
  local_cold_routing()
  withr::local_options(list(amatrix.test.force = NULL, amatrix.uncalibrated_min_elements = 0))
  b <- amatrix_test_backend(precision_modes = "fast")
  count <- b$calls
  b$supports <- function(op, x, y = NULL) {
    count$probed <- TRUE
    isTRUE(getOption("amatrix.test.force")) || max(dim(x)) >= if (op == "rowSums") 8 else 4
  }
  attr(b$supports, "amatrix.dense_min_dim") <- list(
    override = quote(amatrix.test.force), matmul = 4, rowSums = 8L)
  amatrix_with_test_backend({
    h <- matrix(as.double(1:6), 2)
    a <- adgeMatrix(h, precision = "fast", backend = "mlx")
    rhs <- adgeMatrix(t(h), precision = "fast", backend = "mlx")
    expect_equal(as.matrix(a %*% rhs), h %*% t(h))
    expect_equal(rowSums(a), rowSums(h))
    expect_null(count$probed)
    withr::with_options(list(amatrix.test.force = TRUE), {
      expect_equal(rowSums(a), rowSums(h))
      expect_identical(count$rowSums, 1L)
      z <- a %*% rhs
      expect_identical(count$matmul, 1L)
    })
    wide <- adgeMatrix(matrix(1:8, 2), precision = "fast", backend = "mlx")
    z <- wide %*% rep(1, 4)
    expect_identical(count$matmul, 2L)
    expect_equal(rowSums(wide), c(16, 20))
    expect_identical(count$rowSums, 1L)
    expect_equal(colSums(wide), c(3, 7, 11, 15))
    expect_identical(count$colSums, 1L)
  }, backend = b, name = "mlx")
})
