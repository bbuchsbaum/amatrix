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
      saveRDS(list(version = "2", sys_hash = .amatrix_sys_hash(), thresholds = list(mlx = list(gemm = 0))), path)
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

test_that("cold support follows replacement and restoration of the registered backend", {
  state <- local_cold_routing()
  withr::local_options(list(amatrix.test.force = NULL, amatrix.uncalibrated_min_elements = 0))
  small <- amatrix_test_backend(precision_modes = "fast")
  small$supports <- function(op, x, y = NULL) max(dim(x)) >= 8L
  attr(small$supports, "amatrix.dense_min_dim") <- list(
    override = quote(amatrix.test.force), rowSums = 8L)
  attr(small$supports, "amatrix.sparse_min_nnz") <- c(
    amatrix.test.spmv = 64, amatrix.test.spmm = 256)
  any_size <- amatrix_test_backend(precision_modes = "fast")
  previous <- state$cold_support$mlx
  amatrix_with_test_backend({
    h <- matrix(1:6 + 0, 2L)
    x <- adgeMatrix(h, precision = "fast", backend = "mlx")
    s <- adgCMatrix(h, precision = "fast", backend = "mlx")
    direct <- function(x) .Call(am_cpu_reduce, state, x, 0L)
    expect_identical(direct(x), rowSums(h))
    expect_identical(direct(s), rowSums(h))
    amatrix_with_test_backend({
      expect_null(direct(x))
      expect_null(direct(s))
      expect_identical(rowSums(x), rowSums(h))
      expect_identical(any_size$calls$rowSums, 1L)
    }, backend = any_size, name = "mlx")
    expect_identical(direct(x), rowSums(h))
    expect_identical(direct(s), rowSums(h))
    # Even direct replacement, outside the registration helper, must not
    # let an old lower bound suppress a newly supported operation.
    state$backends$mlx$supports <- any_size$supports
    expect_null(direct(x))
    expect_null(direct(s))
  }, backend = small, name = "mlx")
  expect_identical(state$cold_support$mlx$backend, previous$backend)
})

test_that("MLX backends with copying uploads retain the conservative crossover", {
  local_cold_routing()
  amatrix_with_test_backend({
    for (n in c(1536L, 2048L, 3072L)) {
      a <- adgeMatrix(matrix(0, n, n), precision = "fast", backend = "mlx")
      ok <- function(width) .amatrix_uncalibrated_ok(a, "matmul", "mlx", matrix(0, n, width))
      expect_false(ok(256L))
      expect_true(ok(512L))
      expect_identical(ok(384L), n >= 2048L)
      expect_identical(ok(320L), n >= 3072L)
      expect_true(.amatrix_uncalibrated_ok(a, "crossprod", "mlx"))
    }
  }, backend = amatrix_test_backend(precision_modes = "fast"), name = "mlx")
})

test_that("managed uploads change the cold crossover only for the active registration", {
  state <- local_cold_routing()
  old <- amatrix_test_backend(precision_modes = "fast")
  managed <- amatrix_test_backend(precision_modes = "fast")
  attr(managed$supports, "amatrix.mlx.managed_upload") <- TRUE
  ok <- function(x, y, op = "matmul") .amatrix_uncalibrated_ok(x, op, "mlx", y)
  operand <- function(n, k = n) adgeMatrix(matrix(0, n, k), mode = "fast", backend = "mlx")
  amatrix_with_test_backend({
    x <- operand(1280L)
    y <- operand(1280L)
    expect_false(ok(x, y))
    expect_true(is.list(state$cold_limits$matmul))
    amatrix_with_test_backend({
      expect_null(state$cold_limits$matmul)
      expect_true(ok(x, y))
      expect_false(ok(x, operand(1280L, 512L)))
      expect_false(ok(x, NULL, "crossprod"))
      expect_true(ok(operand(1408L), NULL, "crossprod"))
      expect_false(ok(operand(1536L), operand(1536L, 320L)))
      expect_true(ok(operand(1536L), operand(1536L, 448L)))
      z <- operand(2048L)
      expect_false(ok(z, operand(2048L, 192L)))
      expect_true(ok(z, operand(2048L, 256L)))
      withr::with_options(list(amatrix.uncalibrated_min_elements = 2^22), {
        expect_false(ok(x, y))
      })
    }, backend = managed, name = "mlx")
    expect_null(state$cold_limits$matmul)
    expect_false(ok(x, y))
  }, backend = old, name = "mlx")
})

test_that("faster MLX transfers lower the crossover only when supported", {
  state <- local_cold_routing()
  old <- amatrix_test_backend(precision_modes = "fast")
  attr(old$supports, "amatrix.mlx.managed_upload") <- TRUE
  parallel <- old
  attr(parallel$supports, "amatrix.mlx.parallel_upload") <- TRUE
  ok <- function(x, y = NULL, op = "matmul") .amatrix_uncalibrated_ok(x, op, "mlx", y)
  operand <- function(n, k = n) adgeMatrix(matrix(0, n, k), mode = "fast", backend = "mlx")
  amatrix_with_test_backend({
    x <- operand(1024L)
    y <- operand(1024L)
    g <- operand(1152L)
    expect_false(ok(x, y))
    expect_false(ok(g, op = "crossprod"))
    wide <- operand(1536L)
    rhs <- operand(1536L, 320L)
    expect_false(ok(wide, rhs))
    amatrix_with_test_backend({
      expect_null(state$cold_limits$matmul)
      expect_true(ok(x, y))
      expect_false(ok(x, op = "crossprod"))
      expect_true(ok(g, op = "crossprod"))
      expect_true(ok(g, op = "tcrossprod"))
      expect_false(ok(wide, operand(1536L, 192L)))
      expect_false(ok(wide, operand(1536L, 288L)))
      expect_true(ok(wide, rhs))
      expect_false(ok(wide, rhs, op = "crossprod"))
      expect_true(ok(wide, operand(1536L, 352L)))
      expect_true(ok(wide, operand(1536L, 384L)))
      expect_true(ok(wide, operand(1536L, 416L)))
      expect_false(ok(wide, operand(1536L, 417L)))
      expect_false(ok(operand(1408L), operand(1408L, 384L)))
      expect_true(ok(operand(2048L), operand(2048L, 192L)))
      large <- operand(3200L)
      expect_false(ok(large, operand(3200L, 128L)))
      expect_true(ok(large, operand(3200L, 160L)))
      rectangle <- operand(1408L, 1536L)
      expect_false(ok(rectangle, operand(1536L, 512L)))
      expect_true(ok(rectangle, operand(1536L, 544L)))
      # Inputs alone do not establish that a launch can pay for itself.
      expect_false(ok(x, operand(1024L, 1L)))
      # More work than the aligned 1024-square case, but an uneven last tile.
      expect_false(ok(x, operand(1024L, 1031L)))
      expect_true(ok(x, y))
      withr::with_options(list(amatrix.uncalibrated_min_elements = 2^22), {
        expect_false(ok(x, y))
        expect_false(ok(wide, rhs))
      })
    }, backend = parallel, name = "mlx")
    expect_false(ok(x, y))
    expect_false(ok(wide, rhs))
  }, backend = old, name = "mlx")
})

test_that("the wide solve size floor requires a host-coefficient implementation", {
  local_cold_routing()
  old <- amatrix_test_backend(precision_modes = "fast")
  hybrid <- old
  hybrid$solve_host_resident <- function(a, b_key, out_key) stop("not used in planning")
  x <- adgeMatrix(diag(256L), mode = "fast", backend = "mlx")
  ok <- function() .amatrix_uncalibrated_ok(x, "solve", "mlx")
  amatrix_with_test_backend({
    expect_false(ok())
    amatrix_with_test_backend({
      expect_true(ok())
      withr::with_options(list(amatrix.uncalibrated_min_elements = 1e6), {
        expect_false(ok())
      })
    }, backend = hybrid, name = "mlx")
    expect_false(ok())
  }, backend = old, name = "mlx")
})

test_that("narrow solves skip only an accelerator that explicitly rejects them", {
  state <- local_cold_routing()
  withr::local_options(list(amatrix.test.force = NULL))
  b <- amatrix_test_backend(precision_modes = "fast")
  attr(b$supports, "amatrix.dense_min_dim") <- list(
    override = quote(amatrix.test.force), solve = 2L, solve_rhs = 3L)
  amatrix_with_test_backend({
    a <- adgeMatrix(diag(3), precision = "fast", backend = "mlx")
    eligible <- function(y) .Call(am_cpu_solve, state, a, y, FALSE)
    expect_equal(eligible(1:3), as.double(1:3))
    expect_equal(as.matrix(eligible(matrix(1:6, 3))), matrix(1:6, 3))
    expect_null(eligible(diag(3)))
    withr::with_options(list(amatrix.test.force = TRUE), expect_null(eligible(1:3)))
    old <- b
    attr(old$supports, "amatrix.dense_min_dim") <- NULL
    amatrix_with_test_backend({
      expect_null(eligible(1:3))
    }, backend = old, name = "mlx")
    expect_equal(eligible(1:3), as.double(1:3))
  }, backend = b, name = "mlx")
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

test_that("automatic hybrid solve accounts for a cold right-hand side", {
  local_cold_routing()
  withr::local_options(list(amatrix.mlx.available = NULL))
  b <- make_recording_backend(new.env(parent = emptyenv()), supported_ops = "solve",
                              precision_modes = "fast")
  b$solve_host_resident <- function(...) stop("planning must not run the solver")
  amatrix_with_test_backend({
    a <- new_adgeMatrix(diag(256L), precision = "fast", preferred_backend = "mlx",
                        policy = "auto", automatic = TRUE)
    rhs <- adgeMatrix(matrix(1, 256L, 4096L), precision = "fast", preferred_backend = "mlx")
    plan <- function(y) amatrix_backend_plan(a, "solve", y)$chosen
    expect_identical(plan(rhs), "cpu")
    expect_identical(plan(matrix(1, 256L, 8192L)), "mlx")
    withr::with_options(list(amatrix.uncalibrated_min_elements = 0), {
      expect_identical(plan(rhs), "mlx")
    })
    explicit <- adgeMatrix(diag(256L), precision = "fast", backend = "mlx")
    expect_identical(amatrix_backend_plan(explicit, "solve", rhs)$chosen, "mlx")
    rhs <- amatrix_bind_resident(rhs, "mlx")
    tryCatch(expect_identical(plan(rhs), "mlx"), finally = amatrix_release_resident(rhs))
  }, backend = b, name = "mlx")
})

test_that("only reusable MLX inputs bypass cold arithmetic and margin thresholds", {
  state <- local_cold_routing()
  b <- amatrix_test_backend(precision_modes = "fast")
  x <- adgeMatrix(matrix(1, 1024L, 2048L), mode = "fast", backend = "mlx")
  y <- adgeMatrix(matrix(2, 1024L, 2048L), mode = "fast", backend = "mlx")
  z <- adgeMatrix(matrix(1, 1024L, 1024L), mode = "fast", backend = "mlx")
  b$reusable_view <- function(obj) identical(obj, x) || identical(obj, z)
  choose <- function(a, op, v = NULL) amatrix_backend_plan(a, op, v)$chosen
  amatrix_with_test_backend({
    expect_identical(choose(y, "ewise", 3), "cpu")
    expect_identical(choose(z, "ewise", 3), "cpu")
    expect_identical(choose(x, "ewise", 3), "mlx")
    expect_identical(choose(x, "ewise", x), "mlx")
    expect_identical(choose(x, "ewise", y), "cpu")
    expect_identical(choose(x, "rowSums"), "mlx")
    expect_identical(choose(y, "colSums"), "cpu")
    withr::with_options(list(amatrix.uncalibrated_min_elements = Inf), {
      expect_identical(choose(x, "ewise", 3), "cpu")
    })
    key <- .amatrix_dispatch_signature(x, "ewise", y = 3)
    state$calibration <- list(thresholds = list(mlx = setNames(list(Inf), key)))
    expect_identical(choose(x, "ewise", 3), "cpu")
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
