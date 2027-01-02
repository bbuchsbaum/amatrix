test_that("iterative solvers leave MLX alone in strict blocks and for CPU matrices", {
  skip_if_not(amatrix_mlx_is_available())
  set.seed(1)
  m <- matrix(rnorm(512 * 64), 512)
  s <- abs(matrix(rnorm(600 * 600), 600)) + 0.1
  backends <- function(code) {
    unique(suppressWarnings(amatrix::amatrix_trace(code))$events$backend)
  }
  strict <- function(code) amatrix::with_amatrix(precision = "strict", code = code)
  lanczos <- function(A, ...) amatrix::am_block_lanczos(A, nv = 4L, n_steps = 2L, ...)
  sinkhorn <- function(A, ...) amatrix::am_sinkhorn(A, max_iter = 20L, ...)
  wrap <- function(A, ...) amatrix::adgeMatrix(A, mode = "fast", backend = "mlx", ...)

  expect_true("mlx" %in% backends(lanczos(m, mode = "fast", backend = "mlx")))
  expect_true("mlx" %in% backends(sinkhorn(s, mode = "fast", backend = "mlx")))

  old <- amatrix::amatrix_default_precision()
  on.exit(amatrix::amatrix_set_default_precision(old), add = TRUE)
  amatrix::amatrix_set_default_precision("strict")
  expect_identical(backends(lanczos(m)), "cpu")
  expect_identical(backends(sinkhorn(s, backend = "mlx")), "cpu")

  for (run in list(lanczos, sinkhorn)) {
    x <- if (identical(run, lanczos)) m else s
    X <- wrap(x)
    expect_identical(backends(strict(run(x, mode = "fast", backend = "mlx"))), "cpu")
    expect_identical(backends(strict(run(X))), "cpu")
    pinned <- wrap(x, policy = "cpu")
    expect_identical(backends(run(pinned)), "cpu")
    expect_identical(backends(run(amatrix::amatrix_bind_resident(pinned, "mlx"))), "cpu")
    # A copy already on the device doesn't change that.
    amatrix::amatrix_bind_resident(X, "mlx")
    expect_identical(backends(strict(run(X))), "cpu")
  }

  # The same for sparse input and am_irlba().
  skip_if_not_installed("irlba")
  S <- amatrix::as_adgCMatrix(Matrix::rsparsematrix(512, 64, 0.1), mode = "fast",
                              backend = "mlx", policy = "cpu")
  for (X in list(wrap(m, policy = "cpu"), S)) {
    X <- amatrix::amatrix_bind_resident(X, "mlx")
    expect_false("mlx" %in% backends(lanczos(X)))
    expect_false("mlx" %in% backends(amatrix::am_irlba(X, 3)))
  }
})
