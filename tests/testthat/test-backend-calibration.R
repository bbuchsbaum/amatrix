test_that("matmul calibration distinguishes gemm from gemv", {
  counter <- new.env(parent = emptyenv())
  state <- get(".amatrix_state", envir = asNamespace("amatrix"))

  with_registered_backend("recording_calibration", make_recording_backend(counter, supported_ops = c("matmul")), {
    old_calibration <- state$calibration
    on.exit(state$calibration <- old_calibration, add = TRUE)

    state$calibration <- list(
      version = "1",
      calibrated_at = Sys.time(),
      thresholds = list(
        recording_calibration = list(
          gemm = 0L,
          gemv = Inf
        )
      ),
      results = data.frame()
    )

    x <- adgeMatrix(matrix(1:16, nrow = 4), preferred_backend = "recording_calibration")

    gemm_plan <- amatrix_backend_plan(x, "matmul", y = diag(4))
    gemv_plan <- amatrix_backend_plan(x, "matmul", y = matrix(1, nrow = 4, ncol = 1))

    expect_identical(gemm_plan$chosen, "recording_calibration")
    expect_identical(gemv_plan$chosen, "cpu")
  })
})

test_that("amatrix_calibrate benchmarks gemv and reductions separately", {
  counter <- new.env(parent = emptyenv())
  state <- get(".amatrix_state", envir = asNamespace("amatrix"))

  with_registered_backend(
    "recording_calibration_ops",
    make_recording_backend(counter, supported_ops = c("matmul", "rowSums", "colSums")),
    {
      old_calibration <- state$calibration
      on.exit(state$calibration <- old_calibration, add = TRUE)

      cal <- amatrix_calibrate(
        backend = "recording_calibration_ops",
        ops = c("matmul", "gemv", "rowSums", "colSums"),
        sizes = list(c(4L, 4L)),
        n_reps = 1L,
        persist = FALSE,
        quiet = TRUE
      )

      expect_true(all(c("gemm", "gemv", "rowSums", "colSums") %in% cal$results$op))
      expect_true(all(c("gemm", "gemv", "rowSums", "colSums") %in% names(cal$thresholds$recording_calibration_ops)))
    }
  )
})

test_that("amatrix_calibrate benchmarks solve and svd separately", {
  counter <- new.env(parent = emptyenv())
  state <- get(".amatrix_state", envir = asNamespace("amatrix"))

  with_registered_backend(
    "recording_factor_calibration",
    make_recording_backend(counter, supported_ops = c("solve", "svd")),
    {
      old_calibration <- state$calibration
      on.exit(state$calibration <- old_calibration, add = TRUE)

      cal <- amatrix_calibrate(
        backend = "recording_factor_calibration",
        ops = c("solve", "svd"),
        sizes = list(c(8L, 4L)),
        n_reps = 1L,
        persist = FALSE,
        quiet = TRUE
      )

      expect_true(all(c("solve", "svd") %in% cal$results$op))
      expect_true(all(c("solve", "svd") %in% names(cal$thresholds$recording_factor_calibration)))
    }
  )
})

test_that("sparse matmul calibration distinguishes density buckets", {
  counter <- new.env(parent = emptyenv())
  state <- get(".amatrix_state", envir = asNamespace("amatrix"))

  with_registered_backend(
    "recording_sparse_calibration",
    make_recording_backend(counter, supported_ops = c("matmul"), supports_sparse_matmul = TRUE),
    {
      old_calibration <- state$calibration
      on.exit(state$calibration <- old_calibration, add = TRUE)

      sparse_keys <- setNames(
        list(0L, Inf, 0L, Inf),
        c("spmv:ultra_sparse", "spmv:semi_dense", "spmm:ultra_sparse", "spmm:semi_dense")
      )

      state$calibration <- list(
        version = "1",
        calibrated_at = Sys.time(),
        thresholds = list(recording_sparse_calibration = sparse_keys),
        results = data.frame()
      )

      x_sparse <- as_adgCMatrix(
        amatrix:::.amatrix_sparse_benchmark_matrix(128L, 128L, density = 0.01),
        preferred_backend = "recording_sparse_calibration"
      )
      x_semidense <- as_adgCMatrix(
        amatrix:::.amatrix_sparse_benchmark_matrix(128L, 128L, density = 0.10),
        preferred_backend = "recording_sparse_calibration"
      )

      spmv_sparse <- amatrix_backend_plan(x_sparse, "matmul", y = matrix(1, nrow = 128, ncol = 1))
      spmv_semidense <- amatrix_backend_plan(x_semidense, "matmul", y = matrix(1, nrow = 128, ncol = 1))
      spmm_sparse <- amatrix_backend_plan(x_sparse, "matmul", y = matrix(1, nrow = 128, ncol = 4))
      spmm_semidense <- amatrix_backend_plan(x_semidense, "matmul", y = matrix(1, nrow = 128, ncol = 4))

      expect_identical(spmv_sparse$chosen, "recording_sparse_calibration")
      expect_identical(spmv_semidense$chosen, "cpu")
      expect_identical(spmm_sparse$chosen, "recording_sparse_calibration")
      expect_identical(spmm_semidense$chosen, "cpu")
    }
  )
})

test_that("amatrix_calibrate benchmarks spmv and spmm separately", {
  counter <- new.env(parent = emptyenv())
  state <- get(".amatrix_state", envir = asNamespace("amatrix"))

  with_registered_backend(
    "recording_sparse_ops",
    make_recording_backend(counter, supported_ops = c("matmul"), supports_sparse_matmul = TRUE),
    {
      old_calibration <- state$calibration
      on.exit(state$calibration <- old_calibration, add = TRUE)

      cal <- amatrix_calibrate(
        backend = "recording_sparse_ops",
        ops = c("spmv", "spmm"),
        sizes = list(c(64L, 64L)),
        sparse_densities = c(0.01, 0.10),
        n_reps = 1L,
        persist = FALSE,
        quiet = TRUE
      )

      expect_true(any(startsWith(cal$results$op, "spmv:")))
      expect_true(any(startsWith(cal$results$op, "spmm:")))
      expect_true(any(startsWith(names(cal$thresholds$recording_sparse_ops), "spmv:")))
      expect_true(any(startsWith(names(cal$thresholds$recording_sparse_ops), "spmm:")))
    }
  )
})

test_that("a calibration only decides what it measured", {
  state <- get(".amatrix_state", envir = asNamespace("amatrix"))
  old <- state$calibration
  on.exit(state$calibration <- old, add = TRUE)
  withr::local_options(amatrix.uncalibrated_min_elements = 100)
  local_mocked_bindings(.amatrix_host_blas_class = function(op = NULL) "reference")
  state$calibration <- list(
    version = "2", calibrated_at = Sys.time(),
    thresholds = list(mlx = list(gemm = Inf, crossprod = 400)),
    tested = list(mlx = list(gemm = 1000, crossprod = 400))
  )
  ok <- function(n, op, y = NULL) .amatrix_calibration_ok(
    adgeMatrix(matrix(1, n, n), mode = "fast", backend = "cpu"), op, "mlx", y)

  # The GPU lost at every tested size, so it also loses inside that range.
  expect_false(ok(10, "matmul", diag(10)))
  # Past the largest test the size rules decide, as they do without calibration.
  expect_true(ok(11, "matmul", diag(11)))
  expect_false(ok(11, "crossprod"))
  expect_true(ok(20, "crossprod"))
  # These were not measured. Elementwise work never gains from a cold upload.
  expect_true(ok(10, "tcrossprod"))
  expect_false(ok(9, "tcrossprod"))
  expect_false(ok(100, "ewise"))

  # Only crossprod(x) was measured. crossprod(x, y) is a different product.
  expect_true(ok(11, "crossprod", diag(11)))
  expect_false(ok(9, "crossprod", diag(9)))

  # An older calibration does not say how far it reached.
  state$calibration$tested <- NULL
  expect_false(ok(11, "matmul", diag(11)))
})

test_that("amatrix_calibrate skips a failing call instead of timing it", {
  state <- get(".amatrix_state", envir = asNamespace("amatrix"))
  backend <- make_recording_backend(new.env(parent = emptyenv()), supported_ops = c("matmul", "rowSums"))
  backend$matmul <- backend$matmul_resident <- function(...) stop("device lost")
  with_registered_backend("failing_calibration", backend, {
    old <- state$calibration
    on.exit(state$calibration <- old, add = TRUE)
    said <- capture_messages(cal <- amatrix_calibrate(
      backend = "failing_calibration", ops = c("rowSums", "gemm"),
      sizes = list(c(4L, 4L), c(8L, 4L)), n_reps = 3L
    ))
    expect_match(said, "failed, skipped: .*device lost", all = FALSE)
    # The failure stays inside the calibration.
    expect_true(.amatrix_backend_health_eligible("failing_calibration"))
    expect_identical(names(cal$thresholds$failing_calibration), "rowSums")
    expect_equal(cal$tested$failing_calibration, list(rowSums = 32))
    expect_true(all(cal$results$cpu_ms > 0 & cal$results$gpu_ms > 0))
  })
})

test_that("calibration times calls that are shorter than a clock tick", {
  expect_gt(.amatrix_time_ms(function() NULL, 3L), 0)
  slow <- .amatrix_time_ms(function() Sys.sleep(0.03), 50L, budget = 0.05)
  expect_gte(slow, 25)
  largest <- function(op) max(vapply(.amatrix_calibration_sizes(op), prod, 1))
  expect_gte(largest("gemm"), 4096 * 2048)
  expect_gte(largest("crossprod"), 4096 * 2048)
})

test_that("calibration times the operators that users call and restores the session", {
  state <- get(".amatrix_state", envir = asNamespace("amatrix"))
  backend <- make_recording_backend(new.env(parent = emptyenv()), supported_ops = c("matmul", "qr"))
  with_registered_backend("operator_calibration", backend, {
    old <- state$calibration
    on.exit(state$calibration <- old, add = TRUE)
    policy <- state$default_policy
    # A saved "never" and a strict block must not stop the measurement.
    state$calibration <- list(thresholds = list(operator_calibration = list(gemm = Inf)))
    with_amatrix(precision = "strict", code = {
      cal <- amatrix_calibrate("operator_calibration", ops = "gemm", sizes = list(c(6L, 4L)),
                               n_reps = 3L, quiet = TRUE)
      expect_true(state$strict_scope)
    })
    expect_identical(cal$results$op, "gemm")
    expect_identical(state$calibration, cal)
    expect_identical(state$default_policy, policy)
    expect_false(isTRUE(state$strict_scope))

    # Base R's QR is very slow for a rank-deficient matrix, so don't time one.
    seen <- NULL
    real_qr <- backend$qr
    state$backends$operator_calibration$qr <- function(x, ...) {
      seen <<- as.matrix(x)
      real_qr(x, ...)
    }
    .amatrix_benchmark_op("operator_calibration", backend, "qr", 32L, 16L, "strict", 1L)
    expect_identical(base::qr(seen)$rank, 16L)
  })
})

test_that("amatrix_explain says which rule kept an operation on the CPU", {
  state <- get(".amatrix_state", envir = asNamespace("amatrix"))
  old <- state$calibration
  on.exit(state$calibration <- old, add = TRUE)
  x <- adgeMatrix(matrix(1, 10, 10), mode = "fast", backend = "mlx")
  said <- function(rule) {
    cand <- list(name = "mlx", registered = TRUE, available = TRUE, precision_compatible = TRUE,
                 calibration_ok = FALSE, skipped_by = rule, supported_cold = TRUE)
    plan <- list(chosen = "cpu", chosen_path = "cold", preferred = c("mlx", "cpu"),
                 candidates = list(cand))
    paste(.amatrix_explain_suggestions(x, "matmul", plan, NULL), collapse = " ")
  }
  expect_match(said(NULL), "built-in size rules")
  expect_match(said("host copy"), "current copy in R")
  expect_match(said(list(workload = 1000, threshold = 5000)), "workload 1,000 < threshold 5,000",
               fixed = TRUE)
  expect_match(said(list(workload = 1000, threshold = Inf)), "largest size")

  # The plan records the rule that it applied.
  backend <- make_recording_backend(new.env(parent = emptyenv()), supported_ops = "matmul")
  with_registered_backend("explain_rule", backend, {
    D <- adgeMatrix(matrix(1, 20, 20), preferred_backend = "explain_rule")
    rule <- function(y) amatrix_backend_plan(D, "matmul", y)$candidates[[1L]]$skipped_by
    state$calibration <- list(thresholds = list(explain_rule = list(gemm = 9000)))
    expect_equal(rule(diag(20)), list(threshold = 9000, workload = 8000))
    state$calibration <- NULL
    expect_null(rule(diag(20)))
  })
})

test_that("calibration leaves random numbers and an enclosing trace alone", {
  state <- get(".amatrix_state", envir = asNamespace("amatrix"))
  old <- state$calibration
  on.exit(state$calibration <- old, add = TRUE)
  backend <- make_recording_backend(new.env(parent = emptyenv()), supported_ops = "matmul",
                                    supports_sparse_matmul = TRUE)
  with_registered_backend("quiet_calibration", backend, {
    set.seed(11)
    expected <- runif(2)
    set.seed(11)
    traced <- amatrix_trace(amatrix_calibrate("quiet_calibration", ops = c("gemm", "spmm"),
      sizes = list(c(16L, 8L)), n_reps = 1L, quiet = TRUE))
    expect_identical(runif(2), expected)
    expect_gt(nrow(traced$value$results), 1L)
    expect_identical(nrow(traced$events), 0L)
  })
})

test_that("a calibration saved by the first format is ignored", {
  state <- get(".amatrix_state", envir = asNamespace("amatrix"))
  old <- state$calibration
  on.exit(state$calibration <- old, add = TRUE)
  withr::local_envvar(R_USER_CACHE_DIR = withr::local_tempdir())
  path <- .amatrix_calibration_path()
  dir.create(dirname(path), recursive = TRUE)
  saveRDS(list(version = "1", thresholds = list(mlx = list(gemm = Inf))), path)
  state$calibration <- NULL
  expect_null(amatrix_calibration_info())
})
