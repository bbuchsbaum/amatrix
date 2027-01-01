# R 4.5.1, aarch64-apple-darwin20. These functions call a driver without going
# through amatrix_dispatch_op(). They recorded nothing, so "gpu-required"
# rejected work that had run on the device.

# A resident driver on the host. It checks the contract, not hardware.
.direct_driver <- function() {
  store <- new.env(parent = emptyenv())
  cpu <- .amatrix_cpu_backend()
  b <- amatrix_test_backend(precision_modes = "fast")
  b$is_gpu <- function() TRUE
  b$execution_device <- function(op, path) "gpu"
  b$supports <- function(op, x, y = NULL, ignore_size = FALSE) TRUE
  b$supports_resident <- function(op, x, y = NULL) TRUE
  b$resident_store <- function(key, x) assign(key, as.matrix(x), envir = store)
  b$resident_has <- function(key) exists(key, envir = store, inherits = FALSE)
  b$resident_drop <- function(key) if (b$resident_has(key)) rm(list = key, envir = store)
  b$resident_materialize <- function(key) get(key, envir = store)
  put <- function(key, value) assign(key, value, envir = store)
  b$rowargmax_resident <- function(key) max.col(get(key, envir = store), ties.method = "first")
  b$segment_sum_resident <- b$segment_mean_resident <- function(key, labels, K, out)
    put(out, unname(rowsum(get(key, envir = store), labels)))
  b$scatter_mean_resident <- function(key, labels, K) unname(rowsum(get(key, envir = store), labels))
  b$addmm_resident <- function(a, B, C, alpha, beta, out)
    put(out, alpha * get(a, envir = store) %*% B)
  b$covariance <- function(x, center, denom) crossprod(scale(x, center, FALSE)) / denom
  b$rowSums_resident <- function(key, ...) rowSums(get(key, envir = store))
  b$colSums_resident <- function(key, ...) colSums(get(key, envir = store))
  b$broadcast_ewise_resident <- function(key, v, margin, op, out, ...)
    put(out, unname(sweep(get(key, envir = store), margin, v, op)))
  b
}

.direct_calls <- function(backend) {
  x <- matrix(as.double((1:24 * 7) %% 11), 6)
  X <- adgeMatrix(x, mode = "fast", backend = backend)
  groups <- rep(1:2, 3)
  list(
    covariance = list(quote(am_covariance(X)), stats::cov(x)),
    covariance = list(quote(am_correlation(X)), stats::cor(x)),
    segment_sum = list(quote(am_segment_sum(X, groups, 2L)), unname(rowsum(x, groups))),
    scatter_mean = list(quote(am_scatter_mean(X, groups, 2L)), unname(rowsum(x, groups)) / 3),
    addmm = list(quote(am_addmm(X, diag(4))), x),
    rowargmax = list(quote(am_rowargmax(X)), max.col(x, ties.method = "first")),
    sinkhorn = list(quote(am_sinkhorn(adgeMatrix(x[1:4, ] + 1, mode = "fast", backend = backend),
                                      max_iter = 3L, tol = 0)), NULL)
  ) |> lapply(function(case) c(case, list(environment())))
}

test_that("direct kernels are traced and satisfy gpu-required", {
  withr::local_options(amatrix.optional_backends = FALSE, amatrix.segment_min_size = 0)
  amatrix_with_test_backend({
    cases <- .direct_calls("amatrix_test")
    for (i in seq_along(cases)) {
      op <- names(cases)[i]
      if (op == "sinkhorn") op <- "broadcast_ewise"   # no fused kernel in this driver
      call <- cases[[i]][[1L]]
      run <- amatrix_trace(with_amatrix(policy = "gpu-required", precision = "fast",
                                        code = eval(call, cases[[i]][[3L]])))
      expect_true(op %in% run$events$op, label = paste(deparse(call)[1L], "traces", op))
      expect_true(all(run$events$device[run$events$op == op] == "gpu"))
      if (!is.null(cases[[i]][[2L]]))
        expect_equal(as.vector(as.matrix(run$value)), as.vector(cases[[i]][[2L]]))
    }
  }, backend = .direct_driver())
})

test_that("a device error that a function absorbs still fails gpu-required", {
  withr::local_options(amatrix.optional_backends = FALSE)
  b <- .direct_driver()
  b$matmul_resident <- b$ewise_resident <- b$rowargmin_resident <- function(...) stop("device lost")
  x <- matrix(as.double((1:24 * 7) %% 11), 6)
  amatrix_with_test_backend({
    X <- adgeMatrix(x, mode = "fast", backend = "amatrix_test")
    run <- amatrix_trace(am_pairwise_sqdist_argmin(X, t(x[c(1, 4), ])))
    expect_identical(run$events$path, c("fallback", "cold"))
    expect_identical(run$events$success, c(FALSE, TRUE))
    expect_identical(run$value[c(1, 4)], 1:2)
    expect_error(with_amatrix(policy = "gpu-required", precision = "fast",
                              code = am_pairwise_sqdist_argmin(X, t(x[c(1, 4), ]))),
                 "runtime fallback: matmul runtime error: device lost")
  }, backend = b)
})

test_that("a driver that returns NULL to decline is not counted as GPU work", {
  withr::local_options(amatrix.optional_backends = FALSE)
  b <- .direct_driver()
  b$rowargmax_resident <- b$scatter_mean_resident <- function(...) NULL
  x <- matrix(as.double((1:24 * 7) %% 11), 6)
  amatrix_with_test_backend({
    X <- adgeMatrix(x, mode = "fast", backend = "amatrix_test")
    expect_identical(amatrix_trace(am_rowargmax(X))$events$device, "cpu")
    expect_identical(amatrix_trace(am_scatter_mean(X, rep(1:2, 3), 2L))$events$device, "cpu")
    expect_error(with_amatrix(policy = "gpu-required", precision = "fast",
                              code = am_rowargmax(X)), "rowargmax: cpu")
  }, backend = b)
})

test_that("the CPU versions of direct kernels are traced too", {
  x <- matrix(as.double((1:24 * 7) %% 11), 6)
  X <- adgeMatrix(x, mode = "exact")
  seen <- function(code) { run <- amatrix_trace(code); paste(run$events$op, run$events$device) }
  expect_identical(seen(am_rowargmax(X)), "rowargmax cpu")
  expect_identical(seen(am_segment_sum(X, rep(1:2, 3), 2L)), "segment_sum cpu")
  expect_identical(seen(am_kernel_matrix(X)), "tcrossprod cpu")
})

test_that("MLX confirms its direct GPU kernels and reports QR and eigen as CPU", {
  skip_if_not(identical(Sys.getenv("AMATRIX_TEST_REQUIRED_GPU"), "mlx"))
  skip_if_not("mlx" %in% with(amatrix_gpu_status(), backend[gpu]))
  # Skip the size limits, which "gpu-required" lifts for products only.
  withr::local_options(amatrix.mlx.available = TRUE, amatrix.segment_min_size = 0)
  cases <- .direct_calls("mlx")
  for (i in seq_along(cases)) {
    call <- cases[[i]][[1L]]
    run <- amatrix_trace(with_amatrix(policy = "gpu-required", precision = "fast",
                                      code = eval(call, cases[[i]][[3L]])))
    hit <- run$events$op == names(cases)[i]
    expect_true(any(hit), label = deparse(call)[1L])
    expect_true(all(run$events$device[hit] == "gpu"))
    if (!is.null(cases[[i]][[2L]]))
      expect_equal(as.vector(as.matrix(run$value)), as.vector(cases[[i]][[2L]]), tolerance = 1e-4)
  }
  # A plain matrix takes the block's policy, which names no driver.
  x <- matrix(as.double((1:24 * 7) %% 11), 6)
  K <- with_amatrix(policy = "gpu-required", precision = "fast", code = am_kernel_matrix(x))
  expect_equal(as.matrix(K), tcrossprod(x), tolerance = 1e-4)

  # Means that skip missing values use their own kernel.
  y <- matrix(as.double(1:1048576 %% 97), 1024); y[5, 7] <- NA
  Y <- amatrix_bind_resident(adgeMatrix(y, mode = "fast", backend = "mlx"))
  run <- amatrix_trace(with_amatrix(policy = "gpu-required", precision = "fast",
                                    code = rowMeans(Y, na.rm = TRUE)))
  expect_identical(run$events$op, "rowMeans")
  expect_identical(run$events$device, "gpu")
  expect_equal(run$value, rowMeans(y, na.rm = TRUE), tolerance = 1e-4)

  S <- adgeMatrix(crossprod(x) + diag(4), mode = "fast", backend = "mlx")
  for (code in list(quote(am_qr(S)), quote(eigen(S)))) {
    events <- amatrix_trace(eval(code))$events
    expect_identical(events$backend, "mlx")
    expect_identical(events$device, "cpu")
  }
})

# Mote bd-01MB9AMHXTHV5FH84V7K8Y73M3. Drivers return 1-based indices, and the
# caller added 1 again. Every centroid is used, so the top label would be K + 1.
.nearest_case <- function() {
  x <- matrix(sin(1:600 * 1.7), 60)
  centroids <- x[c(3, 17, 29, 44, 58), ]
  d <- sapply(seq_len(nrow(centroids)), function(k) colSums((t(x) - centroids[k, ])^2))
  list(x = x, Ct = t(centroids), labels = max.col(-d, ties.method = "first"))
}

test_that("nearest-centroid labels from a device kernel are 1-based", {
  withr::local_options(amatrix.optional_backends = FALSE)
  b <- .direct_driver()
  get_key <- function(key) b$resident_materialize(key)
  b$matmul_resident <- function(a, c, out, ...) b$resident_store(out, get_key(a) %*% get_key(c))
  b$ewise_resident <- function(a, v, op, out, ...) b$resident_store(out, match.fun(op)(get_key(a), v))
  b$rowargmin_resident <- function(key) max.col(-get_key(key), ties.method = "first")
  case <- .nearest_case()
  amatrix_with_test_backend({
    X <- adgeMatrix(case$x, mode = "fast", backend = "amatrix_test")
    run <- amatrix_trace(am_pairwise_sqdist_argmin(X, case$Ct))
    expect_identical(tail(run$events$op, 1), "rowargmin")
    expect_identical(run$value, case$labels)
  }, backend = b)
})

test_that("nearest-centroid labels agree with the CPU on MLX", {
  skip_if_not(identical(Sys.getenv("AMATRIX_TEST_REQUIRED_GPU"), "mlx"))
  skip_if_not("mlx" %in% with(amatrix_gpu_status(), backend[gpu]))
  withr::local_options(amatrix.mlx.available = TRUE)
  case <- .nearest_case()
  X <- adgeMatrix(case$x, mode = "fast", backend = "mlx")
  labels <- with_amatrix(policy = "gpu-required", precision = "fast",
                         code = am_pairwise_sqdist_argmin(X, case$Ct))
  expect_identical(labels, case$labels)
})
