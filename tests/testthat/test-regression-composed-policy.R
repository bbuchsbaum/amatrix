# Mote bd-01MAYSG8P6ZA89ZHKWVC8YY5CC. R 4.5.1 aarch64-apple-darwin20.
# No seed. 4 x 3 positive dense input. Cold double CPU and fast-only
# recording backend with fused covariance and resident Sinkhorn primitives.
test_that("composed operations honor policy, precision and health before using a device", {
  count <- new.env(parent = emptyenv())
  count$covariance <- 0L
  backend <- make_recording_backend(count,
    supported_ops = c("covariance", "broadcast_ewise", "rowSums", "colSums"),
    precision_modes = "fast")
  backend$covariance <- function(x, center, denom) {
    count$covariance <- count$covariance + 1L
    stats::cov(x)
  }
  backend$broadcast_ewise_resident <- function(...) stop("unexpected broadcast")
  backend$rowSums_resident <- backend$colSums_resident <- function(...) stop("unexpected reduction")
  data <- matrix(as.double(1:12), 4)
  name <- "record_composed"
  amatrix:::.amatrix_backend_health_init()
  health <- amatrix:::.amatrix_state$backend_health
  old <- health[[name]]
  on.exit({
    if (!is.null(old)) health[[name]] <- old
    else if (exists(name, health, inherits = FALSE)) rm(list = name, envir = health)
  }, add = TRUE)
  with_registered_backend(name, backend, {
    fast <- adgeMatrix(data, preferred_backend = name, precision = "fast", policy = "auto")
    host <- adgeMatrix(data, preferred_backend = name, precision = "fast", policy = "cpu")
    strict <- adgeMatrix(data, preferred_backend = name, precision = "strict", policy = "auto")
    expect_equal(as.matrix(am_covariance(fast)), stats::cov(data), tolerance = 1e-10)
    expect_equal(count$covariance, 1L)
    expect_identical(amatrix:::.amatrix_sinkhorn_resident_backend(fast), name)
    for (x in list(host, strict)) {
      expect_equal(as.matrix(am_covariance(x)), stats::cov(data), tolerance = 1e-10)
      expect_equal(count$covariance, 1L)
      expect_null(amatrix:::.amatrix_sinkhorn_resident_backend(x))
    }
    amatrix:::.amatrix_backend_health_mark(name, "unhealthy", "recorded failure")
    expect_equal(as.matrix(am_covariance(fast)), stats::cov(data), tolerance = 1e-10)
    expect_equal(count$covariance, 1L)
    expect_null(amatrix:::.amatrix_sinkhorn_resident_backend(fast))
  })
})

test_that("metric bridges preserve explicit CPU and strict inputs on either side", {
  x <- matrix(as.double(1:12), 4L)
  cpu <- adgeMatrix(x, preferred_backend = "mlx", policy = "cpu", precision = "fast")
  exact <- adgeMatrix(x, preferred_backend = "mlx", policy = "auto", precision = "strict")
  fast <- adgeMatrix(x, preferred_backend = "mlx", policy = "auto", precision = "fast")
  for (protected in list(cpu, exact)) {
    spec <- amatrix:::.am_metric_backend_spec
    expect_identical(spec(protected, preferred_backend = "mlx")$name, "cpu")
    expect_identical(spec(fast, protected)$name, "cpu")
  }
})

test_that("a requested resident kernel honors the resolved precision and policy", {
  name <- "record_kernel"
  count <- new.env(parent = emptyenv())
  count$kernel <- 0L
  backend <- make_recording_backend(count, supported_ops = "tcrossprod", precision_modes = "fast")
  backend$kernel_resident <- function(out, x, y, ...) {
    count$kernel <- count$kernel + 1L
    value <- base::tcrossprod(x, y)
    backend$resident_store(out, value)
    value
  }
  with_registered_backend(name, backend, {
    m <- matrix(as.double(1:12), 4L)
    x <- adgeMatrix(m, preferred_backend = name, precision = "fast")
    strict <- adgeMatrix(m, mode = "exact")
    for (z in list(am_kernel_matrix(strict, x, preferred_backend = name),
                   am_kernel_matrix(x, strict, preferred_backend = name))) {
      expect_equal(as.matrix(z), tcrossprod(m), tolerance = 1e-10)
    }
    expect_identical(count$kernel, 0L)
    result <- am_kernel_matrix(x, preferred_backend = name)
    expect_identical(count$kernel, 1L)
    expect_identical(result@precision, "fast")
    expect_equal(as.matrix(result), tcrossprod(m), tolerance = 1e-10)
    amatrix_release_resident(result)
  })
})
