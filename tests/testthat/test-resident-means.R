test_that("missing-value means reuse only an eligible resident input", {
  withr::local_options(list(amatrix.optional_backends = FALSE,
                            amatrix.uncalibrated_min_elements = 0))
  local_fallback_log()
  counter <- new.env(parent = emptyenv())
  backend <- make_recording_backend(counter)
  input <- matrix(c(NA, 1, 4, NaN, 2, NA, NA, NA, NA, NA, 7, -2), 3L,
                  dimnames = list(letters[1:3], LETTERS[1:4]))
  ref <- new("dgeMatrix", Dim = dim(input), Dimnames = dimnames(input), x = as.vector(input))
  backend$rowSums_resident <- function(key, ...) rowSums(input, ...)
  backend$colSums_resident <- function(key, ...) colSums(input, ...)
  backend$mean_omit_resident <- function(key, margin, empty) {
    stopifnot(backend$resident_has(key))
    counter$axes <- c(counter$axes, margin)
    result <- apply(input, margin, mean, na.rm = TRUE)
    result[is.nan(result)] <- empty
    unname(result)
  }
  amatrix_with_test_backend(local({
    cold <- adgeMatrix(input, backend = "amatrix_test", precision = "fast")
    expect_identical(rowMeans(cold, na.rm = TRUE), rowMeans(ref, na.rm = TRUE))
    expect_null(counter$resident_store)
    expect_null(counter$axes)
    x <- amatrix_bind_resident(cold, "amatrix_test")
    on.exit(amatrix_release_resident(x), add = TRUE)
    expect_identical(rowMeans(x, na.rm = TRUE), rowMeans(ref, na.rm = TRUE))
    expect_identical(colMeans(x, na.rm = TRUE), colMeans(ref, na.rm = TRUE))
    expect_identical(counter$axes, 1:2)
    expect_identical(counter$resident_store, 1L)
    expect_null(counter$resident_materialize)
    strict <- amatrix_bind_resident(adgeMatrix(input, backend = "amatrix_test",
                                                precision = "strict"), "amatrix_test")
    on.exit(amatrix_release_resident(strict), add = TRUE)
    expect_identical(rowMeans(strict, na.rm = TRUE), rowMeans(ref, na.rm = TRUE))
    expect_identical(counter$axes, 1:2)
    deferred <- new_adgeMatrix_deferred(dim(input), dimnames(input),
                                        "amatrix_test", "auto", "fast")
    key <- .amatrix_next_resident_key("amatrix_test")
    backend$resident_store(key, input)
    .amatrix_bind_resident(deferred, "amatrix_test", key)
    on.exit(amatrix_release_resident(deferred), add = TRUE)
    expect_identical(colMeans(deferred, na.rm = TRUE), colMeans(ref, na.rm = TRUE))
    expect_identical(counter$axes, c(1:2, 2L))
    expect_null(deferred@finalizer_env$host_x)
    expect_null(counter$resident_materialize)
    expect_equal(nrow(amatrix_fallback_log()), 0L)
  }), backend = backend)
})

test_that("a failing resident mean falls back once and records the device error", {
  local_fallback_log()
  backend <- make_recording_backend(new.env(parent = emptyenv()))
  backend$colSums_resident <- function(...) stop("not used for a mean")
  backend$mean_omit_resident <- function(...) stop("count failed")
  a <- matrix(c(1, NA, 2, -1), 2L)
  amatrix_with_test_backend(local({
    x <- amatrix_bind_resident(adgeMatrix(a, backend = "amatrix_test",
                                          precision = "fast"), "amatrix_test")
    on.exit(amatrix_release_resident(x), add = TRUE)
    expect_identical(colMeans(x, na.rm = TRUE), colMeans(a, na.rm = TRUE))
    expect_match(amatrix_fallback_log()$reason, "count failed")
    expect_identical(.amatrix_backend_health_get("amatrix_test")$status, "unhealthy")
  }), backend = backend)
})

test_that("automatic margins use a current host copy only for opted-in resident drivers", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.test.force = NULL))
  counter <- new.env(parent = emptyenv())
  backend <- make_recording_backend(counter)
  backend$supports_resident <- function(op, x, y = NULL) TRUE
  attr(backend$supports, "amatrix.dense_min_dim") <- list(override = quote(amatrix.test.force))
  attr(backend$supports_resident, "amatrix.cached_margin_max") <- 6L
  a <- matrix(c(1, NA, 3, 2, 4, 8), 2L, dimnames = list(letters[1:2], LETTERS[1:3]))
  backend$rowSums_resident <- function(...) {
    counter$gpu <- TRUE
    rowSums(a, na.rm = TRUE)
  }
  backend$colSums_resident <- function(...) colSums(a)
  amatrix_with_test_backend(local({
    x <- amatrix_bind_resident(adgeMatrix(a, backend = "amatrix_test", precision = "fast",
                                          policy = "auto"), "amatrix_test")
    on.exit(amatrix_release_resident(x), add = TRUE)
    chosen <- function() amatrix_backend_plan(x, "rowSums")$chosen
    expect_identical(chosen(), "cpu")
    expect_identical(rowSums(x, na.rm = TRUE), rowSums(a, na.rm = TRUE))
    expect_identical(colMeans(x, na.rm = TRUE), colMeans(a, na.rm = TRUE))
    expect_null(counter$gpu)
    expect_null(counter$resident_materialize)
    expect_true(amatrix_residency_info(x)$live)
    withr::with_options(list(amatrix.test.force = TRUE), {
      expect_identical(chosen(), "amatrix_test")
      expect_identical(rowSums(x, na.rm = TRUE), rowSums(a, na.rm = TRUE))
      expect_true(counter$gpu)
    })
    x@policy <- "amatrix_test"
    expect_identical(chosen(), "amatrix_test")
    x@policy <- "auto"
    cache <- x@finalizer_env$cache_state
    cache$host_cache_valid <- FALSE
    expect_identical(chosen(), "amatrix_test")
    cache$host_cache_valid <- TRUE
    cache$modified <- TRUE
    expect_identical(chosen(), "amatrix_test")
    cache$modified <- NULL
    x@finalizer_env$host_view <- TRUE
    expect_identical(chosen(), "amatrix_test")
    x@finalizer_env$host_view <- NULL
    expect_identical(chosen(), "cpu")
    backend$supports_resident <- function(op, x, y = NULL) TRUE
    amatrix_register_backend("amatrix_test", backend, overwrite = TRUE)
    expect_identical(chosen(), "amatrix_test")
  }), backend = backend)
})

test_that("automatic shared margins honor live driver and policy changes", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.test.force = NULL))
  a <- matrix(c(1, 4, 2, 7, 3, 1), 2L, dimnames = list(letters[1:2], LETTERS[1:3]))
  state <- new.env(parent = emptyenv())
  state$enabled <- TRUE
  state$shared <- 0L
  backend <- make_recording_backend(state, c("rowSums", "colSums"), precision_modes = "fast")
  backend$rowSums_resident <- function(...) rowSums(a)
  backend$colSums_resident <- function(...) colSums(a)
  backend$available <- function() state$enabled
  attr(backend, "amatrix.fast_probe") <- list(
    available = backend$available, precision_modes = backend$precision_modes,
    ready = backend$available, override = quote(amatrix.test.force)
  )
  attr(backend, "amatrix.shared_margin") <- list(
    methods = backend[c("rowSums_resident", "colSums_resident")],
    reduce = function(key, kind, remove, empty) {
      stopifnot(backend$resident_has(key))
      state$shared <- state$shared + 1L
      unname(switch(kind + 1L, rowSums(a), colSums(a), rowMeans(a), colMeans(a)))
    }
  )
  amatrix_with_test_backend(local({
    x <- amatrix_bind_resident(adgeMatrix(a, mode = "fast", policy = "auto"), "mlx")
    on.exit(amatrix_release_resident(x), add = TRUE)
    expect_identical(rowSums(x), rowSums(a))
    expect_identical(colSums(x, na.rm = TRUE), colSums(a))
    expect_identical(am_rowmeans(x, na.rm = TRUE), rowMeans(a))
    expect_identical(colMeans(x), colMeans(a))
    expect_identical(state$shared, 4L)
    withr::with_options(list(amatrix.test.force = TRUE),
                        expect_identical(rowSums(x), rowSums(a)))
    state$enabled <- FALSE
    expect_identical(rowSums(x), rowSums(a))
    state$enabled <- TRUE
    .amatrix_backend_health_mark("mlx", "unhealthy", "disabled")
    expect_identical(rowSums(x), rowSums(a))
    .amatrix_backend_health_mark("mlx", "healthy")
    x@policy <- "mlx"
    expect_identical(rowSums(x), rowSums(a))
    x@policy <- "auto"
    expect_identical(state$shared, 4L)
    expect_identical(rowSums(x), rowSums(a))
    expect_identical(state$shared, 5L)
    backend$rowSums_resident <- function(...) rowSums(a * 2)
    amatrix_register_backend("mlx", backend, overwrite = TRUE)
    expect_identical(rowSums(x), rowSums(a * 2))
    expect_identical(state$shared, 5L)
  }), backend = backend, name = "mlx")
})
