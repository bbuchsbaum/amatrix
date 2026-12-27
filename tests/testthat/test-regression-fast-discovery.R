# Mote bd-01MAWAD81ZYKCXDQD4VA14Y4HK. No RNG. Dense 2 x 3, fast, cold.
# R 4.5.1 aarch64-apple-darwin20. MLX chosen but Metal and ArrayFire also
# loaded. Use the registration boundary to count unnecessary package probes.
test_that("an available first choice prevents lower-priority discovery", {
  withr::local_options(amatrix.optional_backends = TRUE)
  probed <- character()
  local_mocked_bindings(
    .amatrix_try_register_optional_backend = function(name) {
      probed <<- c(probed, name)
      FALSE
    }, .package = "amatrix"
  )
  b <- amatrix_test_backend(precision_modes = "fast")
  amatrix_with_test_backend({
    x <- adgeMatrix(matrix(1:6, 2), mode = "fast", policy = "auto")
    expect_identical(x@preferred_backend, "mlx")
    expect_identical(probed, character())
  }, backend = b, name = "mlx")
})

test_that("an explicit backend never triggers automatic selection", {
  local_mocked_bindings(
    .amatrix_default_fast_backend = function() stop("unexpected automatic discovery"),
    .package = "amatrix"
  )
  x <- matrix(1:6, 2)
  expect_identical(adgeMatrix(x, mode = "fast", backend = "cpu", policy = "auto")@preferred_backend,
                   "cpu")
  expect_identical(adgCMatrix(x, mode = "fast", preferred_backend = "cpu", policy = "auto")@preferred_backend,
                   "cpu")
})

test_that("automatic selection checks health, availability and precision each time", {
  withr::local_options(amatrix.optional_backends = FALSE)
  b <- amatrix_test_backend(precision_modes = "fast")
  status <- TRUE
  b$available <- function() status
  modes <- "fast"
  b$precision_modes <- function() modes
  amatrix_with_test_backend({
    amatrix_with_test_backend({
      expect_identical(.amatrix_default_fast_backend(), "mlx")
      status <- FALSE
      expect_identical(.amatrix_default_fast_backend(), "metal")
      status <- TRUE
      modes <- "strict"
      expect_identical(.amatrix_default_fast_backend(), "metal")
      modes <- "fast"
      .amatrix_backend_health_mark("mlx", "unhealthy", "temporary")
      expect_identical(.amatrix_default_fast_backend(), "metal")
      .amatrix_backend_health_mark("mlx", "healthy")
      expect_identical(.amatrix_default_fast_backend(), "mlx")
    }, backend = b, name = "mlx")
  }, backend = amatrix_test_backend(), name = "metal")
})
