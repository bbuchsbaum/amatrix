# Mote bd-01MB22ZDQ2B8FTHEQNVVSRZS1A. No RNG. Dense 2 x 2 SPD on a recording
# MLX backend, fast cold route, retained class-preserving function.
# R 4.5.1, aarch64-apple-darwin20, Matrix 1.7-3. The second call returned
# dtrMatrix and issued a second device request despite a live S4 override.
test_that("a user Cholesky method takes precedence over fast device routing", {
  skip_if_not_installed("callr")
  pkg <- system.file(package = "amatrix")
  skip_if_not(file.exists(file.path(pkg, "Meta", "package.rds")), "requires installed amatrix")
  seen <- callr::r(function(lib, helper) {
    options(amatrix.optional_backends = FALSE, amatrix.uncalibrated_min_elements = 0)
    suppressPackageStartupMessages(library(amatrix, lib.loc = lib))
    source(helper, local = TRUE)
    calls <- new.env(parent = emptyenv())
    calls$total <- 0L
    driver <- make_recording_backend(calls, supported_ops = "chol", precision_modes = "fast")
    driver$chol_resident <- function(a_key, out_key) {
      calls$total <- calls$total + 1L
      z <- unname(base::chol(driver$resident_materialize(a_key)))
      driver$resident_store(out_key, z)
      z
    }
    m <- new("dgeMatrix", Dim = c(2L, 2L), x = c(3, 1, 1, 2))
    amatrix_with_test_backend({
      f <- with_amatrix(precision = "fast", policy = "mlx", keep_classes = TRUE,
                        code = function(x) chol(x))
      stopifnot(identical(class(f(m)), class(Matrix::chol(m))), calls$total == 1L)
      setMethod("chol", "dgeMatrix", function(x, ...) 205L, where = globalenv())
      x <- adgeMatrix(m, precision = "fast", backend = "mlx")
      list(ordinary = f(m), wrapped = f(x), expected = Matrix::chol(m), calls = calls$total)
    }, backend = driver, name = "mlx")
  }, args = list(dirname(pkg), normalizePath(test_path("helper-conformance.R"))))
  expect_identical(seen$expected, 205L)
  expect_identical(seen$ordinary, seen$expected)
  expect_identical(seen$wrapped, seen$expected)
  expect_identical(seen$calls, 1L)
})
