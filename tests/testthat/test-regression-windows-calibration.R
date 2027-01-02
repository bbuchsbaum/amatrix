# Mote bd-01MAWBWR7M6D5A59R8QF8Q7M5H. Fixed 2x2, no RNG. Cold fast
# routing to a recording backend. Windows x86_64, R 4.3.3 / 4.5.1 / release.
test_that("a Windows LOCALAPPDATA change invalidates host-only routing", {
  skip_if_not(.Platform$OS.type == "windows")
  state <- .amatrix_state
  prior <- state$calibration
  key <- state$calibration_absent_key
  limits <- state$cold_limits
  on.exit({
    state$calibration <- prior
    state$calibration_absent_key <- key
    state$cold_limits <- limits
  })
  state$calibration <- NULL
  state$cold_limits <- new.env(parent = emptyenv())
  withr::local_envvar(c(R_USER_CACHE_DIR = NA, XDG_CACHE_HOME = NA,
                        LOCALAPPDATA = withr::local_tempdir()))
  withr::local_options(list(amatrix.optional_backends = FALSE,
                            amatrix.uncalibrated_min_elements = NULL))
  b <- amatrix_test_backend(precision_modes = "fast")
  amatrix_with_test_backend({
    x <- adgeMatrix(matrix(1:4, 2L), backend = "mlx", precision = "fast")
    expect_equal(rowSums(x), c(4, 6))
    expect_null(b$calls$rowSums)
    withr::with_envvar(c(LOCALAPPDATA = withr::local_tempdir()), {
      path <- .amatrix_calibration_path()
      stopifnot(startsWith(path, Sys.getenv("LOCALAPPDATA")))
      dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
      saveRDS(list(version = "2", sys_hash = amatrix:::.amatrix_sys_hash(), thresholds = list(mlx = list(rowSums = 0))), path)
      expect_equal(rowSums(x), c(4, 6))
      expect_identical(b$calls$rowSums, 1L)
    })
  }, backend = b, name = "mlx")
})
