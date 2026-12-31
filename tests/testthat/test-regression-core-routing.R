# Mote bd-01MAV087ZNMX53FCVW0VBSB3BE
# Deterministic, 2x2. R 4.5.1 aarch64-apple-darwin20, CPU strict,
# cold dispatch with no previous calibration or stored device objects.
test_that("strict default metrics never auto-select a float32 bridge", {
  with_amatrix(policy = "auto", precision = "strict", {
    spec <- amatrix:::.am_metric_backend_spec(diag(2))
    expect_identical(spec$name, "cpu")
  })
})

test_that("explicit calibration queries see a newly written cache", {
  state <- amatrix:::.amatrix_state
  prior <- state$calibration
  key <- state$calibration_absent_key
  on.exit({
    state$calibration <- prior
    state$calibration_absent_key <- key
  })
  withr::local_envvar(R_USER_CACHE_DIR = withr::local_tempdir())
  state$calibration <- NULL
  expect_null(amatrix_calibration_info())
  path <- amatrix:::.amatrix_calibration_path()
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  cal <- list(version = "2", sys_hash = amatrix:::.amatrix_sys_hash(), thresholds = list())
  saveRDS(cal, path)
  expect_identical(amatrix_calibration_info(), cal)
})
