# Mote bd-01MAZ8WQR156QMAPD6ARRT46NN
# Seed none. Before any matrix allocation, cold MLX/OpenCL test startup.
# R 4.5.1 arm64-apple-darwin20, no Metal device visible. A forced MLX
# probe aborted the worker during automatic resident backend selection.
test_that("test setup preserves worker probe choices and child-process isolation", {
  withr::local_options(list(amatrix.uncalibrated_min_elements = 0))
  check <- function(value) {
    flags <- c(AMATRIX_MLX_PROBE_GPU = value, AMATRIX_OPENCL_PROBE_GPU = value)
    withr::local_envvar(flags)
    sys.source(testthat::test_path("setup.R"), envir = new.env(parent = baseenv()))
    expect_identical(Sys.getenv(names(flags), unset = NA_character_), flags)
  }
  check("0")
  check(NA_character_)
  check("1")

  # The backend setup files are available in a repository checkout.
  withr::local_options(list(amatrix.enable_arrayfire = TRUE))
  for (name in c("mlx", "metal", "arrayfire")) {
    path <- testthat::test_path("..", "..", "backends", paste0("amatrix.", name),
                                "tests", "testthat", "setup.R")
    if (!file.exists(path)) next
    flag <- paste0("AMATRIX_", toupper(name), "_PROBE_GPU")
    withr::local_envvar(setNames("0", flag))
    env <- new.env(parent = baseenv())
    env$amatrix_arrayfire_enable_probe <- function(...) Sys.setenv(AMATRIX_ARRAYFIRE_PROBE_GPU = "1")
    env$amatrix_arrayfire_register <- function(...) NULL
    sys.source(path, envir = env)
    expect_identical(Sys.getenv(flag), "0", info = name)
  }
})
