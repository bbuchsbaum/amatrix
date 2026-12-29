# Mote bd-01MB0GB0N8R56MPAEPNMVCHCHK. R 4.5.1 aarch64-apple-darwin20.
# No seed or matrix. Metal, OpenCL, MLX and ArrayFire, fast, cold
# initialization before the dense/sparse benchmark plan runs.
test_that("worker setup honors opt-outs before loading a driver or forcing availability", {
  helper <- testthat::test_path("..", "..", "tools", "benchmark-helpers.R")
  skip_if_not(file.exists(helper), "source tree required")
  env <- new.env(parent = globalenv())
  sys.source(helper, envir = env)
  specs <- env$.benchmark_optional_backend_specs(include_arrayfire = TRUE)
  flags <- paste0("AMATRIX_", toupper(names(specs)), "_PROBE_GPU")
  withr::local_envvar(setNames(rep("0", length(flags)), flags))
  loaded <- character()
  env$ensure_optional_backend_namespace <- function(package, ...) {
    loaded <<- c(loaded, package)
    NULL
  }
  for (spec in specs) {
    opts <- names(spec$options)
    withr::local_options(setNames(vector("list", length(opts)), opts))
    expect_false(env$.benchmark_enable_backend(spec))
    expect_true(all(vapply(opts, function(key) is.null(getOption(key)), logical(1))))
  }
  expect_length(loaded, 0L)
  expect_true(all(Sys.getenv(flags) == "0"))
})

# Same probe opt-out, including the worker's diagnostic path. The
# OpenCL suite has a second device-discovery hook for diagnostic details.
test_that("a rejected worker does not load a device again for diagnostics", {
  helper <- testthat::test_path("..", "..", "tools", "benchmark-helpers.R")
  skip_if_not(file.exists(helper), "source tree required")
  env <- new.env(parent = globalenv())
  sys.source(helper, envir = env)
  sys.source(file.path(dirname(helper), "benchmark-regression.R"), envir = env)
  path <- withr::local_tempdir()
  withr::local_envvar(c(AMATRIX_OPENCL_PROBE_GPU = "0",
                        AMATRIX_BENCHMARK_LAUNCH_DEBUG = file.path(path, "worker.log")))
  withr::local_options(list(amatrix.optional_backends = FALSE))
  loaded <- FALSE
  env$ensure_optional_backend_namespace <- function(...) {
    loaded <<- TRUE
    NULL
  }
  args <- list(group_id = "dense-opencl-matmul", plan = file.path(path, "plan.rds"),
               out = file.path(path, "out.rds"), include_arrayfire = FALSE)
  saveRDS(list(list(group_id = args$group_id, requested_backend = "opencl",
                    suite = "dense", op = "matmul")), args$plan)
  env$run_worker(args)
  rows <- readRDS(args$out)
  expect_true(nrow(rows) > 0L && all(rows$status == "unavailable"))
  expect_false(loaded)
})
