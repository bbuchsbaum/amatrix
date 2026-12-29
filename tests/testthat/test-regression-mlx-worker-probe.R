# Mote bd-01KY9WX1MPQJZJNYHBR7SQTKBB. R 4.5.1 aarch64-apple-darwin20.
# MLX, fast, cold and warm dense matmul, n x p times p x p at (n,p)
# = (256,32), (1024,128), (4096,128) and (4096,1024). The real worker
# uses seeds 1 and 3. Setup fails before any random draws in this repro.
# A disabled or failed native probe must win over the benchmark's request
# to exercise GPU kernels below the normal size thresholds.
test_that("an opted-out MLX device stays unavailable to the timing worker", {
  tools <- testthat::test_path("..", "..", "tools")
  helper <- file.path(tools, "benchmark-helpers.R")
  script <- file.path(tools, "benchmark-regression.R")
  skip_if_not(file.exists(helper) && file.exists(script), "source tree required")
  env <- new.env(parent = globalenv())
  sys.source(helper, envir = env)
  sys.source(script, envir = env)
  withr::local_options(list(amatrix.mlx.available = NULL, amatrix.optional_backends = FALSE))
  withr::local_envvar(c(AMATRIX_MLX_PROBE_GPU = "0", AMATRIX_BENCHMARK_MLX_WORKERS = "1"))
  # Without a native package the attempt must also leave options untouched.
  env$ensure_optional_backend_namespace <- function(...) NULL
  expect_false(env$prime_requested_backend("mlx"))
  expect_null(getOption("amatrix.mlx.available"))

  # A previous registration is still visible after a failed probe.
  path <- withr::local_tempdir()
  args <- list(group_id = "dense-mlx-matmul", plan = file.path(path, "plan.rds"),
               out = file.path(path, "out.rds"), include_arrayfire = FALSE)
  group <- list(group_id = args$group_id, requested_backend = "mlx",
                suite = "dense", op = "matmul")
  saveRDS(list(group), args$plan)
  env$run_dense_case <- function(...) stop("timing a disabled device")
  amatrix_with_test_backend({
    env$run_worker(args)
    rows <- readRDS(args$out)
    expect_equal(nrow(rows), 2L * length(env$dense_sizes()))
    expect_true(all(rows$status == "unavailable"))
    expect_true(all(grepl("AMATRIX_MLX_PROBE_GPU=0", rows$error_message, fixed = TRUE)))
    expect_true(all(is.na(rows$median_ms)))
  }, backend = amatrix_test_backend(precision_modes = "fast"), name = "mlx")
})

# Same group and platform. An installed driver's device test can fail
# for an unresolved native symbol even after worker setup succeeded.
test_that("a throwing availability probe cannot crash the benchmark worker", {
  script <- testthat::test_path("..", "..", "tools", "benchmark-regression.R")
  skip_if_not(file.exists(script), "source tree required")
  env <- new.env(parent = globalenv())
  sys.source(file.path(dirname(script), "benchmark-helpers.R"), envir = env)
  sys.source(script, envir = env)
  withr::local_envvar(AMATRIX_BENCHMARK_MLX_WORKERS = "1")
  group <- list(group_id = "dense-mlx-matmul", requested_backend = "mlx",
                suite = "dense", op = "matmul")
  backend <- amatrix_test_backend(precision_modes = "fast")
  backend$available <- function() stop("missing native symbol")
  amatrix_with_test_backend({
    rows <- env$run_group(group)
    expect_true(nrow(rows) > 0L && all(rows$status == "unavailable"))
  }, backend = backend, name = "mlx")
})

# An installed mock or a failed child-process probe can also return
# FALSE without an explicit opt-out. No user override is set here.
test_that("MLX benchmark admission requires a successful native probe", {
  helper <- testthat::test_path("..", "..", "tools", "benchmark-helpers.R")
  skip_if_not(file.exists(helper), "source tree required")
  env <- new.env(parent = globalenv())
  sys.source(helper, envir = env)
  withr::local_envvar(AMATRIX_MLX_PROBE_GPU = NA_character_)
  withr::local_options(list(amatrix.mlx.available = NULL))
  spec <- env$.benchmark_optional_backend_specs()[["mlx"]]
  pkg <- new.env(parent = emptyenv())
  env$ensure_optional_backend_namespace <- function(...) pkg
  pkg$amatrix_mlx_register <- function(overwrite) invisible("mlx")
  pkg$amatrix_mlx_is_available <- function() isTRUE(getOption("amatrix.mlx.available"))
  for (probe in list(function() FALSE, function() stop("no native library"))) {
    pkg$amatrix_mlx_native_available <- probe
    expect_false(env$.benchmark_enable_backend(spec))
    expect_null(getOption("amatrix.mlx.available"))
  }
})
