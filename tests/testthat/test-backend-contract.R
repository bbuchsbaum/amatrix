# A backend package built for another version of the core must be refused.
# Before this check, old drivers loaded normally and returned wrong values.

fake_backend_namespace <- function(package, version, contract = NULL) {
  ns <- new.env(parent = baseenv())
  info <- new.env(parent = baseenv())
  info$spec <- c(name = package, version = version)
  assign(".__NAMESPACE__.", info, envir = ns)
  if (!is.null(contract)) assign(".amatrix_backend_contract", contract, envir = ns)
  ns
}

test_that("a matching backend package passes the contract check", {
  current <- amatrix:::.amatrix_backend_contract
  ns <- fake_backend_namespace("amatrix.mlx", "0.2.0", current)
  expect_identical(amatrix:::.amatrix_backend_contract_problem("amatrix.mlx", ns), NA_character_)
})

test_that("an old or undeclared contract names the backend package to reinstall", {
  current <- amatrix:::.amatrix_backend_contract
  for (contract in list(NULL, current - 1L)) {
    ns <- fake_backend_namespace("amatrix.mlx", "0.1.0", contract)
    problem <- amatrix:::.amatrix_backend_contract_problem("amatrix.mlx", ns)
    expect_match(problem, "amatrix.mlx 0.1.0 does not match amatrix", fixed = TRUE)
    expect_match(problem, 'install.packages("amatrix.mlx"', fixed = TRUE)
  }
})

test_that("a newer backend asks for a newer core", {
  ns <- fake_backend_namespace("amatrix.mlx", "9.0.0", amatrix:::.amatrix_backend_contract + 1L)
  expect_match(
    amatrix:::.amatrix_backend_contract_problem("amatrix.mlx", ns),
    'install.packages("amatrix",', fixed = TRUE
  )
})

test_that("registering a mismatched backend warns and leaves the registry unchanged", {
  state <- amatrix:::.amatrix_state
  before <- get0("mlx", envir = state$backends, inherits = FALSE)
  health <- state$backend_health[["mlx"]]
  on.exit(state$backend_health[["mlx"]] <- health, add = TRUE)

  local_mocked_bindings(
    .amatrix_backend_source_package = function(name, backend) "amatrix.mlx",
    .amatrix_backend_contract_problem = function(package, ns) "amatrix.mlx is out of date",
    .package = "amatrix"
  )
  driver <- amatrix:::.amatrix_get_backend("cpu")
  expect_warning(
    amatrix_register_backend("mlx", driver, overwrite = TRUE),
    class = "amatrix_backend_mismatch"
  )
  expect_identical(get0("mlx", envir = state$backends, inherits = FALSE), before)
  expect_identical(amatrix:::.amatrix_backend_health_get("mlx")$reason, "amatrix.mlx is out of date")
})

test_that("drivers that do not come from a backend package are not checked", {
  driver <- amatrix:::.amatrix_get_backend("cpu")
  expect_null(amatrix:::.amatrix_backend_source_package("mlx", driver))
  expect_null(amatrix:::.amatrix_backend_source_package("my_driver", driver))
})

test_that("status explains a build without GPU support", {
  for (name in names(amatrix:::.amatrix_optional_backend_specs())) {
    # "stats" stands in for a loaded package that has no bridge_info().
    expect_identical(
      amatrix:::.amatrix_backend_mock_reason(name, list(package = "stats")), NA_character_
    )
  }
  skip_if_not_installed("amatrix.mlx")
  loadNamespace("amatrix.mlx")
  reason <- amatrix:::.amatrix_backend_mock_reason("mlx")
  info <- amatrix.mlx::amatrix_mlx_bridge_info()
  if (identical(info$engine, "mock-c-bridge")) {
    expect_match(reason, "built without its GPU library", fixed = TRUE)
    # An earlier test can leave the flag at "0" after a failed probe, with the
    # driver unregistered. Status would then report the flag. Probing a build
    # without a GPU library is safe.
    withr::local_envvar(AMATRIX_MLX_PROBE_GPU = NA)
    withr::local_options(amatrix.auto_probe = TRUE)
    state <- amatrix:::.amatrix_state
    driver <- get0("mlx", envir = state$backends, inherits = FALSE)
    health <- state$backend_health[["mlx"]]
    withr::defer({
      if (is.null(driver)) {
        suppressWarnings(rm("mlx", envir = state$backends))
      } else {
        assign("mlx", driver, envir = state$backends)
      }
      state$backend_health[["mlx"]] <- health
    })
    # An installed build of another version is refused before it is probed.
    mismatch <- amatrix:::.amatrix_backend_contract_problem("amatrix.mlx")
    status <- amatrix_gpu_status()
    expect_identical(
      status$reason[status$backend == "mlx"],
      if (is.na(mismatch)) reason else mismatch
    )
  } else {
    expect_identical(reason, NA_character_)
  }
})

test_that("the core and every backend package in the source tree declare one contract", {
  root <- .amatrix_source_tree_dir()
  skip_if(is.null(root), "source tree not reachable (installed-pkg context)")
  files <- Sys.glob(file.path(root, "backends", "amatrix.*", "R", "contract.R"))
  skip_if(length(files) == 0L, "backend sources not present")
  expect_length(files, 4L)
  for (file in files) {
    env <- new.env()
    sys.source(file, envir = env)
    expect_identical(env$.amatrix_backend_contract, amatrix:::.amatrix_backend_contract, info = file)
  }
})

test_that("a driver registered after a refused package is used", {
  state <- amatrix:::.amatrix_state
  name <- "contract_replacement"
  on.exit({
    if (exists(name, envir = state$backends, inherits = FALSE)) rm(list = name, envir = state$backends)
    state$backend_health[[name]] <- NULL
  }, add = TRUE)

  amatrix:::.amatrix_backend_health_mark(name, "unhealthy", "package is out of date")
  expect_false(amatrix:::.amatrix_backend_health_eligible(name))
  amatrix_register_backend(name, amatrix:::.amatrix_get_backend("cpu"))
  expect_true(amatrix:::.amatrix_backend_health_eligible(name))
})

test_that("code that calls a backend package directly refuses a mismatch", {
  local_mocked_bindings(
    .amatrix_backend_contract_problem = function(package, ns) "out of date",
    .package = "amatrix"
  )
  expect_false(amatrix:::.amatrix_backend_package_usable("stats"))
  expect_false(amatrix:::.am_mlx_ok())
  expect_false(amatrix:::.am_af_ok())
})

test_that("a backend package that matches can be called directly", {
  local_mocked_bindings(
    .amatrix_backend_contract_problem = function(package, ns) NA_character_,
    .package = "amatrix"
  )
  expect_true(amatrix:::.amatrix_backend_package_usable("stats"))
  expect_false(amatrix:::.amatrix_backend_package_usable("no.such.package"))
})
