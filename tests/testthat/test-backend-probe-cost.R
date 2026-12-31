test_that("only self-contained probes load the same native library directly", {
  # Use the core package as an installed DLL fixture. Run no device code.
  withr::local_envvar(c(AMATRIX_TEST_PROBE_NATIVE = NA_character_))
  cache <- .amatrix_contained_probe_cache
  key <- "probe_load_test"
  on.exit(cache[[key]] <- NULL)
  seen <- list()
  local_mocked_bindings(
    .amatrix_probe_process = function(expr, native = FALSE) {
      seen <<- list(expr = expr, native = native)
      "AMATRIX-PROBE-OK"
    },
    .package = "amatrix"
  )
  probe <- function(native) {
    cache[[key]] <- NULL
    Sys.unsetenv("AMATRIX_TEST_PROBE_NATIVE")
    spec <- list(package = "amatrix", native_probe = native,
                 probe_env = "AMATRIX_TEST_PROBE_NATIVE", available_bridge = "test_probe")
    expect_true(.amatrix_contained_gpu_probe(key, spec))
    expect_identical(Sys.getenv("AMATRIX_TEST_PROBE_NATIVE"), "1")
    seen
  }
  expect_true(.amatrix_optional_backend_specs()$mlx$native_probe)
  path <- getNamespaceInfo("amatrix", "DLLs")[["amatrix"]][["path"]]
  direct <- probe(TRUE)
  expect_true(direct$native)
  expect_match(direct$expr, deparse1(call("dyn.load", path)), fixed = TRUE)
  expect_false(grepl("loadNamespace", direct$expr, fixed = TRUE))
  full <- probe(FALSE)
  expect_false(full$native)
  expect_match(full$expr, 'loadNamespace("amatrix")', fixed = TRUE)
})
