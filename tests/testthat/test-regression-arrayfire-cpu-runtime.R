# Mote bd-01MB6K9C3K3CS3YQWTPZQNPQAY. R 4.5.1, aarch64-apple-darwin20.
# No RNG. ArrayFire 3.10.0. Its CPU runtime reports a device and passes the
# canary, so amatrix_use_gpu() announced a GPU and switched to float32.
test_that("only a positive CPU answer identifies ArrayFire's CPU runtime", {
  driver <- function(active) list2env(list(amatrix_arrayfire_active_backend = active))
  expect_true(.amatrix_arrayfire_on_cpu(driver(function() 1L)))
  for (id in c(0L, 2L, 4L, 8L, NA_integer_))
    expect_false(.amatrix_arrayfire_on_cpu(driver(function() id)))
  expect_false(.amatrix_arrayfire_on_cpu(driver(function() NULL)))
  expect_false(.amatrix_arrayfire_on_cpu(driver(function() stop("no driver"))))
  expect_false(.amatrix_arrayfire_on_cpu(new.env()))
})

test_that("a refused ArrayFire probe is undone unless the user enabled it", {
  withr::local_envvar(AMATRIX_ARRAYFIRE_PROBE_GPU = "1")
  withr::local_options(amatrix.enable_arrayfire = TRUE)
  cleared <- 0L
  ns <- list2env(list(.amatrix_arrayfire_probe_cache_clear = function() cleared <<- cleared + 1L))

  .amatrix_arrayfire_restore_probe(ns, "1", TRUE)
  expect_identical(Sys.getenv("AMATRIX_ARRAYFIRE_PROBE_GPU"), "1")
  expect_identical(cleared, 0L)

  .amatrix_arrayfire_restore_probe(ns, "0", NULL)
  expect_identical(Sys.getenv("AMATRIX_ARRAYFIRE_PROBE_GPU"), "0")
  expect_null(getOption("amatrix.enable_arrayfire"))
  .amatrix_arrayfire_restore_probe(ns, NA_character_, NULL)
  expect_true(is.na(Sys.getenv("AMATRIX_ARRAYFIRE_PROBE_GPU", unset = NA)))
  expect_identical(cleared, 2L)
})

test_that("amatrix_use_gpu refuses ArrayFire's CPU runtime and keeps the session defaults", {
  skip_if_not(nzchar(system.file(package = "amatrix.arrayfire")), "ArrayFire not installed")
  # A fresh process, because the native library may abort while loading.
  script <- paste0(
    ".libPaths(", paste(deparse(.libPaths()), collapse = " "), ");",
    "Sys.setenv(AMATRIX_ARRAYFIRE_BACKEND='cpu'); Sys.unsetenv('AMATRIX_ARRAYFIRE_PROBE_GPU');",
    "options(amatrix.disable_mlx=TRUE, amatrix.disable_opencl=TRUE, amatrix.disable_metal=TRUE);",
    "suppressPackageStartupMessages(library(amatrix));",
    "if (!amatrix:::.amatrix_arrayfire_loadable()) { cat('not-loadable'); quit(save='no') };",
    "ns <- loadNamespace('amatrix.arrayfire');",
    "msg <- character();",
    "res <- withCallingHandlers(amatrix_use_gpu('arrayfire'), message=function(m) {",
    "msg <<- c(msg, conditionMessage(m)); invokeRestart('muffleMessage') });",
    "if (ns$amatrix_arrayfire_bridge_info()$engine=='mock-c-bridge') {",
    "stopifnot(isFALSE(res), !any(grepl('GPU enabled', msg)),",
    "is.na(Sys.getenv('AMATRIX_ARRAYFIRE_PROBE_GPU',unset=NA)),",
    "amatrix_default_precision()=='strict', amatrix_default_policy()=='auto');",
    "cat('refused-ok'); quit(save='no') };",
    "s <- amatrix_gpu_status(); s <- s[s$backend=='arrayfire',];",
    "stopifnot(identical(res, FALSE), !any(grepl('GPU enabled', msg)),",
    "any(grepl('CPU runtime', msg)), grepl('CPU runtime', s$reason), !s$available,",
    "amatrix_default_precision()=='strict', amatrix_default_policy()=='auto',",
    "is.na(Sys.getenv('AMATRIX_ARRAYFIRE_PROBE_GPU', unset=NA)));",
    "x <- adgeMatrix(diag(2), mode='fast'); stopifnot(x@preferred_backend=='cpu');",
    # An explicit opt-in still works, and the status still says what it is.
    "stopifnot(ns$amatrix_arrayfire_enable_probe(), isFALSE(amatrix_use_gpu('arrayfire', quiet=TRUE)));",
    "s <- amatrix_gpu_status(); s <- s[s$backend=='arrayfire',];",
    "stopifnot(s$available, !s$gpu, grepl('CPU runtime', s$reason),",
    "Sys.getenv('AMATRIX_ARRAYFIRE_PROBE_GPU')=='1'); cat('refused-ok')"
  )
  out <- suppressWarnings(system2(
    file.path(R.home("bin"), "Rscript"), c("--vanilla", "-e", shQuote(script)),
    stdout = TRUE, stderr = TRUE, timeout = 90
  ))
  skip_if(any(grepl("not-loadable", out, fixed = TRUE)), "ArrayFire cannot load here")
  expect_null(attr(out, "status"), info = paste(out, collapse = " "))
  expect_true(any(grepl("refused-ok", out, fixed = TRUE)), info = paste(utils::tail(out, 4L), collapse = " "))
})
