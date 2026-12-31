# Mote bd-01MB6N5TQ5C4DFNGTKMK9ZTNG9. R 4.5.1 aarch64-apple-darwin20.
# Deterministic, cold ArrayFire CPU or stub, strict session, 2x2 fast input.
test_that("a CPU-only or stub installation cannot qualify as a GPU", {
  skip_if_not(nzchar(system.file(package = "amatrix.arrayfire")))
  script <- paste0(
    ".libPaths(", paste(deparse(.libPaths()), collapse = " "), ");",
    "Sys.setenv(AMATRIX_ARRAYFIRE_BACKEND='cpu', AMATRIX_ARRAYFIRE_PROBE_GPU='1');",
    "options(amatrix.disable_mlx=TRUE, amatrix.disable_opencl=TRUE, amatrix.disable_metal=TRUE, amatrix.enable_arrayfire=FALSE);",
    "suppressPackageStartupMessages(library(amatrix));",
    "if (!amatrix:::.amatrix_arrayfire_loadable()) { cat('not-loadable'); quit(save='no') };",
    "stopifnot(isFALSE(amatrix_use_gpu('arrayfire', quiet=TRUE)),",
    "isFALSE(amatrix_has_accelerator()), isFALSE(getOption('amatrix.enable_arrayfire')),",
    "Sys.getenv('AMATRIX_ARRAYFIRE_PROBE_GPU')=='1',",
    "adgeMatrix(diag(2), mode='fast')@preferred_backend=='cpu',",
    "amatrix_default_precision()=='strict'); cat('cpu-only-ok')"
  )
  out <- suppressWarnings(system2(file.path(R.home("bin"), "Rscript"),
    c("--vanilla", "-e", shQuote(script)), stdout = TRUE, stderr = TRUE, timeout = 90))
  skip_if(any(grepl("not-loadable", out, fixed = TRUE)))
  expect_null(attr(out, "status"), info = paste(out, collapse = " "))
  expect_true(any(grepl("cpu-only-ok", out, fixed = TRUE)))
})
