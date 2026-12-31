# Mote bd-01MAW9HW1QJXVSZ7G2DV04DPEE. R 4.5.1, aarch64-apple-darwin20.
# No RNG. ArrayFire 3.10.0, fast, cold startup, 2 x 2 CPU fallback.
# With no visible OpenCL device the linked library can abort during
# loadNamespace(), before the first ArrayFire bridge or R error handler.
test_that("optional ArrayFire discovery cannot kill a CPU session", {
  skip_if_not(nzchar(system.file(package = "amatrix.arrayfire")), "ArrayFire not installed")
  script <- paste0(
    ".libPaths(", paste(deparse(.libPaths()), collapse = " "), ");",
    "options(amatrix.disable_mlx=TRUE, amatrix.disable_opencl=TRUE, ",
    "amatrix.disable_metal=TRUE, amatrix.optional_backends=TRUE);",
    "suppressPackageStartupMessages(library(amatrix));",
    "libs <- Sys.getenv('R_LIBS', unset=NA);",
    "backends <- amatrix_backend_names();",
    "stopifnot('cpu' %in% backends, identical(backends, amatrix_backend_names()),",
    "identical(libs, Sys.getenv('R_LIBS', unset=NA)));",
    "if (!('arrayfire' %in% backends)) {",
    "s <- amatrix_gpu_status();",
    "stopifnot(nzchar(s$reason[s$backend=='arrayfire']),",
    "!amatrix:::.am_af_ok());",
    # Only a package that is refused for its version stays loaded.
    "stopifnot(!isNamespaceLoaded('amatrix.arrayfire') ||",
    "!is.na(amatrix:::.amatrix_backend_contract_problem('amatrix.arrayfire'))) };",
    "x <- adgeMatrix(diag(2L), mode='exact');",
    "stopifnot(all(as.matrix(x %*% x)==diag(2L))); cat('cpu-ok')"
  )
  out <- suppressWarnings(system2(
    file.path(R.home("bin"), "Rscript"), c("--vanilla", "-e", shQuote(script)),
    stdout = TRUE, stderr = TRUE, timeout = 90
  ))
  expect_null(attr(out, "status"), info = paste(head(out, 2L), collapse = " "))
  expect_true(any(grepl("cpu-ok", out, fixed = TRUE)))
})
