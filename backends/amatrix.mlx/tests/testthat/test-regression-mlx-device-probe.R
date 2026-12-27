# Mote bd-01MAW9BNQ3VHEE145YRXF55F5X. No RNG. R 4.5.1 aarch64-apple-darwin20.
# MLX fast, cold, 2 x 2 input. With no visible Metal devices an explicit
# probe crashed in mlx_default_gpu_stream_new() before any work ran.
test_that("an explicit MLX probe survives a Mac with no visible GPU", {
  skip_if_not(identical(Sys.info()[["sysname"]], "Darwin"))
  script <- paste0(
    ".libPaths(", paste(deparse(.libPaths()), collapse = " "), ");",
    "Sys.setenv(AMATRIX_MLX_PROBE_GPU='1');",
    "options(amatrix.optional_backends=FALSE);",
    "suppressPackageStartupMessages(library(amatrix.mlx));",
    "ok <- amatrix_mlx_is_available();",
    "stopifnot(identical(ok, TRUE) || identical(ok, FALSE));",
    # Even the MLX CPU stream initializes its Metal scheduler.
    "if (!ok) try(amatrix_mlx_backend()$qr(diag(2L)), silent = TRUE);",
    "x <- amatrix::adgeMatrix(diag(2L), mode='exact');",
    "stopifnot(all(as.matrix(x %*% x) == diag(2L)));",
    "cat('probe-complete', ok)"
  )
  out <- suppressWarnings(system2(
    file.path(R.home("bin"), "Rscript"),
    c("--vanilla", "-e", shQuote(script)), stdout = TRUE, stderr = TRUE,
    timeout = 60
  ))
  expect_null(attr(out, "status"), info = paste(head(out, 2L), collapse = " "))
  expect_true(any(grepl("probe-complete (TRUE|FALSE)", out)))
})
