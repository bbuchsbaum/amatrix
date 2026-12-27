# Mote bd-01MAWBFHSPYA4J6BJW30B3JZ7S. R 4.5.1, aarch64-apple-darwin20.
# No RNG. Fast MLX, direct upload of dense and compressed sparse 2x2
# matrices. In a headless process MLX initialized its allocator before
# checking the first stream, aborting R instead of throwing an R error.
test_that("cold direct MLX array construction survives a headless Mac", {
  skip_if_not(identical(Sys.info()[["sysname"]], "Darwin"))
  script <- paste0(
    ".libPaths(", paste(deparse(.libPaths()), collapse = " "), ");",
    "Sys.setenv(AMATRIX_MLX_PROBE_GPU='1');",
    "options(amatrix.optional_backends=FALSE);",
    "suppressPackageStartupMessages(library(amatrix.mlx));",
    "b <- amatrix_mlx_backend();",
    "m <- diag(2);",
    "s <- Matrix::sparseMatrix(i=1:2,j=2:1,x=c(2,3));",
    "dense <- try(b$resident_store('x',m),silent=TRUE);",
    "sparse <- try(b$sparse_resident_store('s',s),silent=TRUE);",
    "if (amatrix_mlx_is_available()) {",
    "stopifnot(isTRUE(b$resident_has('x')),isTRUE(b$sparse_resident_has('s')),",
    "identical(b$resident_materialize('x'),m))",
    "} else if (inherits(dense,'try-error') && inherits(sparse,'try-error')) {",
    "stopifnot(!b$resident_has('x'),!b$sparse_resident_has('s'))",
    "};",
    "cat('allocation-complete')"
  )
  out <- suppressWarnings(system2(
    file.path(R.home("bin"), "Rscript"),
    c("--vanilla", "-e", shQuote(script)), stdout = TRUE, stderr = TRUE,
    timeout = 60
  ))
  expect_null(attr(out, "status"), info = paste(head(out, 2L), collapse = " "))
  expect_true(any(grepl("allocation-complete", out)))
})
