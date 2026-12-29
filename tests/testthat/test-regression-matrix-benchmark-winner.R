# Mote bd-01MB0DT4GRR89THHHWFREEHXKB. R 4.5.1 aarch64-apple-darwin20.
# Deterministic, synthetic CPU timings (no seed). Strict 32/512 square
# functions and the 78-case fast routing grid, cold, reuse and chains.
# The label "matrix" means keep_classes or as.matrix, not the winner.
test_that("both timing reports identify the faster implementation", {
  tools <- testthat::test_path("..", "..", "tools")
  core <- file.path(tools, "summarize-matrix-core.R")
  route <- file.path(tools, "summarize-matrix-routing.R")
  skip_if_not(file.exists(core) && file.exists(route), "source tree required")
  dir <- withr::local_tempdir()
  withr::local_envvar(AMATRIX_BENCH_ROUNDS = "1")
  report <- function(script, d, mode = NULL) {
    files <- replicate(if (is.null(mode)) 1L else 3L, {
      path <- tempfile(tmpdir = dir, fileext = ".csv")
      write.csv(d, path, row.names = FALSE)
      shQuote(path)
    })
    system2(file.path(R.home("bin"), "Rscript"),
            c("--vanilla", shQuote(script), mode, files), stdout = TRUE, stderr = TRUE)
  }
  ops <- c("addition", "column_means", "dense_gram", "dense_product", "dense_sparse",
           "matrix_vector", "row_sums", "scaling", "sparse_dense", "sparse_gram",
           "sparse_product", "sparse_scaling", "sparse_sums", "subset")
  core_data <- transform(expand.grid(n = c(32L, 512L), op = ops), round = 1L,
                         Matrix_us = 2, amatrix_us = 1, speedup = 2, Matrix_bytes = 0,
                         amatrix_bytes = 0, scope = "with_amatrix(keep_classes = TRUE)")
  expect_true(any(grepl("amatrix was faster than Matrix in 28/28", report(core, core_data),
                        fixed = TRUE)))

  env <- new.env(parent = globalenv())
  sys.source(route, envir = env)
  routes <- transform(env$routing_grid("matrix"), precision = "fast", output = "matrix",
                      result_device = "cpu", relative_error = 0, fallbacks = 0,
                      repetitions = ifelse(n == 32, 101, 9), wins = 0,
                      Matrix_ms = 1, amatrix_ms = 2, speedup = 0.5)
  expect_true(any(grepl("amatrix was faster than Matrix in 0/78", report(route, routes, "matrix"),
                        fixed = TRUE)))
})
