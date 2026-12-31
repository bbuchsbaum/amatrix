# Mote bd-01MB1JFYQ6Q9YQ5BHMZ0R2E1RM. Synthetic 32 and 512 square paired
# timings. No RNG or device execution. R 4.5.1 aarch64-apple-darwin20.
# The automatic fast report combined different preferred backends for the
# same cases, even when one process used a CPU throughout.
test_that("automatic core timings cannot mix device preferences for one shape", {
  script <- testthat::test_path("..", "..", "tools", "summarize-matrix-core.R")
  skip_if_not(file.exists(script), "source tree required")
  env <- new.env(parent = globalenv())
  sys.source(script, envir = env)
  dir <- withr::local_tempdir()
  save <- function(d) {
    path <- tempfile(tmpdir = dir, fileext = ".csv")
    write.csv(d, path, row.names = FALSE)
    path
  }
  ops <- c("addition", "column_means", "dense_gram", "dense_product",
           "dense_sparse", "matrix_vector", "row_sums", "scaling",
           "sparse_dense", "sparse_gram", "sparse_product", "sparse_scaling",
           "sparse_sums", "subset")
  d <- expand.grid(n = c(32L, 512L), op = ops, round = 1:2)
  d <- transform(d, Matrix_us = 8, amatrix_us = 4, speedup = 2,
                 Matrix_bytes = 0, amatrix_bytes = 0, size_fallbacks = 0,
                 precision = "fast", preferred = "mlx")
  report <- function(...) env$summarize_core(c(...), FALSE, 2L)
  expect_error(report(save(d), save(transform(d, preferred = "cpu"))), "preferences")
  invalid <- d
  invalid$preferred[1L] <- "cpu"
  expect_error(report(save(invalid)), "preferences")
  d$preferred[d$n == 32L] <- "cpu"
  res <- report(save(d), save(d[nrow(d):1L, ]))
  expect_identical(res$preferred, ifelse(res$n == 32L, "cpu", "mlx"))
})
