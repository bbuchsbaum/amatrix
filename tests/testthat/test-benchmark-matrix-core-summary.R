test_that("paired Matrix reports require a complete, consistent timing grid", {
  script <- testthat::test_path("..", "..", "tools", "summarize-matrix-core.R")
  skip_if_not(file.exists(script), "source tree required")
  env <- new.env(parent = globalenv())
  sys.source(script, envir = env)
  ops <- c("addition", "column_means", "dense_gram", "dense_product",
           "dense_sparse", "matrix_vector", "row_sums", "scaling",
           "sparse_dense", "sparse_gram", "sparse_product", "sparse_scaling",
           "sparse_sums", "subset")
  d <- expand.grid(n = c(32, 512), op = ops, round = 1:3, stringsAsFactors = FALSE)
  # The paired median ratio is 1.1. Dividing the two medians would give 0.5.
  d$Matrix_us <- c(3, 10, 110)[d$round]
  d$amatrix_us <- c(1, 20, 100)[d$round]
  d$speedup <- d$Matrix_us / d$amatrix_us
  d$Matrix_bytes <- d$amatrix_bytes <- 0
  tmp <- withr::local_tempdir()
  save <- function(data) {
    file <- tempfile(tmpdir = tmp, fileext = ".csv")
    write.csv(data, file, row.names = FALSE)
    file
  }
  run <- save(d)
  report <- function(...) env$summarize_core(c(...), tiny = FALSE, rounds = 3)
  result <- report(run, save(d[nrow(d):1L, ]))
  expect_equal(nrow(result), 28L)
  expect_true(all(result$speedup == 1.1 & result$wins == 4L & result$rounds == 6L))
  expect_error(report(run, run), "exactly once")
  expect_error(report(save(d[-1L, ])), "grid")
  expect_error(report(save(d[c(2L, 2:nrow(d)), ])), "grid")
  expect_error(report(save(subset(d, round < 3))), "grid")
  expect_error(env$summarize_core(run, TRUE, 3), "grid")
  expect_error(report(save(transform(d, speedup = 7))), "speedup")
  expect_error(report(save(transform(d, Matrix_us = Inf))), "timing")
  expect_error(report(run, save(transform(d, scope = "with_amatrix(wrap = TRUE)"))), "dispatch modes")
  exact <- transform(d, scope = "with_amatrix(keep_classes = TRUE)")
  expect_identical(unique(report(save(exact))$mode), "matrix")
  expect_identical(unique(report(save(transform(exact, precision = "fast", size_fallbacks = 0)))$mode),
                   "auto-matrix")
  expect_error(report(run, save(exact)), "dispatch modes")
  exact$scope[1L] <- "with_amatrix(wrap = TRUE)"
  expect_error(report(save(exact)), "Invalid scope")

  withr::local_envvar(AMATRIX_BENCH_ROUNDS = "3")
  gate <- function(path, check = "--require-faster") {
    suppressWarnings(system2(file.path(R.home("bin"), "Rscript"),
      c("--vanilla", shQuote(script), check, shQuote(path)),
      stdout = TRUE, stderr = TRUE))
  }
  expect_null(attr(gate(run), "status"))
  fast <- transform(d, Matrix_us = amatrix_us * 2, speedup = 2)
  slow <- transform(d, Matrix_us = amatrix_us / 2, speedup = 0.5)
  series <- c(save(fast), save(slow), save(fast))
  paired <- report(series)
  expect_true(all(paired$speedup == 2 & paired$process_wins == 2L & paired$processes == 3L))
  expect_true(all(paired$minimum_process_speedup == 0.5 & paired$maximum_process_speedup == 2))
  expect_null(attr(gate(series), "status"))
  expect_null(attr(gate(series[-2L], "--require-every-process"), "status"))
  expect_identical(attr(gate(series, "--require-every-process"), "status"), 1L)
  for (ratio in c(1, 0.8)) {
    change <- d$n == 32 & d$op == "subset"
    d$Matrix_us[change] <- d$amatrix_us[change] * ratio
    d$speedup[change] <- ratio
    failure <- gate(save(d))
    expect_identical(attr(failure, "status"), 1L)
    expect_true(any(grepl("Ties or losses in subset(32)", failure, fixed = TRUE)))
  }
})
