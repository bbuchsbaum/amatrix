test_that("setup reports validate pairs and separate devices, processes and block costs", {
  script <- testthat::test_path("..", "..", "tools", "summarize-matrix-setup.R")
  skip_if_not(file.exists(script), "source tree required")
  env <- new.env(parent = globalenv())
  sys.source(script, envir = env)
  tmp <- withr::local_tempdir()
  save <- function(d) {
    file <- tempfile(tmpdir = tmp, fileext = ".csv")
    write.csv(d, file, row.names = FALSE)
    file
  }
  a <- expand.grid(n = c(1, 4, 16), count = 2^(0:5), round = 1:3)
  a$Matrix_us <- c(3, 10, 110)[a$round]
  a$amatrix_us <- c(1, 20, 100)[a$round]
  a$speedup <- a$Matrix_us / a$amatrix_us
  report <- function(...) env$summarize_setup(c(...), "blocks", 3)
  first <- save(a)
  b <- transform(a, Matrix_us = amatrix_us, speedup = 1)
  both <- report(first, save(b[nrow(b):1L, ]))
  expect_equal(nrow(both), 18L)
  expect_true(all(both$minimum_process_speedup == 1 & both$maximum_process_speedup == 1.1))
  expect_true(all(both$speedup == 1 & both$process_wins == 1 & both$wins == 2))
  expect_true(all(both$processes == 2 & both$rounds == 6))
  expect_true(all(report(first)$speedup == 1.1))
  expect_error(report(first, first), "exactly once")
  expect_error(report(first, save(transform(a, enabled = "mlx"))), "devices")
  expect_error(report(save(transform(a, prepared = TRUE))), "exclude setup")
  expect_error(report(save(a[-1L, ])), "grid")
  expect_error(report(save(a[c(1L, 1L, 3:nrow(a)), ])), "grid")
  expect_error(report(save(transform(a, speedup = 0.5))), "speedup")
  expect_error(report(save(transform(a, Matrix_us = Inf))), "timing")
  inputs <- expand.grid(n = c(1, 4, 16, 32), op = c("rowSums", "colSums", "rowMeans", "colMeans"),
                        series = c(1, 2, 8, 32, "repeated"), round = 1:2)
  inputs <- transform(inputs, Matrix_us = 8, amatrix_us = 4, speedup = 2, preferred = "mlx")
  d <- env$summarize_setup(save(inputs), "margins", 2)
  expect_equal(nrow(d), 80L)
  expect_true(all(d$device == "mlx" & d$wins == 2))
  expect_true(all(d$storage == "dense" & !d$na_rm))
  fresh <- transform(inputs[inputs$series == "1", ], series = "single-pass",
                     scope = "s4", storage = "dense", na_rm = FALSE)
  passes <- env$summarize_setup(save(fresh), "margins", 2, single_pass = TRUE)
  expect_equal(nrow(passes), 16L)
  expect_true(all(passes$wins == 2L & passes$series == "single-pass"))
  expect_error(env$summarize_setup(save(fresh), "margins", 2), "grid")
  expect_error(env$summarize_setup(c(save(inputs), save(fresh)), "margins", 2, TRUE), "grid")
  expect_error(env$summarize_setup(save(fresh[-1L, ]), "margins", 2, TRUE), "grid")
  expect_error(env$summarize_setup(save(fresh), "blocks", 2, TRUE), "requires --margins")
  explicit <- transform(inputs, storage = "sparse", na_rm = TRUE)
  sp <- env$summarize_setup(save(explicit), "margins", 2)
  expect_true(all(sp$storage == "sparse" & sp$na_rm & sp$scope == "s4"))
  kept <- transform(explicit, scope = "matrix")
  expect_true(all(env$summarize_setup(save(kept), "margins", 2)$scope == "matrix"))
  expect_error(env$summarize_setup(c(save(explicit), save(kept)), "margins", 2),
               "different reduction settings")
  expect_error(env$summarize_setup(save(transform(kept, scope = "wrong")), "margins", 2),
               "Invalid reduction settings")
  expect_error(env$summarize_setup(c(save(inputs), save(explicit)), "margins", 2),
               "different reduction settings")
  expect_error(env$summarize_setup(save(transform(inputs, na_rm = TRUE)), "margins", 2),
               "Invalid reduction settings")
  expect_error(env$summarize_setup(save(inputs), "single", 2), "grid")
  single <- expand.grid(n = c(1, 4, 16, 32), round = 1:2,
                        op = c("product", "gram", "tgram", "rows", "cols", "row_means", "col_means"))
  single <- transform(single, Matrix_us = 8, amatrix_us = 4, speedup = 2)
  literal <- transform(single, settings = "literal")
  expect_true(all(env$summarize_setup(save(single), "single", 2)$settings == "default"))
  expect_true(all(env$summarize_setup(save(literal), "single", 2)$settings == "literal"))
  expect_error(env$summarize_setup(c(save(single), save(literal)), "single", 2),
               "different block settings")
  expect_error(env$summarize_setup(save(transform(single, settings = "other")), "single", 2),
               "Invalid block settings")
  grouped <- expand.grid(n = c(1L, 4L, 16L, 32L),
                         op = c("sums", "margins", "summary", "products", "product_means", "qr"),
                         round = 1:2)
  grouped <- transform(grouped, Matrix_us = 5, amatrix_us = 4, speedup = 1.25)
  test <- env$summarize_setup(save(grouped), "grouped", 2)
  expect_equal(nrow(test), 24L)
  expect_true(all(test$wins == 2L & test$speedup == 1.25))
  expect_error(env$summarize_setup(save(grouped), "single", 2), "grid")
  expect_error(env$summarize_setup(save(grouped[-1L, ]), "grouped", 2), "grid")
  reductions <- c("sum", "prod", "min", "max", "range", "mean")
  scalars <- expand.grid(n = c(2L, 4L, 16L, 32L, 64L), round = 1:2,
                         op = c(reductions, paste0(reductions, ".na.rm"), "nnzero", "anyNA",
                                "is.na", "is.nan", "is.infinite", "is.finite", "as.integer",
                                "as.logical", "rep"), stringsAsFactors = FALSE)
  scalars <- transform(scalars, enabled = "cpu", Matrix_us = 3, amatrix_us = 2,
                       speedup = 1.5, calls = ifelse(startsWith(op, "is."), 48L, 512L))
  report <- env$summarize_setup(save(scalars), "scalars", 2)
  expect_equal(nrow(report), 105L)
  expect_true(all(report$wins == 2L & report$speedup == 1.5))
  expect_error(env$summarize_setup(save(scalars[-1L, ]), "scalars", 2), "grid")
  expect_error(env$summarize_setup(save(transform(scalars, calls = 512L)), "scalars", 2),
               "batch settings")
  once <- transform(scalars, series = "single-pass", calls = 257L)
  first <- env$summarize_setup(save(once), "scalars", 2, single_pass = TRUE)
  expect_equal(nrow(first), 105L)
  expect_true(all(first$series == "single-pass" & first$wins == 2L))
  expect_error(env$summarize_setup(save(once), "scalars", 2), "batch settings")
  expect_error(env$summarize_setup(c(save(once), save(scalars)), "scalars", 2, TRUE), "grid")
  expect_error(env$summarize_setup(save(scalars), "margins", 2), "grid")
  withr::local_envvar(AMATRIX_BENCH_ROUNDS = "2")
  files <- c(save(inputs), save(inputs), save(transform(inputs, Matrix_us = 4, speedup = 1)))
  cli <- function(check) {
    suppressWarnings(system2(file.path(R.home("bin"), "Rscript"),
      c("--vanilla", shQuote(script), "--margins", check, shQuote(files)),
      stdout = TRUE, stderr = TRUE))
  }
  expect_null(attr(cli("--require-faster"), "status"))
  strict <- cli("--require-every-process")
  expect_identical(attr(strict, "status"), 1L)
  expect_true(any(grepl("process tied or lost", strict, fixed = TRUE)))
})
