test_that("routing reports require consistent devices, errors and complete repetitions", {
  script <- testthat::test_path("..", "..", "tools", "summarize-matrix-routing.R")
  skip_if_not(file.exists(script), "source tree required")
  env <- new.env(parent = globalenv())
  sys.source(script, envir = env)
  d <- expand.grid(n = c(32L, 512L, 1024L, 1280L, 1536L, 2048L),
                   scenario = c("named-gram", "named-chain", "named-cold"),
                   stringsAsFactors = FALSE)
  d$width <- d$n
  d$sparse_nnz <- 0L
  d <- rbind(d, data.frame(n = 4096L, scenario = "named-cold",
                           width = c(1L, 16L, 64L, 128L, 256L, 512L), sparse_nnz = 1000000L))
  d$precision <- "fast"
  d$result_device <- ifelse(d$n <= 512, NA, "accelerator")
  d$relative_error <- ifelse(d$n <= 512, 1e-13, 1e-6)
  d$fallbacks <- 0
  d$repetitions <- ifelse(d$n == 32, 101L, 9L)
  d$wins <- ifelse(d$n == 32, 66L, 6L)
  d$output <- "matrix"
  d$Matrix_ms <- 3
  d$amatrix_ms <- 2
  d$speedup <- 1.25
  folder <- withr::local_tempdir()
  save <- function(data) {
    file <- tempfile(tmpdir = folder, fileext = ".csv")
    write.csv(data, file, row.names = FALSE)
    file
  }
  a <- save(d)
  b <- save(transform(d, speedup = 1.1))
  run <- function(third) env$summarize_routes(c(a, b, save(third)), "named")
  result <- run(transform(d, speedup = 1.8))
  expect_equal(nrow(result), 24L)
  expect_true(all(result$speedup == 1.25 & result$wins == ifelse(result$n == 32, 198L, 18L)))
  expect_true(all(result$device[result$n <= 512] == "cpu"))
  expect_error(env$summarize_routes(c(a, a, b), "named"), "exactly once")
  expect_error(run(d[-1, ]), "Incomplete")
  expect_error(run(rbind(d, d[1, ])), "duplicate")
  expect_error(run(transform(d, result_device = "metal")), "Device changed")
  expect_error(run(transform(d, output = "slot")), "mixed modes")
  expect_error(run(transform(d, relative_error = 1e-6)), "numerical")
  expect_error(run(transform(d, fallbacks = 1)), "fallback")
  expect_error(run(transform(d, wins = 12L)), "timing")
  expect_error(run(transform(d, wins = 0L)), "timing")
  expect_error(run(transform(d, speedup = Inf)), "timing")
  keep <- transform(d, scenario = sub("^named-", "keep-", scenario))
  files <- replicate(3L, save(keep))
  expect_equal(nrow(env$summarize_routes(files, "keep")), 24L)
  expect_error(env$summarize_routes(files, "named"), "Incomplete")
  expect_error(env$summarize_routes(c(a, files[1:2]), "keep"), "Incomplete")
})
