# Mote bd-01MB06MPNDB5BP5G7J076ZM97K. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. No seed. Cold strict CPU. Fill the 64 workspace slots
# with 256x256 doubles, then switch to 257x257 with free bytes remaining.
test_that("a full pool admits a new size after the old workload ends", {
  withr::local_options(list(amatrix.cpu_workspace_mb = 64, amatrix.optional_backends = FALSE))
  gc()
  amatrix_gc()
  on.exit(amatrix_gc(), add = TRUE)
  stats <- function() amatrix_memory_stats()$cpu_workspace
  x <- adgeMatrix(matrix(1, 256L, 256L), mode = "exact")
  y <- adgeMatrix(matrix(2, 257L, 257L), mode = "exact")
  first <- lapply(seq_len(64L), function(i) x * i)
  rm(first)
  gc()
  expect_identical(stats()$buffers, 64L)
  before <- stats()$reuses
  second <- y * 3
  rm(second)
  gc()
  third <- y * 4
  expect_equal(stats()$reuses, before + 1)
  expect_lte(stats()$buffers, 64L)
  expect_lte(stats()$bytes, stats()$max_bytes)
  expect_identical(third@x, rep(8, 257L^2))
})
