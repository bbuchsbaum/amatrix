# Mote bd-01MAZ8EW216AYYPWZ652KFFKNM
# Seed 982, 1024 x 1024 ordinary double matrix, CPU, strict, cold.
# R 4.5.1, arm64-apple-darwin20. A single slot write copied both
# the original read-only view and the value to be changed.
test_that("duplicating host values leaves the source attached until a write", {
  if (!isTRUE(capabilities("profmem"))) skip("R was built without memory profiling")
  set.seed(982)
  source <- matrix(rnorm(1024L^2), 1024L)
  a <- adgeMatrix(source, mode = "exact")
  alias <- a
  view <- as.matrix(a)
  log <- tempfile()
  on.exit(unlink(log), add = TRUE)
  utils::Rprofmem(log, threshold = 8 * length(source) - 1)
  tryCatch(a@x[1L] <- 120, finally = utils::Rprofmem(NULL))
  large <- grep("^[0-9]+ ", readLines(log, warn = FALSE))
  expect_lte(length(large), 1L)
  expect_identical(a@x[1L], 120)
  expect_identical(view, source)
  expect_identical(as.matrix(alias), source)
  expect_identical(a@x[-1L], source[-1L])
})

test_that("copied host views retain their attributes and independent values", {
  x <- matrix(seq_len(4096L) + 0, 64L,
              dimnames = list(rows = letters[1L + (1:64) %% 26], cols = NULL))
  a <- adgeMatrix(x, mode = "exact")
  y <- as.matrix(a)
  attr(y, "note") <- list(totals = colSums(x))
  expected <- y
  y[4, 5] <- -5
  expect_identical(expected[4, 5], x[4, 5])
  expect_identical(attributes(y), attributes(expected))
  expect_identical(as.matrix(a), x)
  z <- y
  z[4, 5] <- -20
  expect_identical(unname(y[4, 5]), -5)
  expect_identical(unname(z[4, 5]), -20)
  expect_identical(unserialize(serialize(y, NULL)), y)
})
