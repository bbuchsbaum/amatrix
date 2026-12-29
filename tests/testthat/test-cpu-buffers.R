test_that("CPU buffers cannot be recycled while a slot or a copy still uses them", {
  withr::local_options(list(amatrix.cpu_workspace_mb = 2, amatrix.optional_backends = FALSE))
  gc()
  amatrix_gc()
  on.exit(amatrix_gc(), add = TRUE)
  stats <- function() amatrix_memory_stats()$cpu_workspace
  before <- stats()
  expect_identical(before$buffers, 0L)
  expect_equal(before$max_bytes, 2 * 1024^2)
  set.seed(231)
  h <- matrix(rnorm(257L^2), 257L)
  x <- adgeMatrix(h, mode = "exact")
  a <- x %*% x
  escaped <- a@x
  alias <- a
  alias@x[2L] <- -123
  rm(a)
  gc()
  expect_identical(stats()$buffers, 0L)
  expect_equal(escaped, as.vector(h %*% h), tolerance = 1e-10)
  expect_identical(alias@x[2L], -123)
  g <- crossprod(x)
  saved <- serialize(g, NULL)
  expect_equal(diag(g), diag(crossprod(h)), tolerance = 1e-10)
  expect_equal(as.matrix(g %*% rep(1, 257)), crossprod(h) %*% rep(1, 257), tolerance = 1e-10)
  rm(g)
  gc()
  idle <- stats()
  expect_gt(idle$buffers, 0L)
  expect_lte(idle$bytes, idle$max_bytes)
  b <- x * 3
  expect_gt(stats()$reuses, before$reuses)
  expect_identical(as.matrix(b), h * 3)
  expect_equal(escaped, as.vector(h %*% h), tolerance = 1e-10)
  expect_equal(as.matrix(unserialize(saved)), crossprod(h), tolerance = 1e-10)
  expect_identical(stats()$buffers, 0L)
  amatrix_gc()
  expect_identical(as.matrix(b), h * 3)
})

test_that("CPU workspace respects byte limits, disabled reuse and explicit clearing", {
  withr::local_options(list(amatrix.cpu_workspace_mb = 1, amatrix.optional_backends = FALSE))
  gc()
  amatrix_gc()
  on.exit(amatrix_gc(), add = TRUE)
  stats <- function() amatrix_memory_stats()$cpu_workspace
  x <- adgeMatrix(matrix(as.double(seq_len(256L^2)), 256L), mode = "exact")
  values <- lapply(seq_len(6), function(i) x * i)
  rm(values)
  gc()
  expect_identical(stats()$buffers, 2L)
  expect_equal(stats()$bytes, 1024^2)
  s <- adgCMatrix(Matrix::sparseMatrix(i = 1:256, j = 256:1, x = rep(1, 256)))
  expect_identical(as.matrix(s %*% x), as.matrix(x)[256:1, ])
  expect_identical(as.matrix(x %*% s), as.matrix(x)[, 256:1])
  gc()
  expect_lte(stats()$bytes, 1024^2)
  amatrix_gc()
  expect_equal(stats()$bytes, 0)
  withr::with_options(list(amatrix.cpu_workspace_mb = 128), {
    expect_equal(stats()$max_bytes, 64 * 1024^2)
  })
  withr::with_options(list(amatrix.cpu_workspace_mb = 0), {
    old <- stats()$reuses
    z <- x + x
    expect_equal(as.matrix(z), 2 * as.matrix(x))
    rm(z)
    gc()
    expect_equal(stats()$max_bytes, 0)
    expect_equal(stats()$bytes, 0)
    expect_equal(stats()$reuses, old)
  })
})

test_that("arithmetic covers uneven tails across worker thresholds", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.cpu_threads = 4L))
  for (threshold in c(131072L, 262144L, 393216L)) {
    for (n in threshold + c(-1L, 0L, 3L)) {
      a <- rep_len(c(0, -0, -1, 3, 0.5, 11, 8), n)
      a[(n - 2L):n] <- c(NA_real_, -Inf, 13)
      b <- rep_len(c(3, -4, 9, 0, 1), n)
      x <- adgeMatrix(matrix(a, ncol = 1L), mode = "exact")
      y <- adgeMatrix(matrix(b, ncol = 1L), mode = "exact")
      expect_identical((x + y)@x, a + b)
      expect_identical((x - y)@x, a - b)
      expect_identical((x * 2)@x, a * 2)
      expect_identical((3 / x)@x, 3 / a)
    }
  }
})

test_that("fresh and recycled output pages give the same dense arithmetic", {
  withr::local_options(list(amatrix.optional_backends = FALSE, amatrix.cpu_threads = 4L,
                           amatrix.cpu_workspace_mb = 0))
  on.exit(amatrix_gc(), add = TRUE)
  n <- 131075L
  a <- rep_len(c(0, -0, NA_real_, NaN, Inf, -Inf, 3.5, -1, 8), n)
  b <- rep_len(c(1, -1, 7), n)
  x <- adgeMatrix(matrix(a, ncol = 1L), mode = "exact")
  y <- adgeMatrix(matrix(b, ncol = 1L), mode = "exact")
  stats <- function() amatrix_memory_stats()$cpu_workspace
  gc()
  amatrix_gc()
  initial <- stats()$reuses
  cold <- (x * 2)@x
  expect_identical(cold, a * 2)
  expect_identical((x + y)@x, a + b)
  expect_identical((3 / x)@x, 3 / a)
  expect_equal(stats()$reuses, initial)
  withr::with_options(list(amatrix.cpu_workspace_mb = 2), {
    tmp <- x + y
    rm(tmp)
    gc()
    before <- stats()$reuses
    warm <- (x * 2)@x
    expect_equal(stats()$reuses, before + 1)
    expect_identical(warm, cold)
    gc()
    expect_identical((x - y)@x, a - b)
    expect_identical(warm, a * 2)
  })
})
