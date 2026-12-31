test_that("scalar products preserve special values across vector and worker boundaries", {
  withr::local_options(list(amatrix.cpu_threads = 2L))
  for (n in c(1:19, 262143L, 262144L, 262149L)) {
    a <- rep_len(c(1, 1.25, 2^-1022, 0, -0, NA_real_, NaN, Inf, -Inf), n)
    x <- new("dgeMatrix", Dim = c(n, 1L), x = a)
    wrapped <- adgeMatrix(x, mode = "exact")
    for (s in c(-3, 0, 0.125)) {
      expected <- (x * s)@x
      actual <- (wrapped * s)@x
      expect_identical(actual, expected)
      expect_identical(1 / actual, 1 / expected)
      expect_identical((s * wrapped)@x, expected)
      expect_identical((s / wrapped)@x, (s / x)@x)
      expect_identical((wrapped / s)@x, (x / s)@x)
      expect_identical(1 / (wrapped / s)@x, 1 / (x / s)@x)
    }
  }
})

test_that("repeated reverse division preserves special values across worker choices", {
  withr::local_options(list(amatrix.cpu_threads = 2L, amatrix.cpu_workspace_mb = 8))
  for (n in c(131073L, 393217L)) {
    options(amatrix.cpu_workspace_mb = if (n == 131073L) 0 else 8)
    v <- rep_len(c(1, 3, -7, 0, -0, Inf, -Inf, NA_real_, NaN, 2^-1022), n)
    a <- new("dgeMatrix", Dim = c(n, 1L), x = v)
    x <- adgeMatrix(a, mode = "exact")
    ref <- (3 / a)@x
    # Include both fresh and recycled output pages and the resampling boundary.
    count <- if (n == 131073L) 68L else 9L
    for (i in seq_len(count)) {
      if (i == 6L) gc()
      actual <- (3 / x)@x
      expect_identical(actual, ref)
      expect_identical(1 / actual[4:7], 1 / ref[4:7])
    }
    expect_identical(x@x, v)
  }
})

test_that("parallel arithmetic covers every element including uneven tails", {
  withr::local_options(list(amatrix.cpu_threads = 1L))
  set.seed(4877)
  for (dims in list(c(513L, 513L), c(1025L, 1027L))) {
    n <- prod(dims)
    a <- matrix(rnorm(n), dims[1L], dimnames = list(as.character(seq_len(dims[1L])), NULL))
    b <- matrix(rnorm(n), dims[1L], dimnames = dimnames(a))
    cells <- c(1L, n %/% 4L, n %/% 2L, 3L * (n %/% 4L), n - 1L, n)
    a[cells] <- c(NA, NaN, 0, -0, Inf, -Inf)
    b[rev(cells)] <- c(NA, NaN, 0, -0, Inf, -Inf)
    x <- adgeMatrix(a, mode = "exact")
    y <- adgeMatrix(b, mode = "exact")
    for (expr in alist(x + y, x - y, x * y, x / y, x * x, 3 + x, 3 - x,
                       x - 3, x * 2, 2 / x, x / 2)) {
      expected <- as.matrix(eval(expr))
      actual <- withr::with_options(list(amatrix.cpu_threads = 4L), eval(expr))
      expect_identical(as.matrix(actual), expected)
      expect_identical(1 / actual@x[cells], 1 / expected[cells])
    }
    expect_identical(as.matrix(x), a)
    expect_identical(as.matrix(y), b)
  }
})
