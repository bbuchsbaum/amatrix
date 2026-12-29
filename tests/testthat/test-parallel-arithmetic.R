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
