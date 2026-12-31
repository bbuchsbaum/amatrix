test_that("finite checks match R at vector and scan boundaries", {
  check <- amatrix:::.amatrix_all_finite
  for (x in list(numeric(), integer(), logical(), 1:1000, c(1, NA_integer_),
                 as.double(1:40000), c(0, -0, .Machine$double.xmax, .Machine$double.xmin),
                 as.Date(c("2001-01-01", NA)), complex(real = 1, imaginary = Inf))) {
    expect_identical(check(x), all(is.finite(x)))
  }
  x <- numeric(1048579L)
  expect_true(check(x))
  for (bad in list(NA_real_, Inf, -Inf, NaN)) {
    for (i in c(1L, 1024L, 1025L, 1048576L, 1048577L, length(x))) {
      x[i] <- bad
      expect_false(check(x))
      x[i] <- 0
    }
  }
})

test_that("finite scans check every exponent, including partial groups", {
  check <- amatrix:::.amatrix_all_finite
  finite <- c(0, -0, .Machine$double.xmin, 2^-1074, 1, -1,
              .Machine$double.xmax, -.Machine$double.xmax)
  for (n in 7:23) {
    x <- rep_len(finite, n)
    expect_true(check(x))
    for (bad in c(NA_real_, NaN, Inf, -Inf)) {
      found <- vapply(seq_along(x), function(i) check(replace(x, i, bad)), logical(1))
      expect_false(any(found))
    }
  }
})

test_that("model and metric validation reads the current payload", {
  check <- amatrix:::.amatrix_model_all_finite
  x <- matrix(seq_len(16384L) / 16384, 128L)
  x[1000] <- Inf
  expect_false(check(adgeMatrix(x, mode = "exact")))
  expect_false(check(adgCMatrix(x, mode = "exact")))
  expect_error(am_dist_matrix(adgeMatrix(x, mode = "exact")), "finite")
  x[1000] <- 0
  a <- adgeMatrix(x, mode = "exact")
  g <- crossprod(a)
  expect_true(check(a))
  expect_true(check(g))
  v <- as.matrix(g)
  expect_true(check(v))
  v[1, 1] <- NaN
  expect_false(check(v))
  expect_true(check(g))
  expect_equal(as.matrix(g), base::crossprod(x), tolerance = 1e-10)
})
