test_that("explicit removal preserves empty margins, implicit zeros and axis names", {
  a <- matrix(c(NA, NaN, NA, NA, 0, 3, NA, 0, -1, NA, 2, 0),
              3L, 4L, dimnames = list(row = letters[1:3], column = LETTERS[1:4]))
  ops <- list(rowSums, colSums, rowMeans, colMeans)
  api <- list(am_rowsums, am_colsums, am_rowmeans, am_colmeans)
  for (m in list(a, t(a), replace(a, c(2L, 7L), c(Inf, -Inf)), a * 0)) {
    for (wrap in list(adgeMatrix, adgCMatrix)) {
      x <- wrap(m, mode = "exact")
      host <- amatrix_materialize_host(x)
      for (op in seq_along(ops)) {
        f <- ops[[op]]
        expected <- f(host, na.rm = TRUE)
        expect_identical(f(x, TRUE), expected)
        expect_identical(api[[op]](x, na.rm = TRUE), expected)
        expect_identical(f(x, FALSE, dims = 1L), f(host))
        if (is(x, "adgCMatrix")) {
          expect_equal(f(x, TRUE, sparseResult = TRUE), f(host, TRUE, sparseResult = TRUE))
        }
      }
    }
  }
})

test_that("short dense reductions preserve labels, tail rows and accumulation order", {
  for (size in c(1:9, 15:17)) {
    a <- matrix(rep(c(3, 1e20, -1e20, 2, 0), each = size), nrow = size,
                dimnames = list(as.character(seq_len(size)), letters[1:5]))
    for (m in list(a, t(a), a[, 1L, drop = FALSE], matrix(-0, 1L, 1L))) {
      x <- adgeMatrix(m, mode = "exact")
      h <- amatrix_materialize_host(x)
      for (f in list(rowSums, colSums, rowMeans, colMeans)) {
        expect_equal(f(x), f(h), tolerance = 1e-10)
        expect_identical(names(f(x)), names(f(h)))
      }
    }
  }
})

test_that("summary option shortcuts keep the live generic's argument rules", {
  x <- adgeMatrix(matrix(c(1, NA_real_, 3, 4), 2L), mode = "exact")
  host <- amatrix_materialize_host(x)
  for (f in list(rowSums, colSums, rowMeans, colMeans)) {
    # Matrix through 1.6-0 has a .local() with no ... for dgeMatrix.
    accepts_extra <- tryCatch({ f(host, sparseResult = TRUE); TRUE },
                              error = function(e) FALSE)
    if (accepts_extra) {
      expect_identical(f(x, TRUE, sparseResult = TRUE), f(host, TRUE, sparseResult = TRUE))
    } else {
      expect_error(f(x, TRUE, sparseResult = TRUE))
    }
  }
  expect_identical(am_rowsums(matrix(1:4, 2)), c(4, 6))
  expect_equal(am_colmeans(matrix(c(NA, 2, 3, 4), 2), TRUE), c(2, 3.5))
})

test_that("default and scoped reductions respect Matrix's non-finite arithmetic", {
  h <- rbind(c(NA, 2, 3), c(NaN, 2, 3), c(NA, NaN, 2), c(NaN, NA, 2),
             c(Inf, 2, 3), c(Inf, -Inf, 1), c(Inf, -Inf, NA), c(NA, Inf, -Inf))
  for (m in list(h, t(h), replace(h, !is.finite(h), NA_real_))) {
    for (make in list(adgeMatrix, adgCMatrix)) {
      x <- make(m, mode = "exact")
      a <- amatrix_materialize_host(x)
      expected <- list(rowSums(a), colMeans(a), rowMeans(a, na.rm = TRUE),
                       colSums(a, TRUE), rowSums(a, FALSE, 1L), colMeans(a, dims = 1L))
      actual <- with_amatrix(wrap = TRUE, code = {
        list(rowSums(x), colMeans(x), rowMeans(x, na.rm = TRUE),
             colSums(x, TRUE), rowSums(x, FALSE, 1L), colMeans(x, dims = 1L))
      })
      expect_identical(actual, expected)
    }
  }
})
