# Mote bd-01MB319H7XKVA770FD8CY41705. Fixed 4 x 3 / 3 x 4, no RNG.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. Strict CPU direct
# and scoped, cold and warm. Fast MLX auto with a deferred resident.
# A signalling and a quiet NA compare identically in R, but can propagate
# differently when the next operation also has an ordinary NaN.
check_margin_payload <- function(x, ref) {
  for (f in list(rowSums, colSums, rowMeans, colMeans)) {
    want <- f(ref)
    got <- f(x)
    expect_identical(got, want)
    expect_identical(NaN + got, NaN + want)
    expect_identical(got * NaN, want * NaN)
    missing <- is.na(want) & !is.nan(want)
    expect_identical(writeBin(unname(got[missing]), raw()), writeBin(unname(want[missing]), raw()))
  }
}

test_that("dense and sparse sums preserve the installed NA in later calculations", {
  m <- matrix(c(NA_real_, 1, 7, 2, 2, NA_real_, -2, 0, 3, 1, 0, 4), 4L)
  wrapped <- with_amatrix(keep_classes = TRUE, code = function(x) {
    list(rowSums(x), colSums(x), rowMeans(x), colMeans(x))
  })
  last <- replace(m, c(4L, 10L, 12L), NA_real_)
  for (a in list(m, t(m), last, t(last), replace(m, c(5L, 9L), c(NaN, Inf)),
                 replace(m, 1L, NaN), replace(m, 1L, NA_real_ + 0),
                 replace(m, c(3L, 7L), c(Inf, -Inf)))) {
    for (sparse in c(FALSE, TRUE)) {
      ref <- Matrix::Matrix(a, sparse = sparse)
      x <- if (sparse) adgCMatrix(ref, mode = "exact") else adgeMatrix(ref, mode = "exact")
      check_margin_payload(x, ref)
      for (i in seq_len(24L)) invisible(list(rowSums(x), colSums(x), rowMeans(x), colMeans(x)))
      check_margin_payload(x, ref)
      expect_identical(lapply(wrapped(ref), function(v) NaN + v),
                       lapply(list(rowSums(ref), colSums(ref), rowMeans(ref), colMeans(ref)),
                              function(v) NaN + v))
    }
  }
})

test_that("deferred MLX S4 margins propagate the installed Matrix missing values", {
  skip_if_not_installed("amatrix.mlx")
  withr::local_options(amatrix.mlx.available = NULL)
  skip_if_not(isTRUE(try(amatrix.mlx::amatrix_mlx_is_available(), silent = TRUE)),
              "mlx backend not available")
  expect_identical(amatrix_backend_health_probe("mlx")$status, "healthy")
  m <- matrix(c(NA_real_, 1, Inf, 2, 2, NaN, -Inf, 0, 3, 1, 0, 4), 4L)
  m[2L, 3L] <- NA_real_
  h <- resident_handle(adgeMatrix(m, mode = "fast", policy = "auto"), "mlx")
  x <- as_adgeMatrix.resident_handle(h, defer_host = TRUE)
  on.exit(amatrix_release_resident(x), add = TRUE)
  check_margin_payload(x, Matrix::Matrix(m, sparse = FALSE))
})
