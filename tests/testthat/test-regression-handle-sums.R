# Mote bd-01MB2ZTMKDS7H6JTVC6SBS2NJD. Fixed 3 x 2 matrix with labels, no RNG.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. Strict mock and native
# fast MLX, resident. Public handle methods promise base R fallback semantics.
test_that("handle sums preserve dimnames without downloading a labeled matrix", {
  counters <- new.env(parent = emptyenv())
  b <- make_recording_backend(counters)
  m <- matrix(as.double(1:6), 3L, dimnames = list(rows = letters[1:3], cols = LETTERS[1:2]))
  b$rowSums_resident <- function(x_key) c(5, 7, 9)
  b$colSums_resident <- function(x_key) c(6, 15)
  with_registered_backend("named_handle", b, {
    h <- resident_handle(m, "named_handle")
    expect_identical(am_rh_rowSums(h), base::rowSums(m))
    expect_identical(am_rh_colSums(h), base::colSums(m))
    expect_null(counters$resident_materialize)
  })
})

test_that("MLX handle sums separate R NA from NaN independently of S4 Matrix rules", {
  skip_if_not_installed("amatrix.mlx")
  skip_if_not(isTRUE(try(amatrix.mlx::amatrix_mlx_is_available(), silent = TRUE)),
              "mlx backend not available")
  m <- matrix(c(NA_real_, NaN, 0, 2, NA_real_, NaN), 3L,
              dimnames = list(rows = letters[1:3], cols = LETTERS[1:2]))
  for (a in list(m, t(m))) {
    h <- resident_handle(a, "mlx")
    expect_identical(am_rh_rowSums(h), base::rowSums(a))
    expect_identical(am_rh_colSums(h), base::colSums(a))
    x <- as_adgeMatrix.resident_handle(h, defer_host = TRUE)
    ref <- methods::new("dgeMatrix", Dim = dim(a), Dimnames = dimnames(a), x = as.vector(a))
    expect_identical(rowSums(x), Matrix::rowSums(ref))
    expect_identical(colSums(x), Matrix::colSums(ref))
  }
})
