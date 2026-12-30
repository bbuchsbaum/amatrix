# Mote bd-01MB34H1HQT4NA5MFQ9KYDYEY3. No RNG. 0 x 3, 3 x 0 and 0 x 0, two RHS columns.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. Native fast MLX, resident.
# MLX can return a null data pointer for a valid zero-length result.
test_that("empty MLX inputs keep their dimensions and both sums", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  key <- tempfile("empty")
  out <- tempfile("out")
  on.exit(for (k in c(key, out)) b$resident_drop(k), add = TRUE)
  for (shape in list(c(0L, 3L), c(3L, 0L), c(0L, 0L))) {
    m <- matrix(numeric(), shape[1L], shape[2L])
    b$resident_store(key, m)
    expect_identical(b$resident_materialize(key), m)
    b$transpose_resident(key, out)
    expect_identical(b$resident_materialize(out), t(m))
    expect_identical(b$rowSums_resident(key), rowSums(m))
    expect_identical(b$colSums_resident(key), colSums(m))
  }
})

test_that("empty sparse MLX products work in both orientations", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  key <- tempfile("empty")
  rhs <- tempfile("rhs")
  out <- tempfile("out")
  on.exit({
    b$sparse_resident_drop(key)
    for (k in c(rhs, out)) b$resident_drop(k)
  }, add = TRUE)
  for (shape in list(c(0L, 3L), c(3L, 0L), c(0L, 0L), c(2L, 3L))) {
    x <- methods::new("dgCMatrix", Dim = shape, p = integer(shape[2L] + 1L))
    b$sparse_resident_store(key, x)
    for (trans in c(FALSE, TRUE)) {
      for (nrhs in c(2L, 0L)) {
        a <- if (trans) Matrix::t(x) else x
        m <- matrix(1, ncol(a), nrhs)
        want <- matrix(0, nrow(a), nrhs)
        expect_identical(amatrix_mlx_spmm(x, m, trans), want)
        expect_identical(b$spmm_resident(key, m, trans), want)
        b$resident_store(rhs, m)
        expect_null(b$spmm_resident_key(key, rhs, out, trans, defer = TRUE))
        expect_identical(b$resident_materialize(out), want)
      }
      expect_error(b$spmm_resident(key, matrix(1, ncol(a) + 1L, 1L), trans),
                   "dimension mismatch")
    }
  }
})
