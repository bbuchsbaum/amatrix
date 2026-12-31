# Mote bd-01MAZHM6A2XSV47VAEDNFRWZ36. No RNG. 3x2 CSC and 4x2 dense.
# MLX float32 resident operands, both sparse orientations, RHS too tall.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
test_that("MLX checks both resident sparse product orientations before writing", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  s <- Matrix::sparseMatrix(i = 1:3, j = c(2, 1, 2), x = c(3, 1, 4))
  keys <- c("shape-sp", "shape-y", "shape-out")
  on.exit({
    b$sparse_resident_drop(keys[1L])
    for (key in keys[-1L]) b$resident_drop(key)
  }, add = TRUE)
  b$sparse_resident_store(keys[1L], s)
  b$resident_store(keys[2L], matrix(1:8 + 0, 4L))
  for (trans in c(TRUE, FALSE)) {
    expect_error(b$spmm_resident_key(keys[1L], keys[2L], keys[3L], trans),
                 "dimension mismatch|non-conformable")
    expect_false(b$resident_has(keys[3L]))
  }
})

# Mote bd-01MAZHK35T4EE9ZEYV7SPZKFTE. Same setup with conformable 2x2 and 3x2 operands.
test_that("a deferred MLX sparse product can stay on device in either orientation", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  s <- Matrix::sparseMatrix(i = 1:3, j = c(2, 1, 2), x = c(3, 1, 4))
  keys <- c("defer-sp", "defer-y", "defer-out")
  on.exit({
    b$sparse_resident_drop(keys[1L])
    for (key in keys[-1L]) b$resident_drop(key)
  }, add = TRUE)
  b$sparse_resident_store(keys[1L], s)
  for (trans in c(FALSE, TRUE)) {
    a <- if (trans) Matrix::t(s) else s
    h <- matrix(as.double(seq_len(ncol(a) * 2L)), ncol(a))
    b$resident_store(keys[2L], h)
    expect_null(b$spmm_resident_key(keys[1L], keys[2L], keys[3L], trans, defer = TRUE))
    expect_true(b$resident_has(keys[3L]))
    view <- b$resident_view(keys[3L], c(nrow(a), ncol(h)))
    b$resident_drop(keys[3L])
    b$resident_drop(keys[2L])
    expect_identical(as.numeric(view), as.numeric(as.matrix(a %*% h)))
  }
})
