# Mote bd-01MAZDRM2M429495Y84CFY2XJ6. No RNG. Singular and indefinite
# 2x2 matrices, length-two RHS. MLX fast resident Cholesky and cold
# triangular solve. R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
test_that("failed Cholesky factorizations never become resident factors", {
  skip_if_not(amatrix_mlx_native_available(), "native MLX unavailable")
  b <- amatrix_mlx_backend()
  keys <- paste0("bad-chol-", 1:2)
  on.exit(lapply(keys, b$resident_drop), add = TRUE)
  for (a in list(matrix(c(2, 3, 3, 2), 2L), matrix(1, 2L, 2L))) {
    b$resident_store(keys[1], a)
    expect_error(b$chol_resident(keys[1], keys[2]), "positive definite")
    expect_false(b$resident_has(keys[2]))
    b$resident_drop(keys[2])
  }
})

test_that("unsafe diagonal entries are rejected before device inversion", {
  skip_if_not(amatrix_mlx_native_available(), "native MLX unavailable")
  for (d in c(0, 1e-100, 1e100, Inf, NaN)) {
    expect_error(amatrix_mlx_solve_triangular(diag(c(1, d)), matrix(c(1, 2))),
                 "diagonal")
  }
})
