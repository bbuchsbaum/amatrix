# Mote bd-01MB2YC982HX1BVQDPJBAHJ34W. Fixed 3 x 3 matrices and scalars, no RNG.
# R 4.5.1 aarch64-apple-darwin20. Real fast MLX, cold and resident.
# NaN + a quiet NA need not select the same payload as NA + NaN.
test_that("binary MLX operations preserve R missing values and operand order", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  x <- matrix(c(NA_real_, NaN, 1, 0, NA_real_, NaN, NA_real_ + 0, NaN, Inf), 3L)
  y <- matrix(c(2, 3, NA_real_, 0, NaN, NA_real_, NaN, NA_real_ + 0, Inf), 3L)
  keys <- c("binary-a", "binary-b", "binary-out")
  on.exit(for (k in keys) if (b$resident_has(k)) b$resident_drop(k), add = TRUE)
  b$resident_store(keys[1L], x)
  b$resident_store(keys[2L], y)
  for (op in c("+", "-", "*", "/")) {
    f <- get(op)
    for (rhs in list(y, NA_real_, NA_real_ + 0, NaN)) {
      want <- f(x, rhs)
      expect_identical(b$ewise(NULL, x, rhs, op), want, info = op)
      arg <- if (is.matrix(rhs)) keys[2L] else rhs
      out <- b$ewise_resident(keys[1L], arg, op, keys[3L], defer = FALSE)
      expect_identical(out, want, info = op)
      b$ewise_resident(keys[1L], arg, op, keys[3L], defer = TRUE)
      expect_identical(b$resident_materialize(keys[3L]), want, info = op)
    }
  }
  # Overwriting the second operand must not retire its map too early.
  b$ewise_resident(keys[1L], keys[2L], "+", keys[2L], defer = TRUE)
  expect_identical(b$resident_materialize(keys[2L]), x + y)
  b$ewise_resident(keys[1L], keys[2L], "-", keys[1L], defer = TRUE)
  expect_identical(b$resident_materialize(keys[1L]), x - (x + y))
})
