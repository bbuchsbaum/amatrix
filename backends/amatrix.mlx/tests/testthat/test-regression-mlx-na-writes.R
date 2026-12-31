# Mote bd-01MB2VVR2WGFAQMAMPGG8Y7QM2. No RNG. Fixed 2 x 4, native fast MLX.
# R 4.5.1 aarch64-apple-darwin20, resident, eager and deferred outputs.
test_that("unary and scalar operations preserve NA while creating ordinary NaNs", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  src <- "missing-input"
  dst <- "missing-output"
  on.exit({ b$resident_drop(src); b$resident_drop(dst) }, add = TRUE)
  m <- matrix(c(NA_real_, NaN, 0, 4, Inf, -Inf, 2, NA_real_ + 0), 2L)
  b$resident_store(src, m)
  for (op in c("-", "+", "*", "/", "r-", "r/")) {
    for (s in if (op == "-") list(NULL, 2) else list(0, 2)) {
      want <- if (is.null(s)) -m else if (startsWith(op, "r")) {
        get(substring(op, 2L))(s, m)
      } else get(op)(m, s)
      got <- b$ewise_resident(src, s, op, dst, defer = FALSE)
      expect_identical(got, want, info = op)
      expect_identical(b$resident_materialize(dst), want, info = op)
      b$ewise_resident(src, s, op, dst, defer = TRUE)
      expect_identical(b$resident_materialize(dst), want, info = op)
    }
  }
  b$ewise_resident(src, 0, "*", src, defer = TRUE)
  expect_identical(b$resident_materialize(src), m * 0)
  b$resident_store(src, matrix(1, 2L, 4L))
  b$ewise_resident(src, 0, "*", dst, defer = TRUE)
  expect_identical(b$resident_materialize(dst), matrix(0, 2L, 4L))
})
