# Mote bd-01MAYT8B7H8FY9S5GQPEYSYD79, R 4.5.1 aarch64-apple-darwin20.
# Deterministic 257 x 193 doubles, MLX fast float32, resident and transposed.
test_that("resident MLX reductions transfer only their answers", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  x <- matrix((seq_len(257 * 193) %% 127) / 128, 257L, 193L)
  b$resident_store("axis-x", x)
  on.exit(b$resident_drop("axis-x"), add = TRUE)
  b$transpose_resident("axis-x", "axis-t")
  on.exit(b$resident_drop("axis-t"), add = TRUE)
  expect_equal(b$rowSums_resident("axis-x", na.rm = TRUE), base::rowSums(x))
  local_mocked_bindings(
    amatrix_mlx_resident_materialize = function(...) stop("downloaded entire matrix"),
    .package = "amatrix.mlx"
  )
  expect_equal(b$rowSums_resident("axis-x"), base::rowSums(x), tolerance = 1e-5)
  expect_equal(b$colSums_resident("axis-x"), base::colSums(x), tolerance = 1e-5)
  expect_equal(b$rowSums_resident("axis-t"), base::colSums(x), tolerance = 1e-5)
  expect_equal(b$colSums_resident("axis-t"), base::rowSums(x), tolerance = 1e-5)
})
