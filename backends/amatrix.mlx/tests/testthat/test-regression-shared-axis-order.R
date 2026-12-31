# Mote bd-01MB2DCAVWJK131029WRCMHRJT. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. No RNG. MLX shared float32, resident 4 x 4 dense inputs.
# Independent partial sums can erase the 1 after two values cancel.
test_that("shared reductions preserve order within each margin", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  reduce <- attr(b, "amatrix.shared_margin")$reduce
  keys <- c("ordered-rows", "ordered-cols")
  on.exit(for (key in keys) b$resident_drop(key), add = TRUE)
  x <- matrix(rep(c(2^70, 0, -2^70, 1), 4L), 4L)
  b$resident_store(keys[1L], t(x))
  b$resident_store(keys[2L], x)
  for (k in 0:3) {
    expected <- rep(if (k < 2L) 1 else 0.25, 4L)
    for (flag in c(TRUE, FALSE))
      expect_identical(reduce(keys[1L + k %% 2L], k, flag, NaN), expected)
  }
})
