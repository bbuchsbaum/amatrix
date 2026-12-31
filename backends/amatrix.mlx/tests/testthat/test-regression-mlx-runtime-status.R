# Mote bd-01MAW9SPPGE4J6WJN4CXPZETST. R 4.5.1 aarch64-apple-darwin20.
# No RNG or operands. Cold MLX fast probe in a native build with GPU disabled.
test_that("MLX runtime status follows a disabled probe even in a native build", {
  old <- Sys.getenv("AMATRIX_MLX_PROBE_GPU", unset = NA)
  on.exit({
    if (is.na(old)) Sys.unsetenv("AMATRIX_MLX_PROBE_GPU")
    else Sys.setenv(AMATRIX_MLX_PROBE_GPU = old)
  }, add = TRUE)
  opt <- options(amatrix.mlx.available = FALSE)
  on.exit(options(opt), add = TRUE)
  Sys.setenv(AMATRIX_MLX_PROBE_GPU = "0")
  info <- amatrix_mlx_bridge_info()
  expect_true(info$compiled)
  expect_false(info$native)
  expect_false(info$available)
  expect_true(info$engine %in% c("mlx-c", "mock-c-bridge"))
})
