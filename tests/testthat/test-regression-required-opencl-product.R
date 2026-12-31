# Mote bd-01MB6N5TQ5C4DFNGTKMK9ZTNG9. R 4.5.1 aarch64-apple-darwin20.
# No RNG. 20 x 7 dense, cold OpenCL fast crossprod, CLBlast, factor GPU off.
test_that("required OpenCL products do not need experimental factor kernels", {
  skip_if_not(identical(Sys.getenv("AMATRIX_TEST_REQUIRED_GPU"), "opencl"))
  withr::local_options(amatrix.disable_mlx = TRUE, amatrix.disable_metal = TRUE,
                     amatrix.disable_arrayfire = TRUE, amatrix.opencl.factor_gpu = FALSE)
  expect_identical(amatrix_use_gpu("opencl", quiet = TRUE), "opencl")
  X <- matrix(sin(1:140), 20)
  result <- amatrix_trace(with_amatrix(policy = "gpu-required", precision = "fast",
                                      wrap = "X", code = crossprod(X)))
  expect_equal(as.matrix(result$value), crossprod(X), tolerance = 1e-4)
  expect_identical(result$events$backend, "opencl")
  expect_identical(result$events$device, "gpu")
})
