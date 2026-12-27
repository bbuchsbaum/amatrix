# Mote bd-01MAWB0K76MNA8E1HZ2MKYK8Q0. No RNG. Fixed 2x2 positive and
# indefinite systems with 2x2 RHS. OpenCL fast (float32) resident keys,
# R 4.5.1, aarch64-apple-darwin20, Apple M3 Max.
test_that("the OpenCL registry forwards deferred factor and solve requests", {
  be <- amatrix_opencl_backend()
  a <- matrix(c(4, 2, 2, 5), 2L)
  be$resident_store("reg_a", a)
  be$resident_store("reg_b", diag(2))
  on.exit(for (key in c("reg_a", "reg_b", "reg_chol", "reg_sol")) be$resident_drop(key))
  expect_null(be$chol_resident("reg_a", "reg_chol", defer = TRUE))
  expect_equal(be$resident_materialize("reg_chol"), chol(a), tolerance = 1e-6)
  expect_null(be$solve_resident("reg_a", "reg_b", "reg_sol", defer = TRUE))
  expect_equal(be$resident_materialize("reg_sol"), solve(a), tolerance = 1e-6)
})

test_that("a failed deferred factor cannot be read again or used on the device", {
  skip_if_not(amatrix_opencl_native_available(force = TRUE), "OpenCL probe unavailable")
  skip_if_not(amatrix_opencl_bridge_info()$clblast, "CLBlast unavailable")
  be <- amatrix_opencl_backend()
  be$resident_store("reg_indefinite", matrix(c(1, 2, 2, 1), 2L))
  on.exit(for (key in c("reg_indefinite", "reg_failed", "reg_used")) be$resident_drop(key))
  amatrix_opencl_chol_resident("reg_indefinite", "reg_failed", defer = TRUE)
  msg <- "Cholesky factorization failed validation"
  expect_error(be$matmul_resident("reg_failed", "reg_indefinite", "reg_used", defer = TRUE), msg)
  expect_false(be$resident_has("reg_used"))
  expect_error(be$resident_materialize("reg_failed"), msg)
  expect_error(be$resident_materialize("reg_failed"), msg)
  # The error belongs to that factor, not to subsequent uses of its key.
  be$resident_store("reg_failed", diag(2))
  expect_equal(be$resident_materialize("reg_failed"), diag(2))
})
