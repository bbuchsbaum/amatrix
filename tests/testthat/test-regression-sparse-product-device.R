# Mote bd-01MB6N5TQ5C4DFNGTKMK9ZTNG9. R 4.5.1, aarch64-apple-darwin20.
# No RNG. 3x3 CSC by 3x2 dense, fast, MLX cold host algorithm.
test_that("a sparse host kernel on a GPU driver does not satisfy required execution", {
  skip_if_not(identical(Sys.getenv("AMATRIX_TEST_REQUIRED_GPU"), "mlx"))
  withr::local_options(amatrix.mlx.spmm_min_nnz = 0, amatrix.disable_metal = TRUE)
  S <- Matrix::sparseMatrix(i = 1:3, j = c(1, 3, 2), x = 1:3)
  X <- adgCMatrix(S, mode = "fast", backend = "mlx")
  Y <- matrix(as.double(1:6), 3)
  cold <- function() amatrix_dispatch_op(X, "matmul", y = Y, args = list(y = Y),
                                         fallback = function() stop("unexpected fallback"))
  run <- amatrix_trace(with_amatrix(precision = "fast", policy = "gpu-required",
    code = {
      Z <- adgeMatrix(diag(3), mode = "fast")
      crossprod(Z)
      cold()
    }))
  expect_equal(as.matrix(run$value), as.matrix(S %*% Y))
  expect_identical(tail(run$events$backend, 1), "mlx")
  expect_identical(tail(run$events$device, 1), "cpu")
  expect_error(with_amatrix(precision = "fast", policy = "gpu-required", code = cold()),
               "no confirmed GPU operation")
})

test_that("a small Metal sparse product confirms a completed kernel", {
  skip_if_not(identical(Sys.getenv("AMATRIX_TEST_REQUIRED_GPU"), "metal"))
  withr::local_options(amatrix.disable_mlx = TRUE, amatrix.disable_opencl = TRUE,
                     amatrix.disable_arrayfire = TRUE)
  expect_identical(amatrix_use_gpu("metal", quiet = TRUE), "metal")
  S <- Matrix::sparseMatrix(i = 1:3, j = c(1, 3, 2), x = 1:3)
  Y <- matrix(as.double(1:6), 3)
  run <- amatrix_trace(with_amatrix(precision = "fast", policy = "gpu-required",
                                    wrap = c("S", "Y"), code = S %*% Y))
  expect_equal(as.matrix(run$value), as.matrix(S %*% Y))
  expect_identical(run$events$backend, "metal")
  expect_identical(run$events$device, "gpu")
})
