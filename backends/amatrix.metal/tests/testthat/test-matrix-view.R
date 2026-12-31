# Mote bd-01MB008V7CR94CQH6ZE0C72941. R 4.5.1 aarch64-apple-darwin20.
# Deterministic 4 x 4 times 4 x 2. Native metal, fast, cold then resident.
test_that("plain Matrix products reuse immutable metal views until read", {
  skip_if_not(amatrix_metal_native_available(), "GPU unavailable")
  opt <- options(amatrix.defer_host = NULL, amatrix.uncalibrated_min_elements = 0,
                 amatrix.metal.spmm_min_nnz = 1L)
  on.exit(options(opt), add = TRUE)
  amatrix_metal_profile_enable(TRUE, reset = TRUE)
  on.exit(amatrix_metal_profile_enable(FALSE), add = TRUE)
  x <- Matrix::sparseMatrix(i = 1:4, j = c(4, 1, 2, 3), x = c(1, -2, 3, 5))
  y <- methods::new("dgeMatrix", Dim = c(4L, 2L), x = as.double(1:8))
  mul <- amatrix::with_amatrix(policy = "metal", precision = "fast", keep_classes = TRUE,
                               code = function(x, y) x %*% y)
  force_data <- get("am_force_host", asNamespace("amatrix"))
  amatrix::amatrix_with_test_backend({
    a <- mul(x, y)
    b <- mul(x, a)
    expect_identical(class(b), class(y))
    expect_identical(amatrix_metal_profile()[["dense_upload_count"]], 1)
    expect_identical(amatrix_metal_profile()[["materialize_count"]], 0)
    expect_true(.Call(force_data, b@x))
    expect_true(.Call(force_data, a@x))
    expect_equal(b@x, (x %*% (x %*% y))@x)
    expect_equal(a@x, (x %*% y)@x)

    changed <- mul(x, y)
    changed@x[1L] <- -7
    expect_equal(mul(x, changed)@x, (x %*% changed)@x)

    reshaped <- mul(x, y)
    reshaped@Dim <- c(2L, 4L)
    left <- Matrix::sparseMatrix(i = 1:2, j = 2:1, x = c(1, 2))
    z <- mul(left, reshaped)
    expect_equal(z@x, (left %*% reshaped)@x)
    expect_identical(unserialize(serialize(mul(x, y), NULL))@x, (x %*% y)@x)
  }, backend = amatrix_metal_backend(), name = "metal")
})
