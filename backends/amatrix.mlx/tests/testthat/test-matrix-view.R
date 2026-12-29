# Mote bd-01MB008V7CR94CQH6ZE0C72941. R 4.5.1 aarch64-apple-darwin20.
# Deterministic 4 x 4 times 4 x 2. Native mlx, fast, cold then resident.
test_that("plain Matrix products reuse immutable mlx views until read", {
  skip_if_not(amatrix_mlx_is_available(), "GPU unavailable")
  opt <- options(amatrix.defer_host = NULL, amatrix.uncalibrated_min_elements = 0,
                 amatrix.mlx.available = TRUE)
  on.exit(options(opt), add = TRUE)
  x <- methods::new("dgeMatrix", Dim = c(4L, 4L), x = as.double(1:16))
  y <- methods::new("dgeMatrix", Dim = c(4L, 2L), x = as.double(1:8))
  mul <- amatrix::with_amatrix(policy = "mlx", precision = "fast", keep_classes = TRUE,
                               code = function(x, y) x %*% y)
  force_data <- get("am_force_host", asNamespace("amatrix"))
  amatrix::amatrix_with_test_backend({
    a <- mul(x, y)
    b <- mul(x, a)
    expect_identical(class(b), class(y))
    expect_true(.Call(force_data, b@x))
    expect_true(.Call(force_data, a@x))
    expect_equal(b@x, (x %*% (x %*% y))@x)
    expect_equal(a@x, (x %*% y)@x)

    changed <- mul(x, y)
    changed@x[1L] <- -7
    expect_equal(mul(x, changed)@x, (x %*% changed)@x)

    reshaped <- mul(x, y)
    reshaped@Dim <- c(2L, 4L)
    left <- methods::new("dgeMatrix", Dim = c(2L, 2L), x = as.double(1:4))
    z <- mul(left, reshaped)
    expect_equal(z@x, (left %*% reshaped)@x)
    expect_identical(unserialize(serialize(mul(x, y), NULL))@x, (x %*% y)@x)
  }, backend = amatrix_mlx_backend(), name = "mlx")
})
