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

test_that("a transposed Matrix product keeps its MLX storage on either side", {
  skip_if_not(amatrix_mlx_is_available(), "GPU unavailable")
  opt <- options(amatrix.defer_host = NULL, amatrix.uncalibrated_min_elements = 0,
                 amatrix.mlx.available = TRUE)
  on.exit(options(opt))
  set.seed(1741)
  make <- function(n, p) methods::new("dgeMatrix", Dim = c(n, p), x = rnorm(n * p))
  x <- make(33L, 40L)
  y <- make(40L, 19L)
  a <- make(33L, 7L)
  b <- make(9L, 19L)
  rownames(x) <- paste0("r", seq_len(nrow(x)))
  colnames(y) <- paste0("c", seq_len(ncol(y)))
  force_data <- get("am_force_host", asNamespace("amatrix"))
  amatrix::amatrix_with_test_backend({
    result <- amatrix::with_amatrix(policy = "mlx", precision = "fast", keep_classes = TRUE,
                                    code = {
      p <- x %*% y
      list(p, t(p) %*% a, p %*% t(b), crossprod(t(p), t(b)), tcrossprod(t(a), t(p)),
           crossprod(t(p)), tcrossprod(t(p)))
    })
    for (value in result[1:5]) expect_true(.Call(force_data, value@x))
    ref <- x %*% y
    expected <- list(ref, Matrix::t(ref) %*% a, ref %*% Matrix::t(b),
                     ref %*% Matrix::t(b), Matrix::t(a) %*% ref,
                     Matrix::tcrossprod(ref), Matrix::crossprod(ref))
    for (j in seq_along(expected)) {
      expect_identical(class(result[[j]]), class(expected[[j]]))
      expect_identical(dimnames(result[[j]]), dimnames(expected[[j]]))
      expect_equal(result[[j]]@x, expected[[j]]@x, tolerance = 1e-4)
    }
  }, backend = amatrix_mlx_backend(), name = "mlx")
})
