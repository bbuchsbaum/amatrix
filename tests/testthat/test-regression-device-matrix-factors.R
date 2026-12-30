# Mote bd-01MB2Q8HJEC35E3FJ76D2A280J. No RNG. Named 3 x 3 SPD, strict, recording
# backend, resident (device-only or changed through a handle) to Matrix.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
.device_factor_data <- function() {
  matrix(c(8, 2, 1, 2, 6, 3, 1, 3, 7) / 8, 3L,
         dimnames = list(letters[1:3], letters[1:3]))
}

test_that("a device-only matrix supplies its real entries to symmetric factorization", {
  b <- .invariant_mock_resident_backend(new.env(parent = emptyenv()), inplace = TRUE)
  with_registered_backend("device_factors", b, {
    m <- .device_factor_data()
    x <- as_adgeMatrix.resident_handle(resident_handle(m, "device_factors"),
                                      defer_host = TRUE)
    expect_true(x@finalizer_env$host_deferred)
    expect_null(x@finalizer_env$host_x)
    h <- new("dgeMatrix", Dim = x@Dim, Dimnames = x@Dimnames, x = as.vector(m))
    expect_identical(Matrix::forceSymmetric(x), Matrix::forceSymmetric(h))
    expect_identical(Matrix::forceSymmetric(x, "L"), Matrix::forceSymmetric(h, "L"))
    expect_true(amatrix_release_resident(x))
    expect_identical(Matrix::forceSymmetric(x), Matrix::forceSymmetric(h))
  })
})

test_that("Matrix factorizations use the current resident value and installed classes", {
  b <- .invariant_mock_resident_backend(new.env(parent = emptyenv()), inplace = TRUE)
  with_registered_backend("handle_factors", b, {
    m <- .device_factor_data()
    x <- amatrix_bind_resident(adgeMatrix(m, mode = "exact"), "handle_factors")
    h <- resident_handle(x, "handle_factors")
    inspect <- function(f, x) tryCatch(f(x), error = conditionMessage)
    ops <- list(lu = Matrix::lu, Schur = Matrix::Schur,
                values = function(x) Matrix::Schur(x, vectors = FALSE),
                Cholesky = Matrix::Cholesky, chol2inv = Matrix::chol2inv,
                expm = Matrix::expm, rcond = Matrix::rcond)
    for (delta in c(0, 0.125, 0.25)) {
      if (delta != 0) am_ewise_inplace(h, 0.125, "+")
      ref <- new("dgeMatrix", Dim = dim(m), Dimnames = dimnames(m), x = as.vector(m + delta))
      for (op in names(ops)) {
        actual <- inspect(ops[[op]], x)
        expected <- inspect(ops[[op]], ref)
        info <- paste(op, "after change of", delta)
        expect_identical(class(actual), class(expected), info = info)
        expect_equal(actual, expected, tolerance = 1e-10, info = info)
      }
    }
    expect_true(amatrix_release_resident(x))
    expect_equal(Matrix::lu(x), Matrix::lu(ref))
  })
})

test_that("structured inputs to direct Matrix factors read the device buffer", {
  b <- .invariant_mock_resident_backend(new.env(parent = emptyenv()), inplace = TRUE)
  with_registered_backend("device_structure", b, {
    m <- diag(c(2, 3, 5))
    x <- as_adgeMatrix.resident_handle(resident_handle(m, "device_structure"),
                                      defer_host = TRUE)
    h <- new("dgeMatrix", Dim = x@Dim, Dimnames = x@Dimnames, x = as.vector(m))
    expect_identical(Matrix::isDiagonal(x), Matrix::isDiagonal(h))
    expect_identical(Matrix::isTriangular(x), Matrix::isTriangular(h))
    expect_identical(Matrix::isTriangular(x, FALSE), Matrix::isTriangular(h, FALSE))
    expect_identical(Matrix::symmpart(x), Matrix::symmpart(h))
    expect_identical(Matrix::skewpart(x), Matrix::skewpart(h))
    expect_identical(Matrix::pack(x, symmetric = TRUE), Matrix::pack(h, symmetric = TRUE))
    expect_identical(Matrix::triu(x), Matrix::triu(h))
    expect_identical(Matrix::tril(x, -1L), Matrix::tril(h, -1L))
    expect_identical(Matrix::band(x, -1L, 1L), Matrix::band(h, -1L, 1L))
    expect_true(amatrix_release_resident(x))
  })
})

test_that("direct LU and condition estimates retain Matrix's repeated-factor cache", {
  m <- .device_factor_data()
  for (op in list(Matrix::lu, Matrix::rcond)) {
    plain <- new("dgeMatrix", Dim = dim(m), Dimnames = dimnames(m), x = as.vector(m))
    x <- adgeMatrix(m, mode = "exact")
    expect_equal(op(x), op(plain))
    expect_identical(names(x@factors), names(plain@factors))
    expect_equal(op(x), op(plain))
  }
})
