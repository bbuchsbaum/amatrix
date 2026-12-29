# Mote bd-01MAZWHQYNPXQPN5E19H0D01XP. Seed 314, CSC 120x30 at 13%.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3, CPU strict, cold and
# repeated. Dropping the factor slot made qr(x) refactor on every call.
test_that("wrapped sparse QR keeps the running Matrix factor cache", {
  set.seed(314)
  m <- Matrix::rsparsematrix(120L, 30L, density = 0.13)
  x <- adgCMatrix(m, mode = "exact")
  for (i in 1:2) {
    h <- Matrix::qr(m)
    f <- qr(x)
    expect_identical(x@factors, m@factors)
    expect_identical(amatrix_materialize_host(f), h)
    expect_identical(f$rank, as.integer(Matrix::qr2rankMatrix(h)))
  }
  x[1L, 1L] <- 25
  m[1L, 1L] <- 25
  expect_identical(x@factors, m@factors)
  expect_equal(amatrix_materialize_host(qr(x)), Matrix::qr(m))
})

test_that("sparse QR respects explicit orders and keeps the cached answer private", {
  set.seed(313)
  m <- Matrix::rsparsematrix(50L, 17L, density = 0.4)
  x <- adgCMatrix(m, mode = "exact")
  first <- qr(x)
  h <- qr(m)
  first$state$factor <- NULL
  first$rank <- -1L
  expect_identical(amatrix_materialize_host(qr(x)), h)
  expect_equal(qr(x)$rank, Matrix::qr2rankMatrix(h))
  for (k in 0:3) {
    expect_identical(amatrix_materialize_host(qr(x, order = k)), qr(m, order = k))
    expect_identical(amatrix_materialize_host(qr(x)), qr(m))
  }
  x@factors <- list()
  expect_null(.Call(amatrix:::am_sparse_qr_cache, x, NULL))
  expect_identical(amatrix_materialize_host(qr(x)), qr(m))
})
