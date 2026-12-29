# Mote bd-01MAZVCPCV5V9P07RYSX5NNAGC. Seed 4, dense 11x6, cold strict CPU.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. LAPACK helpers can read
# the compact QR components by position even when all names are present.
test_that("base QR consumers can also read a pivoted LAPACK factor", {
  set.seed(4)
  a <- matrix(rnorm(66), 11L)
  f <- qr(adgeMatrix(a, mode = "exact"), LAPACK = TRUE)
  h <- base::qr(a, LAPACK = TRUE)
  expect_identical(names(f)[seq_along(h)], names(h))
  expect_identical(attr(f, "useLAPACK"), attr(h, "useLAPACK"))
  expect_equal(base::qr.X(f), base::qr.X(h), tolerance = 1e-10)
  expect_equal(base::qr.coef(f, 1:11), base::qr.coef(h, 1:11), tolerance = 1e-10)
  expect_equal(base::qr.Q(f), base::qr.Q(h), tolerance = 1e-10)
  expect_identical(Matrix::qr2rankMatrix(f), Matrix::qr2rankMatrix(h))
})
