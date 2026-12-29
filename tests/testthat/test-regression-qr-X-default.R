# Mote bd-01MAZVZ6PFB4JGVJ95KW98YN0X. Deterministic 3x2, no RNG.
# R 4.3.2 x86_64-apple-darwin20, build Matrix 1.5-0, runtime 1.6-5.
# Cold CPU strict. Matrix's dense qr.X default can lose missing(ncol).
test_that("dense QR reconstruction accepts an omitted column count", {
  m <- matrix(c(1, 4, 2, 2, 1, 0), 3L)
  f <- qr(adgeMatrix(m, mode = "exact"))
  reconstruct <- if ("qr.X" %in% getNamespaceExports("Matrix")) {
    getExportedValue("Matrix", "qr.X")
  } else base::qr.X
  expect_equal(reconstruct(f), m, tolerance = 1e-10)
  expect_equal(reconstruct(f, complete = TRUE), base::qr.X(base::qr(m), complete = TRUE))
})
