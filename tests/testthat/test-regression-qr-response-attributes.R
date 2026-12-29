# Mote bd-01MAZX2PAVTGQ9569JN6ZZFVAQ. Seed 3122, 5x3, cold strict CPU.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. The native application
# prototype discarded metadata on unnamed responses.
test_that("QR keeps response annotations exactly where base R does", {
  set.seed(3122)
  a <- matrix(rnorm(15), 5L)
  f <- qr(adgeMatrix(a, mode = "exact"))
  h <- base::qr(a)
  y <- structure(as.double(1:5), unit = "A", label = "row annotations")
  for (op in list(qr.coef, qr.qty, qr.qy, qr.resid, qr.fitted, qr.solve)) {
    expect_identical(attributes(op(f, y)), attributes(op(h, y)))
  }
})
