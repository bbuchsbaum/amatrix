# Mote bd-01MAV1K0K3181CT9RTDHWDCSRN
# Deterministic (no seed), 2x3 with named axes times 3x2 or length 3.
# Built-in CPU, strict, cold. R 4.5.1, aarch64-apple-darwin20, Matrix 1.7-3.
test_that("a product with one labelled operand preserves Matrix's axis labels", {
  a <- adgeMatrix(matrix(1:6, 2, dimnames = list(rows = letters[1:2], cols = LETTERS[1:3])))
  b <- adgeMatrix(matrix(1:6, 3))
  h <- amatrix_materialize_host
  for (v in list(b, rep(1, 3))) {
    expect_identical((a %*% v)@Dimnames, (h(a) %*% h(v))@Dimnames)
  }
  expect_identical((b %*% a)@Dimnames, (h(b) %*% h(a))@Dimnames)
})

# Additional repro on R 4.3.2 x86_64-apple-darwin20, Matrix 1.5-4.1
# and 1.6-1.1. These releases drop the names of the Dimnames list.
test_that("Gram matrices follow the installed Matrix's axis naming convention", {
  m <- matrix(1:6 + 0, 2, dimnames = list(rows = letters[1:2], cols = LETTERS[1:3]))
  for (make in list(adgeMatrix, adgCMatrix)) {
    x <- make(m, mode = "exact")
    for (f in list(crossprod, tcrossprod)) {
      expect_identical(f(x)@Dimnames, f(amatrix_materialize_host(x))@Dimnames)
    }
  }
})
