# Mote bd-01MAZNX2BVRWKRGYRNR640Q4FT. R 4.3.2 x86_64-apple-darwin20.
# No seed. Cold CPU strict. Matrix 1.5-0 chose dgeMatrix,dgeMatrix
# over adgeMatrix,denseMatrix for 2x3 crossprod and tcrossprod.
test_that("an ordinary dgeMatrix cannot bypass a wrapped cross-product method", {
  h <- new("dgeMatrix", x = 1:6 + 0, Dim = c(2L, 3L),
           Dimnames = list(c("a", "b"), letters[3:5]))
  x <- adgeMatrix(h, mode = "exact")
  for (op in list(crossprod, tcrossprod)) {
    expected <- as.matrix(op(h, h))
    for (value in list(op(x, h), op(h, x))) {
      expect_s4_class(value, "adgeMatrix")
      expect_identical(as.matrix(value), expected)
    }
  }
})
