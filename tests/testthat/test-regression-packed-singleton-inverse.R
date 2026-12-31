# Mote bd-01MB25Z3BRTMNDCY8S82S8DY0T. No RNG. Cold 1 x 1 packed
# triangular double, strict CPU, retained scope. R 4.5.1 on
# aarch64-apple-darwin20 with Matrix 1.7-3 returns dpoMatrix here.
test_that("a packed one-element inverse has the installed Matrix class", {
  invert <- with_amatrix(policy = "cpu", precision = "strict", keep_classes = TRUE,
                         code = function(x) chol2inv(x))
  for (u in c("U", "L")) {
    x <- new("dtpMatrix", Dim = c(1L, 1L), x = 3, uplo = u,
             Dimnames = list(rows = "r", cols = "c"))
    ref <- Matrix::chol2inv(x)
    actual <- invert(x)
    expect_identical(class(actual), class(ref))
    expect_identical(actual, ref)
  }
})
