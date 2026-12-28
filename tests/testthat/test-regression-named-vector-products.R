# Mote bd-01MAZ06JQ6FSBXBXRPZAEQT6D4. No RNG. 3x1 and 1x3 by length 2.
# CPU strict, cold. R 4.3.2 x86_64-apple-darwin20, Matrix 1.5-4.1 and 1.6-1.1.
test_that("outer products follow the installed Matrix vector naming rules", {
  for (make in list(adgeMatrix, adgCMatrix)) {
    x <- make(matrix(c(1, 0, 2), 3, dimnames = list(letters[1:3], NULL)),
              mode = "exact")
    h <- amatrix_materialize_host(x)
    for (v in list(c(a = 1, b = 2), c(a = 1), c(a = 1L, b = 2L),
                   structure(numeric(), names = character()))) {
      expect_identical(as.matrix(x %*% v), as.matrix(h %*% v))
      expect_identical(as.matrix(v %*% t(x)), as.matrix(v %*% t(h)))
      expect_identical(as.matrix(crossprod(t(x), v)), as.matrix(crossprod(t(h), v)))
      expect_identical(as.matrix(tcrossprod(x, v)), as.matrix(tcrossprod(h, v)))
      expect_identical(as.matrix(tcrossprod(v, x)), as.matrix(tcrossprod(v, h)))
    }
  }
})
