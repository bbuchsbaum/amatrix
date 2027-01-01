# Mote bd-01MB2FW5ERN4BJ0K83Z3C1QETE. R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3.
# No RNG. 4 x 4 and 8 x 8 dense doubles. Cold strict CPU, Accelerate.
# The first short kernel lost the installed BLAS's cancellation behavior.
test_that("short products defer ill-conditioned sums to the linked BLAS", {
  for (n in c(4L, 8L)) {
    x <- new("dgeMatrix", Dim = c(n, n),
             x = rep(rep_len(c(2^53, 1, -2^53, 2), n), each = n))
    y <- new("dgeMatrix", Dim = c(n, n), x = rep(1, n * n))
    ref <- linked_blas_product(x, y)
    got <- adgeMatrix(x, mode = "exact") %*% adgeMatrix(y, mode = "exact")
    expect_identical(got@x, ref@x)
    expect_identical(with_amatrix(keep_classes = TRUE, code = x %*% y), ref)
  }
})
