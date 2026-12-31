# Mote bd-01MAZQXNYNQKTGA7VNTKJRK9TC. No RNG. Both matrices 3 x 3,
# three stored CSC entries. Strict CPU, cold. R 4.5.1 on
# aarch64-apple-darwin20, Matrix 1.7-3. Expanding the sparse argument
# introduced five or six missing outputs instead of two.
test_that("a plain sparse left operand keeps its implicit zeros", {
  s <- Matrix::sparseMatrix(i = 1:3, j = c(3L, 1L, 2L), x = c(3.3, 1.2, 2.1))
  h <- new("dgeMatrix", Dim = c(3L, 3L), x = c(NA, 1, Inf, NaN, 3, 4, 0, 4, 5))
  a <- adgeMatrix(h, mode = "exact")
  for (f in list(`%*%`, crossprod, tcrossprod)) {
    expect_identical(as.matrix(f(s, a)), as.matrix(f(s, h)))
    expect_identical(as.matrix(f(a, s)), as.matrix(f(h, s)))
  }
  # Replacing the built-in backend forces the R path through a temporary
  # operand, even if a direct native kernel can run the same product.
  registry <- .amatrix_state$backends
  cpu <- registry$cpu
  on.exit(registry$cpu <- cpu)
  registry$cpu$test_copy <- TRUE
  for (f in list(`%*%`, crossprod, tcrossprod))
    expect_identical(as.matrix(f(s, a)), as.matrix(f(s, h)))
})
