check_imports <- function() {
  x <- Matrix(matrix(c(1, 0, 3, 4, 2, 1), 2L), sparse = FALSE)
  s <- sparseMatrix(i = 1:2, j = 1:2, x = c(2, 3))
  stopifnot(methods::is(x, "dgeMatrix"), methods::is(s, "dgCMatrix"),
            nnzero(x) == 5L, methods::is(lu(s), "sparseLU"),
            identical(dim(.bdiag(list(s, s))), c(4L, 4L)))
  TRUE
}
