# The dense product from the BLAS that R links, as a dgeMatrix.
# Matrix can link another one: the CRAN arm64 macOS binary of Matrix 1.7-8 for
# R 4.5 calls Accelerate directly, while R uses its reference BLAS by default.
linked_blas_product <- function(x, y) {
  old <- options(matprod = "blas")
  on.exit(options(old))
  value <- matrix(x@x, x@Dim[1L]) %*% matrix(y@x, y@Dim[1L])
  new("dgeMatrix", Dim = dim(value), x = as.vector(value))
}
