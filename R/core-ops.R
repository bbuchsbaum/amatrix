# Register these implementations directly as S4 methods to avoid an extra
# call and a second set of lazy arguments for each small operation.

#' Matrix multiplication
#'
#' Multiplies two matrices, routing to an accelerated backend when available.
#' A vector supplied as \code{y} becomes a column, or a row for the
#' outer product with a one-column matrix.
#'
#' @param x A matrix or \code{aMatrix} object.
#' @param y A matrix, \code{aMatrix} object, or numeric vector.
#'
#' @return A matrix, including when one operand is a vector.
#'
#' @examples
#' A <- adgeMatrix(matrix(1:6, 2, 3))
#' B <- adgeMatrix(matrix(1:6, 3, 2))
#' am_matmul(A, B)
#'
#' @export
am_matmul <- function(x, y) {
  value <- .Call(am_cpu_product, .amatrix_state, x, y, 0L)
  if (!is.null(value)) return(value)
  .amatrix_with_product_dimnames(
    .am_matmul_impl(x, y),
    x, 1L, y, 2L
  )
}

am_crossprod <- function(x, y = NULL, ...) {
  if (!...length()) {
    value <- .Call(am_cpu_product, .amatrix_state, x, y, 1L)
    if (!is.null(value)) return(value)
  }
  right <- if (is.null(y)) x else y
  .amatrix_with_product_dimnames(
    .am_crossprod_impl(x, y = y, ...),
    x, 2L, right, 2L
  )
}

am_tcrossprod <- function(x, y = NULL, ...) {
  if (!...length()) {
    value <- .Call(am_cpu_product, .amatrix_state, x, y, 2L)
    if (!is.null(value)) return(value)
  }
  right <- if (is.null(y)) x else y
  .amatrix_with_product_dimnames(
    .am_tcrossprod_impl(x, y = y, ...),
    x, 1L, right, 1L
  )
}

# S4 calls with only x need neither argument matching for the optional
# parameters nor evaluation of their promises. Preserve Matrix's extra
# arguments (notably sparseResult) on the general path.
.amatrix_rowSums <- function(x, na.rm = FALSE, dims = 1L, ...) {
  if (nargs() == 1L) return(.Call(am_default_rowSums, x))
  if (!...length() && identical(na.rm, FALSE) && identical(dims, 1L)) {
    value <- .Call(am_cpu_reduce, .amatrix_state, x, 0L)
    if (!is.null(value)) return(value)
  } else if (...length()) {
    return(Matrix::rowSums(amatrix_materialize_host(x), na.rm = na.rm, dims = dims, ...))
  }
  .am_rowsums_impl(x, na.rm, dims)
}

.amatrix_colSums <- function(x, na.rm = FALSE, dims = 1L, ...) {
  if (nargs() == 1L) return(.Call(am_default_colSums, x))
  if (!...length() && identical(na.rm, FALSE) && identical(dims, 1L)) {
    value <- .Call(am_cpu_reduce, .amatrix_state, x, 1L)
    if (!is.null(value)) return(value)
  } else if (...length()) {
    return(Matrix::colSums(amatrix_materialize_host(x), na.rm = na.rm, dims = dims, ...))
  }
  .am_colsums_impl(x, na.rm, dims)
}

.amatrix_rowMeans <- function(x, na.rm = FALSE, dims = 1L, ...) {
  if (nargs() == 1L) return(.Call(am_default_rowMeans, x))
  if (!...length() && identical(na.rm, FALSE) && identical(dims, 1L)) {
    value <- .Call(am_cpu_reduce, .amatrix_state, x, 2L)
    if (!is.null(value)) return(value)
  } else if (...length()) {
    return(Matrix::rowMeans(amatrix_materialize_host(x), na.rm = na.rm, dims = dims, ...))
  }
  .am_rowmeans_impl(x, na.rm)
}

.amatrix_colMeans <- function(x, na.rm = FALSE, dims = 1L, ...) {
  if (nargs() == 1L) return(.Call(am_default_colMeans, x))
  if (!...length() && identical(na.rm, FALSE) && identical(dims, 1L)) {
    value <- .Call(am_cpu_reduce, .amatrix_state, x, 3L)
    if (!is.null(value)) return(value)
  } else if (...length()) {
    return(Matrix::colMeans(amatrix_materialize_host(x), na.rm = na.rm, dims = dims, ...))
  }
  .am_colmeans_impl(x, na.rm)
}
