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
  .Call(am_default_matmul, x, y)
}

.amatrix_fallback_matmul <- function(x, y) {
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

# The dense and CSC methods ignore dims for their two-dimensional
# inputs. Leave that promise untouched and let the loaded Matrix method
# match extra arguments such as sparseResult. The ordinary na.rm case
# can go directly to the kernel without a second R call.
.amatrix_rowSums <- function(x, na.rm = FALSE, dims = 1L, ...) {
  if (nargs() == 1L) .Call(am_default_rowSums, x) else if (...length()) {
    Matrix::rowSums(amatrix_materialize_host(x), na.rm = na.rm, dims = dims, ...)
  } else .Call(am_explicit_margin, x, 0L, na.rm)
}

.amatrix_colSums <- function(x, na.rm = FALSE, dims = 1L, ...) {
  if (nargs() == 1L) .Call(am_default_colSums, x) else if (...length()) {
    Matrix::colSums(amatrix_materialize_host(x), na.rm = na.rm, dims = dims, ...)
  } else .Call(am_explicit_margin, x, 1L, na.rm)
}

.amatrix_rowMeans <- function(x, na.rm = FALSE, dims = 1L, ...) {
  if (nargs() == 1L) .Call(am_default_rowMeans, x) else if (...length()) {
    Matrix::rowMeans(amatrix_materialize_host(x), na.rm = na.rm, dims = dims, ...)
  } else .Call(am_explicit_margin, x, 2L, na.rm)
}

.amatrix_colMeans <- function(x, na.rm = FALSE, dims = 1L, ...) {
  if (nargs() == 1L) .Call(am_default_colMeans, x) else if (...length()) {
    Matrix::colMeans(amatrix_materialize_host(x), na.rm = na.rm, dims = dims, ...)
  } else .Call(am_explicit_margin, x, 3L, na.rm)
}

.amatrix_sparse_qr <- function(x, ...) {
  if (nargs() == 1L) {
    cached <- .Call(am_sparse_qr_cache, x, NULL)
    if (!is.null(cached)) return(cached)
  }
  # Matrix owns the cache and all its order, warning and invalidation
  # rules. Calling its dgCMatrix method on the actual subclass lets the
  # running version populate x@factors instead of a temporary copy.
  raw <- .amatrix_state$sparse_qr(x, ...)
  f <- .amatrix_wrap_sparse_qr(raw, x)
  # Matrix warns on each use of a structurally deficient factor.
  if (nargs() == 1L && length(x@factors) && !is.na(f$rank) &&
      raw@V@Dim[1L] == raw@Dim[1L]) {
    .Call(am_sparse_qr_cache, x, f)
  }
  f
}
