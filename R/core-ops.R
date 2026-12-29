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
  if (nargs() == 1L) .Call(am_default_rowSums, x) else
    .amatrix_explicit_rowSums(x, na.rm, dims, ...)
}

.amatrix_explicit_rowSums <- function(x, na.rm, dims, ...) {
  if (...length()) {
    return(Matrix::rowSums(amatrix_materialize_host(x), na.rm = na.rm, dims = dims, ...))
  }
  # Matrix's dgeMatrix methods never force the dims promise.
  if (inherits(x, "adgeMatrix")) dims <- 1L
  value <- .Call(am_margin_options, .amatrix_state, x, 0L, na.rm, dims)
  if (!is.null(value)) return(value)
  .am_rowsums_impl(x, na.rm, dims)
}

.amatrix_colSums <- function(x, na.rm = FALSE, dims = 1L, ...) {
  if (nargs() == 1L) .Call(am_default_colSums, x) else
    .amatrix_explicit_colSums(x, na.rm, dims, ...)
}

.amatrix_explicit_colSums <- function(x, na.rm, dims, ...) {
  if (...length()) {
    return(Matrix::colSums(amatrix_materialize_host(x), na.rm = na.rm, dims = dims, ...))
  }
  if (inherits(x, "adgeMatrix")) dims <- 1L
  value <- .Call(am_margin_options, .amatrix_state, x, 1L, na.rm, dims)
  if (!is.null(value)) return(value)
  .am_colsums_impl(x, na.rm, dims)
}

.amatrix_rowMeans <- function(x, na.rm = FALSE, dims = 1L, ...) {
  if (nargs() == 1L) .Call(am_default_rowMeans, x) else
    .amatrix_explicit_rowMeans(x, na.rm, dims, ...)
}

.amatrix_explicit_rowMeans <- function(x, na.rm, dims, ...) {
  if (...length()) {
    return(Matrix::rowMeans(amatrix_materialize_host(x), na.rm = na.rm, dims = dims, ...))
  }
  value <- .Call(am_margin_options, .amatrix_state, x, 2L, na.rm, 1L)
  if (!is.null(value)) return(value)
  .am_rowmeans_impl(x, na.rm)
}

.amatrix_colMeans <- function(x, na.rm = FALSE, dims = 1L, ...) {
  if (nargs() == 1L) .Call(am_default_colMeans, x) else
    .amatrix_explicit_colMeans(x, na.rm, dims, ...)
}

.amatrix_explicit_colMeans <- function(x, na.rm, dims, ...) {
  if (...length()) {
    return(Matrix::colMeans(amatrix_materialize_host(x), na.rm = na.rm, dims = dims, ...))
  }
  value <- .Call(am_margin_options, .amatrix_state, x, 3L, na.rm, 1L)
  if (!is.null(value)) return(value)
  .am_colmeans_impl(x, na.rm)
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
