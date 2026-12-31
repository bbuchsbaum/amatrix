#' Element-wise operations and diagonal replacement
#'
#' Use arithmetic, comparisons, logical operators and mathematical functions
#' directly on wrapped matrices. For example, \code{x * y} multiplies
#' corresponding entries. Use \code{x \%*\% y} for a matrix product.
#'
#' Supported binary operations use the backend selected for the operands.
#' Other methods use host values and wrap compatible results. A comparison
#' can return a logical matrix. An operation that changes implicit zeros,
#' such as adding a nonzero scalar, can turn a sparse matrix into a dense one.
#'
#' \code{diag(x) <- value} replaces the diagonal on the host and invalidates
#' cached results for the previous values. A transpose view is materialized
#' when an operation needs its entries.
#'
#' @seealso \code{\link{am_ewise}}, \code{\link{am_matmul}}.
#'
#' @examples
#' x <- adgeMatrix(matrix(1:6, 2, 3))
#' round(sqrt(x + 2), 2)
#' x > 3
#' diag(x) <- 0
#' as.matrix(x)
#'
#' @name amatrix-operators
#' @aliases Arith,adgCMatrix,missing-method Arith,adgeMatrix,missing-method
#' @aliases diag<-,adgCMatrix-method diag<-,adgeMatrix-method
#' @aliases Logic,adlgCMatrix,adlgCMatrix-method
#' @aliases Logic,adlgCMatrix,adlgeMatrix-method
#' @aliases Logic,adlgeMatrix,adlgCMatrix-method
#' @aliases Logic,adlgeMatrix,adlgeMatrix-method Math,adgCMatrix-method
#' @aliases Math,adgeMatrix-method Math,aTransposeView-method
#' @aliases Math2,adgCMatrix-method Math2,adgeMatrix-method
#' @aliases Math2,aTransposeView-method Ops,adgCMatrix,adgCMatrix-method
#' @aliases Ops,adgCMatrix,adgeMatrix-method Ops,adgCMatrix,ANY-method
#' @aliases Ops,adgCMatrix,dgCMatrix-method Ops,adgCMatrix,integer-method
#' @aliases Ops,adgCMatrix,logical-method Ops,adgCMatrix,matrix-method
#' @aliases Ops,adgCMatrix,Matrix-method Ops,adgCMatrix,numeric-method
#' @aliases Ops,adgeMatrix,adgCMatrix-method Ops,adgeMatrix,adgeMatrix-method
#' @aliases Ops,adgeMatrix,ANY-method Ops,adgeMatrix,dgeMatrix-method
#' @aliases Ops,adgeMatrix,integer-method Ops,adgeMatrix,logical-method
#' @aliases Ops,adgeMatrix,matrix-method Ops,adgeMatrix,Matrix-method
#' @aliases Ops,adgeMatrix,numeric-method Ops,adlgCMatrix,adlgCMatrix-method
#' @aliases Ops,adlgCMatrix,ANY-method Ops,adlgCMatrix,missing-method
#' @aliases Ops,adlgeMatrix,adlgeMatrix-method Ops,adlgeMatrix,ANY-method
#' @aliases Ops,adlgeMatrix,missing-method Ops,ANY,adgCMatrix-method
#' @aliases Ops,ANY,adgeMatrix-method Ops,ANY,adlgCMatrix-method
#' @aliases Ops,ANY,adlgeMatrix-method Ops,ANY,aTransposeView-method
#' @aliases Ops,aTransposeView,ANY-method Ops,aTransposeView,missing-method
#' @aliases Ops,dgCMatrix,adgCMatrix-method Ops,dgeMatrix,adgeMatrix-method
#' @aliases Ops,integer,adgCMatrix-method Ops,integer,adgeMatrix-method
#' @aliases Ops,logical,adgCMatrix-method Ops,logical,adgeMatrix-method
#' @aliases Ops,matrix,adgCMatrix-method Ops,Matrix,adgCMatrix-method
#' @aliases Ops,matrix,adgeMatrix-method Ops,Matrix,adgeMatrix-method
#' @aliases Ops,numeric,adgCMatrix-method Ops,numeric,adgeMatrix-method
#' @aliases Summary,aTransposeView-method
NULL

#' Combine wrapped matrices by rows or columns
#'
#' Use \code{cbind} or \code{rbind} with wrapped matrices, ordinary matrices
#' or vectors. The two-argument methods obtain the host values, combine
#' them with the corresponding \pkg{Matrix} methods and wrap compatible
#' results using the settings of a wrapped operand.
#'
#' @return A matrix with the columns or rows of the inputs in order.
#'
#' @examples
#' x <- adgeMatrix(matrix(1:6, 2, 3))
#' cbind(x, c(7, 8))
#' rbind(x, x)
#'
#' @name amatrix-binding
#' @aliases cbind2,adgeMatrix,integer-method cbind2,adgeMatrix,logical-method
#' @aliases cbind2,adgeMatrix,matrix-method cbind2,adgeMatrix,Matrix-method
#' @aliases cbind2,adgeMatrix,numeric-method cbind2,aMatrix,aMatrix-method
#' @aliases cbind2,aMatrix,ANY-method cbind2,ANY,aMatrix-method
#' @aliases cbind2,integer,adgeMatrix-method cbind2,logical,adgeMatrix-method
#' @aliases cbind2,matrix,adgeMatrix-method cbind2,Matrix,adgeMatrix-method
#' @aliases cbind2,matrix,aMatrix-method cbind2,Matrix,aMatrix-method
#' @aliases cbind2,numeric,adgeMatrix-method rbind2,adgeMatrix,integer-method
#' @aliases rbind2,adgeMatrix,logical-method rbind2,adgeMatrix,matrix-method
#' @aliases rbind2,adgeMatrix,Matrix-method rbind2,adgeMatrix,numeric-method
#' @aliases rbind2,aMatrix,aMatrix-method rbind2,aMatrix,ANY-method
#' @aliases rbind2,ANY,aMatrix-method rbind2,integer,adgeMatrix-method
#' @aliases rbind2,logical,adgeMatrix-method rbind2,matrix,adgeMatrix-method
#' @aliases rbind2,Matrix,adgeMatrix-method rbind2,matrix,aMatrix-method
#' @aliases rbind2,Matrix,aMatrix-method rbind2,numeric,adgeMatrix-method
NULL

#' Convert between wrapped and ordinary Matrix classes
#'
#' Use \code{as(x, Class)} to choose a representation. The numeric classes
#' \code{adgeMatrix} and \code{adgCMatrix} store dense and compressed sparse
#' matrices, respectively. The corresponding logical classes are
#' \code{adlgeMatrix} and \code{adlgCMatrix}.
#'
#' Coercion to the parent \pkg{Matrix} class provides host data and retains
#' the wrapper settings in the \code{amatrix_metadata} attribute. Converting
#' a sparse matrix to a dense one requires space for every entry. Use
#' \code{as.matrix(x)} to obtain an ordinary R matrix.
#'
#' @return An object of the requested class.
#'
#' @examples
#' x <- as(matrix(1:6, 2, 3), "adgeMatrix")
#' s <- as(x, "adgCMatrix")
#' as(s, "dgCMatrix")
#' as(t(x), "adgeMatrix")
#'
#' @name amatrix-coercion
#' @aliases coerce,adgCMatrix,adgeMatrix-method
#' @aliases coerce,adgCMatrix,dgCMatrix-method
#' @aliases coerce,adgeMatrix,adgCMatrix-method
#' @aliases coerce,adgeMatrix,dgeMatrix-method
#' @aliases coerce,adlgCMatrix,lgCMatrix-method
#' @aliases coerce,adlgeMatrix,lgeMatrix-method
#' @aliases coerce,aTransposeView,adgeMatrix-method
#' @aliases coerce,dgCMatrix,adgCMatrix-method
#' @aliases coerce,dgCMatrix,adgeMatrix-method
#' @aliases coerce,dgeMatrix,adgCMatrix-method
#' @aliases coerce,dgeMatrix,adgeMatrix-method
#' @aliases coerce,lgCMatrix,adlgCMatrix-method
#' @aliases coerce,lgeMatrix,adlgeMatrix-method
#' @aliases coerce,matrix,adgCMatrix-method coerce,matrix,adgeMatrix-method
#' @aliases coerce,matrix,adlgCMatrix-method coerce,matrix,adlgeMatrix-method
NULL

#' Display wrapped matrices, views and factorizations
#'
#' Printing a wrapped matrix shows its backend preference, policy and
#' precision along with the matrix values. Displaying deferred dense values
#' reads them back from the device. A transpose view, a Kronecker product
#' or a factorization has a compact display. Use \code{as.matrix} to inspect
#' the entries of a view.
#'
#' @examples
#' x <- adgeMatrix(matrix(1:6, 2, 3))
#' show(x)
#' show(t(x))
#'
#' @name amatrix-display
#' @aliases show,adgCMatrix-method show,adgeMatrix-method
#' @aliases show,adlgCMatrix-method show,adlgeMatrix-method show,amChol-method
#' @aliases show,amLU-method show,amSVD-method show,aTransposeView-method
#' @aliases show,KronMatrix-method
NULL
