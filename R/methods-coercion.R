#' Coerce amatrix objects to base R types
#'
#' Convert \code{adgeMatrix}, \code{adgCMatrix}, or \code{aTransposeView}
#' objects to base R \code{matrix}, numeric vector, or array by
#' materializing the host copy.
#'
#' For a large dense result, \code{as.matrix()} finishes any pending
#' download and can share the host values for reading. A request for
#' writable storage gets a private copy. Editing the returned matrix
#' leaves the original object unchanged.
#'
#' @param x An \code{adgeMatrix}, \code{adgCMatrix}, or
#'   \code{aTransposeView}.
#' @param ... Further arguments passed to the corresponding base R
#'   coercion function.
#' @param mode Storage mode string passed to \code{as.vector}.
#'
#' @return A plain R \code{matrix}, numeric vector, or \code{array}
#'   containing the materialized host data.
#'
#' @examples
#' A <- adgeMatrix(matrix(1:6, 2, 3))
#' as.matrix(A)
#'
#' @rdname coerce-methods
#' @aliases as.matrix,adgeMatrix-method
#' @usage \method{as.matrix}{adgeMatrix}(x, ...)
#' @export
as.matrix.adgeMatrix <- function(x, ...) {
  if (!...length()) {
    value <- .Call(am_cpu_read, .amatrix_state, x, NULL)
    if (!is.null(value)) return(value)
  }
  host <- amatrix_materialize_host(x)
  if (!...length()) return(.Call(am_host_matrix, host@x, host@Dim, host@Dimnames))
  base::as.matrix(host, ...)
}
#' @rdname coerce-methods
#' @exportMethod as.matrix
setMethod("as.matrix", "adgeMatrix", as.matrix.adgeMatrix)
#' @rdname coerce-methods
#' @aliases as.matrix,adgCMatrix-method
setMethod("as.matrix", "adgCMatrix", function(x, ...) {
  host <- amatrix_materialize_host(x)
  base::as.matrix(host, ...)
})
#' @rdname coerce-methods
#' @usage \method{as.matrix}{adgCMatrix}(x, ...)
#' @export
as.matrix.adgCMatrix <- function(x, ...) {
  host <- amatrix_materialize_host(x)
  base::as.matrix(host, ...)
}
#' @rdname coerce-methods
#' @aliases as.matrix,aTransposeView-method
setMethod("as.matrix", "aTransposeView",  function(x, ...) t(as.matrix(amatrix_materialize_dense(x@source), ...)))
#' @rdname coerce-methods
#' @usage \method{as.matrix}{aTransposeView}(x, ...)
#' @export
as.matrix.aTransposeView <- function(x, ...) {
  t(as.matrix(amatrix_materialize_dense(x@source), ...))
}

# amChol and KronMatrix are S4 classes and need explicit S4 setMethod
# registrations so that `as.matrix(x)` dispatches to the underlying worker.
# Without these, the (S3) helpers `as.matrix.amChol` / `as.matrix.KronMatrix`
# are unreachable through the S4 generic and dispatch falls through to
# `as.matrix.default`, producing "no method for coercing this S4 class to a
# vector". See also planning_docs/quality-tracking.md §7 (stop-ship) — this
# was a latent bug exposed by Track 3 failure-mode tests.
#' @rdname coerce-methods
#' @aliases as.matrix,amChol-method
setMethod("as.matrix", "amChol", function(x, ...) as.matrix.amChol(x, ...))
#' @rdname coerce-methods
#' @aliases as.matrix,KronMatrix-method
setMethod("as.matrix", "KronMatrix", function(x, ...) as.matrix.KronMatrix(x, ...))

#' @rdname coerce-methods
#' @aliases as.numeric,adgeMatrix-method
setMethod("as.numeric", "adgeMatrix", function(x, ...) {
  host <- as.matrix(amatrix_materialize_host(x))
  as.numeric(host, ...)
})
#' @rdname coerce-methods
#' @aliases as.vector,adgeMatrix-method as.vector,aTransposeView-method
setMethod("as.vector",  "adgeMatrix", function(x, mode = "any") {
  host <- as.matrix(amatrix_materialize_host(x))
  as.vector(host, mode)
})

#' @rdname coerce-methods
#' @aliases as.array,adgeMatrix-method
setMethod("as.array", "adgeMatrix", function(x, ...) as.array(as.matrix(amatrix_materialize_host(x)), ...))
#' @rdname coerce-methods
#' @aliases as.array,adgCMatrix-method
setMethod("as.array", "adgCMatrix", function(x, ...) as.array(as.matrix(amatrix_materialize_host(x)), ...))

setReplaceMethod("dimnames", "adgeMatrix", function(x, value) {
  am_set_dimnames(x, value)
})

setReplaceMethod("dimnames", "adgCMatrix", function(x, value) {
  am_set_dimnames(x, value)
})
