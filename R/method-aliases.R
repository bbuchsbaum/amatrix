#' Internal S4 method dispatch entries
#'
#' These S4 methods are dispatch implementations of standard generics
#' (`%*%`, `[`, `crossprod`, `t`, etc.) for amatrix classes. They are
#' not part of the public API -- use the generics directly. This help
#' page exists only to satisfy R CMD check.
#'
#' @aliases
#'   !,adlgCMatrix-method
#'   !,adlgeMatrix-method
#'   %*%,dgCMatrix,adgeMatrix-method
#'   %*%,dgeMatrix,adgeMatrix-method
#'   [,adgCMatrix,ANY,ANY,ANY-method
#'   [,adgCMatrix,index,index,logical-method
#'   [,adgCMatrix,index,index,missing-method
#'   [,adgCMatrix,index,missing,logical-method
#'   [,adgCMatrix,index,missing,missing-method
#'   [,adgCMatrix,missing,index,logical-method
#'   [,adgCMatrix,missing,index,missing-method
#'   [,adgeMatrix,ANY,ANY,ANY-method
#'   [,adgeMatrix,index,index,logical-method
#'   [,adgeMatrix,index,index,missing-method
#'   [,adgeMatrix,index,missing,logical-method
#'   [,adgeMatrix,index,missing,missing-method
#'   [,adgeMatrix,missing,index,logical-method
#'   [,adgeMatrix,missing,index,missing-method
#'   [,aTransposeView,ANY,ANY,ANY-method
#'   [,aTransposeView,index,index,logical-method
#'   [,aTransposeView,index,index,missing-method
#'   [,aTransposeView,index,missing,logical-method
#'   [,aTransposeView,index,missing,missing-method
#'   [,aTransposeView,missing,index,logical-method
#'   [,aTransposeView,missing,index,missing-method
#'   [<-,adgCMatrix,ANY,ANY,ANY-method
#'   [<-,adgCMatrix,index,index,Matrix-method
#'   [<-,adgCMatrix,index,index,integer-method
#'   [<-,adgCMatrix,index,index,logical-method
#'   [<-,adgCMatrix,index,index,matrix-method
#'   [<-,adgCMatrix,index,index,numeric-method
#'   [<-,adgCMatrix,index,missing,ANY-method
#'   [<-,adgCMatrix,index,missing,Matrix-method
#'   [<-,adgCMatrix,index,missing,integer-method
#'   [<-,adgCMatrix,index,missing,logical-method
#'   [<-,adgCMatrix,index,missing,matrix-method
#'   [<-,adgCMatrix,index,missing,numeric-method
#'   [<-,adgCMatrix,missing,index,ANY-method
#'   [<-,adgCMatrix,missing,index,Matrix-method
#'   [<-,adgCMatrix,missing,index,integer-method
#'   [<-,adgCMatrix,missing,index,logical-method
#'   [<-,adgCMatrix,missing,index,matrix-method
#'   [<-,adgCMatrix,missing,index,numeric-method
#'   [<-,adgeMatrix,ANY,ANY,ANY-method
#'   [<-,adgeMatrix,index,index,Matrix-method
#'   [<-,adgeMatrix,index,index,integer-method
#'   [<-,adgeMatrix,index,index,logical-method
#'   [<-,adgeMatrix,index,index,matrix-method
#'   [<-,adgeMatrix,index,index,numeric-method
#'   [<-,adgeMatrix,index,missing,ANY-method
#'   [<-,adgeMatrix,matrix,missing,ANY-method
#'   [<-,adgeMatrix,Matrix,missing,ANY-method
#'   [<-,adgeMatrix,missing,index,ANY-method
#'   [<-,adgeMatrix,ndenseMatrix,missing,numeric-method
#'   [<-,adgeMatrix,ngeMatrix,missing,numeric-method
#'   crossprod,KronMatrix,matrix-method
#'   crossprod,KronMatrix,missing-method
#'   crossprod,KronMatrix,numeric-method
#'   crossprod,dgCMatrix,adgCMatrix-method
#'   crossprod,dgCMatrix,adgeMatrix-method
#'   crossprod,dgeMatrix,adgCMatrix-method
#'   crossprod,dgeMatrix,adgeMatrix-method
#'   crossprod,matrix,adgCMatrix-method
#'   crossprod,matrix,adgeMatrix-method
#'   crossprod,numeric,adgCMatrix-method
#'   crossprod,numeric,adgeMatrix-method
#'   determinant,KronMatrix,ANY-method
#'   determinant,adgeMatrix,logical-method
#'   determinant,adgeMatrix,missing-method
#'   diag,adgCMatrix-method
#'   diag,adgeMatrix-method
#'   dim,KronMatrix-method
#'   dim,aTransposeView-method
#'   dimnames,aTransposeView-method
#'   dimnames<-,adgCMatrix,ANY-method
#'   dimnames<-,adgeMatrix,ANY-method
#'   eigen,matrix-method
#'   %*%,adgCMatrix,vector-method
#'   %*%,adgeMatrix,vector-method
#'   %*%,numeric,aTransposeView-method
#'   [<-,adgCMatrix,Matrix,missing,replValue-method
#'   [<-,adgCMatrix,index,index,replValue-method
#'   [<-,adgCMatrix,index,missing,replValue-method
#'   [<-,adgCMatrix,matrix,missing,replValue-method
#'   [<-,adgCMatrix,missing,index,replValue-method
#'   [<-,adgeMatrix,Matrix,missing,replValue-method
#'   [<-,adgeMatrix,index,index,replValue-method
#'   [<-,adgeMatrix,index,missing,replValue-method
#'   [<-,adgeMatrix,matrix,missing,replValue-method
#'   [<-,adgeMatrix,missing,index,replValue-method
#'   as.numeric,aTransposeView-method
#'   colMeans,aTransposeView-method
#'   colSums,aTransposeView-method
#'   crossprod,aTransposeView,ANY-method
#'   crossprod,aTransposeView,missing-method
#'   crossprod,adgCMatrix,vector-method
#'   crossprod,adgeMatrix,adgCMatrix-method
#'   crossprod,adgeMatrix,adgeMatrix-method
#'   crossprod,adgeMatrix,CsparseMatrix-method
#'   crossprod,adgeMatrix,denseMatrix-method
#'   crossprod,adgeMatrix,dgeMatrix-method
#'   crossprod,adgeMatrix,matrix-method
#'   crossprod,adgeMatrix,vector-method
#'   diag,aTransposeView-method
#'   kronecker,CsparseMatrix,adgCMatrix-method
#'   kronecker,CsparseMatrix,adgeMatrix-method
#'   kronecker,adgCMatrix,CsparseMatrix-method
#'   kronecker,adgCMatrix,denseMatrix-method
#'   kronecker,adgeMatrix,CsparseMatrix-method
#'   kronecker,adgeMatrix,denseMatrix-method
#'   kronecker,denseMatrix,adgCMatrix-method
#'   kronecker,denseMatrix,adgeMatrix-method
#'   length,aTransposeView-method
#'   log,aTransposeView-method
#'   norm,aTransposeView,character-method
#'   norm,aTransposeView,missing-method
#'   rowMeans,aTransposeView-method
#'   rowSums,aTransposeView-method
#'   solve,aTransposeView,ANY-method
#'   solve,aTransposeView,missing-method
#'   tcrossprod,aTransposeView,ANY-method
#'   tcrossprod,aTransposeView,missing-method
#'   tcrossprod,adgCMatrix,vector-method
#'   tcrossprod,adgeMatrix,adgCMatrix-method
#'   tcrossprod,adgeMatrix,adgeMatrix-method
#'   tcrossprod,adgeMatrix,CsparseMatrix-method
#'   tcrossprod,adgeMatrix,denseMatrix-method
#'   tcrossprod,adgeMatrix,dgeMatrix-method
#'   tcrossprod,adgeMatrix,matrix-method
#'   tcrossprod,adgeMatrix,vector-method
#'   dim<-,adgCMatrix-method
#'   dim<-,adgeMatrix-method
#'   isSymmetric,adgCMatrix-method
#'   isSymmetric,adgeMatrix-method
#'   Summary,adgeMatrix-method
#'   anyNA,adgeMatrix-method
#'   as.integer,adgeMatrix-method
#'   as.logical,adgeMatrix-method
#'   is.na,adgeMatrix-method
#'   is.nan,adgeMatrix-method
#'   is.finite,adgeMatrix-method
#'   is.infinite,adgeMatrix-method
#'   nnzero,adgeMatrix-method
#'   rep,adgeMatrix-method
#'   mean,aTransposeView-method
#'   mean,adgCMatrix-method
#'   mean,adgeMatrix-method
#'   mean,adlgCMatrix-method
#'   mean,adlgeMatrix-method
#'   sweep,adgCMatrix-method
#'   sweep,adgeMatrix-method
#'   which,adlgCMatrix-method
#'   which,adlgeMatrix-method
#'   log,adgCMatrix-method
#'   log,adgeMatrix-method
#'   norm,adgCMatrix,character-method
#'   norm,adgCMatrix,missing-method
#'   norm,adgeMatrix,character-method
#'   norm,adgeMatrix,missing-method
#'   norm,numeric,character-method
#'   norm,numeric,missing-method
#'   qr,adgCMatrix-method
#'   qr,adgeMatrix-method
#'   qr.Q,amQR-method
#'   qr.R,amQR-method
#'   qr.X,amQR-method
#'   qr.coef,amQR,ANY-method
#'   qr.fitted,amQR,ANY-method
#'   qr.qty,amQR,ANY-method
#'   qr.qy,amQR,ANY-method
#'   qr.resid,amQR,ANY-method
#'   qr.solve,amQR,ANY-method
#'   qr.solve,amQR,missing-method
#'   solve,KronMatrix,matrix-method
#'   solve,KronMatrix,missing-method
#'   solve,KronMatrix,numeric-method
#'   t,KronMatrix-method
#'   t,aTransposeView-method
#'   t,adgCMatrix-method
#'   t,adgeMatrix-method
#'   tcrossprod,dgCMatrix,adgCMatrix-method
#'   tcrossprod,dgCMatrix,adgeMatrix-method
#'   tcrossprod,dgeMatrix,adgCMatrix-method
#'   tcrossprod,dgeMatrix,adgeMatrix-method
#'   tcrossprod,matrix,adgCMatrix-method
#'   tcrossprod,matrix,adgeMatrix-method
#'   tcrossprod,numeric,adgCMatrix-method
#'   tcrossprod,numeric,adgeMatrix-method
#' @keywords internal
#' @name amatrix-methods-internal
NULL

# ── Identity-safe unary / rounding methods ───────────────────────────────────
#
# Matrix implements unary minus, round(), signif() and zapsmall() as
# `x@x <- f(x@x); x`, which preserves every amatrix slot — including
# `object_id` and `finalizer_env`. The result would then be a *different*
# matrix sharing the identity of its source, so identity-keyed caches
# (Cholesky / QR / XtX) and the residency registry would hand back state that
# belongs to the original data. These methods route through the host value and
# mint a fresh wrapper instead.

.amatrix_fresh_like <- function(x, host_value) {
  if (inherits(x, "adgCMatrix")) {
    if (!inherits(host_value, "dgCMatrix")) {
      host_value <- methods::as(methods::as(methods::as(host_value, "dMatrix"), "generalMatrix"), "CsparseMatrix")
    }
    return(new_adgCMatrix(
      host_value,
      preferred_backend = x@preferred_backend,
      policy = x@policy,
      precision = x@precision
    ))
  }
  .amatrix_rewrap_like(x, host_value)
}

.amatrix_plain_host <- function(x) {
  host <- amatrix_materialize_host(x)
  if (inherits(x, "adgCMatrix")) {
    methods::as(host, "dgCMatrix")
  } else {
    out <- as.matrix(host)
    dimnames(out) <- dimnames(x)
    out
  }
}

#' @noRd
setMethod("Arith", signature(e1 = "adgeMatrix", e2 = "missing"), function(e1, e2) {
  if (identical(.Generic, "+")) return(e1)
  .amatrix_fresh_like(e1, methods::callGeneric(.amatrix_plain_host(e1)))
})

#' @noRd
setMethod("Arith", signature(e1 = "adgCMatrix", e2 = "missing"), function(e1, e2) {
  if (identical(.Generic, "+")) return(e1)
  .amatrix_fresh_like(e1, methods::callGeneric(.amatrix_plain_host(e1)))
})

#' @noRd
setMethod("Math2", signature(x = "adgeMatrix"), function(x, digits) {
  host <- .amatrix_plain_host(x)
  value <- if (missing(digits)) methods::callGeneric(host) else methods::callGeneric(host, digits)
  .amatrix_fresh_like(x, value)
})

#' @noRd
setMethod("Math2", signature(x = "adgCMatrix"), function(x, digits) {
  host <- .amatrix_plain_host(x)
  value <- if (missing(digits)) methods::callGeneric(host) else methods::callGeneric(host, digits)
  .amatrix_fresh_like(x, value)
})

# base::zapsmall() gained arguments in R 4.4, so the method definition takes
# its formals from the running R rather than hard-coding either signature.
.amatrix_zapsmall_method <- local({
  f <- function() NULL
  formals(f) <- formals(base::zapsmall)
  body(f) <- quote({
    cl <- match.call()
    cl[[1L]] <- quote(zapsmall)
    cl$x <- .amatrix_plain_host(x)
    .amatrix_fresh_like(x, eval(cl, parent.frame()))
  })
  f
})

#' @noRd
setMethod("zapsmall", signature(x = "adgeMatrix"), .amatrix_zapsmall_method)

#' @noRd
setMethod("zapsmall", signature(x = "adgCMatrix"), .amatrix_zapsmall_method)

# ── Base generics that must work with only amatrix attached ──────────────────
#
# mean(), which() and isSymmetric() dispatch on amatrix classes through S4
# generics that Matrix creates. Matrix is imported, not attached, so unless
# amatrix exports those generics itself a user who only called
# library(amatrix) got base behaviour: mean(A) returned NA with a warning and
# which(A > 2) / isSymmetric(A) failed.

# A resident handle can change the device copy without changing x@x.
# Only use the slots while they are current and the plain class still
# dispatches to Matrix. Leave other calls to its installed methods.
setMethod("Summary", "adgeMatrix", function(x, ..., na.rm = FALSE) {
  if (missing(...)) {
    value <- .Call(am_dense_summary, x, .Generic, na.rm)
    if (!is.null(value)) return(value)
  }
  callGeneric(amatrix_materialize_host(x), ..., na.rm = na.rm)
})

setMethod("anyNA", "adgeMatrix", function(x, recursive = FALSE) {
  if (missing(recursive)) {
    data <- .Call(am_summary_data, x, quote(anyNA))
    if (!is.null(data)) return(anyNA(data))
    return(anyNA(amatrix_materialize_host(x)))
  }
  anyNA(amatrix_materialize_host(x), recursive = recursive)
})

.amatrix_dense_mask <- function(x, name, test) {
  mask <- .amatrix_state$nge_prototype
  if (!is.null(mask)) {
    data <- .Call(am_summary_data, x, name)
    if (!is.null(data)) {
      attr(mask, "x") <- test(data)
      attr(mask, "Dim") <- x@Dim
      attr(mask, "Dimnames") <- x@Dimnames
      return(mask)
    }
  }
  test(amatrix_materialize_host(x))
}

setMethod("is.na", "adgeMatrix", function(x) .amatrix_dense_mask(x, quote(is.na), is.na))
setMethod("is.nan", "adgeMatrix", function(x) .amatrix_dense_mask(x, quote(is.nan), is.nan))
setMethod("is.finite", "adgeMatrix", function(x) .amatrix_dense_mask(x, quote(is.finite), is.finite))
setMethod("is.infinite", "adgeMatrix", function(x) .amatrix_dense_mask(x, quote(is.infinite), is.infinite))

setMethod("nnzero", "adgeMatrix", function(x, na.counted = NA) {
  if (missing(na.counted)) {
    value <- .Call(am_dense_summary, x, quote(nnzero), NULL)
    if (!is.null(value)) return(value)
    return(Matrix::nnzero(amatrix_materialize_host(x)))
  }
  Matrix::nnzero(amatrix_materialize_host(x), na.counted)
})

setMethod("as.integer", "adgeMatrix", function(x, ...) {
  if (nargs() == 1L) {
    value <- .Call(am_dense_summary, x, quote(as.integer), NULL)
    if (!is.null(value)) return(value)
  }
  as.integer(amatrix_materialize_host(x), ...)
})

setMethod("as.logical", "adgeMatrix", function(x, ...) {
  if (nargs() == 1L) {
    value <- .Call(am_dense_summary, x, quote(as.logical), NULL)
    if (!is.null(value)) return(value)
  }
  as.logical(amatrix_materialize_host(x), ...)
})

setMethod("rep", "adgeMatrix", function(x, ...) {
  data <- .Call(am_repeat_input, x)
  if (is.double(data)) return(rep(data, ...))
  if (is.null(data)) return(rep(amatrix_materialize_host(x), ...))
  data <- x@x
  if (nargs() == 2L && is.null(...names()) && !missing(..1)) {
    value <- .Call(am_dense_repeat, x, data, ..1)
    if (!is.null(value)) return(value)
  }
  rep(data, ...)
})

#' @noRd
setMethod("mean", "adgeMatrix", function(x, ...) {
  data <- .Call(am_summary_data, x, quote(mean))
  if (is.null(data)) return(Matrix::mean(amatrix_materialize_host(x), ...))
  if (nargs() == 1L) {
    value <- .Call(am_dense_mean, x, data, FALSE)
    if (!is.null(value)) return(value)
  } else if (nargs() == 2L && !missing(..1) && identical(...names(), "na.rm")) {
    value <- .Call(am_dense_mean, x, data, ..1)
    if (!is.null(value)) return(value)
  }
  mean.default(data, ...)
})

#' @noRd
setMethod("mean", "adgCMatrix", function(x, ...) {
  Matrix::mean(amatrix_materialize_host(x), ...)
})

for (.cls in c("adlgeMatrix", "adlgCMatrix")) {
  setMethod("mean", .cls, function(x, ...) Matrix::mean(.amatrix_logical_host_arg(x), ...))
  setMethod("which", .cls, function(x, arr.ind = FALSE, useNames = TRUE) {
    Matrix::which(.amatrix_logical_host_arg(x), arr.ind = arr.ind, useNames = useNames)
  })
}
rm(.cls)

#' @noRd
setMethod("isSymmetric", "adgCMatrix", function(object, ...) {
  Matrix::isSymmetric(amatrix_materialize_host(object), ...)
})

# ── dim<- ─────────────────────────────────────────────────────────────────────
#
# Reshaping changes what the object is, so it gets a fresh identity (cached
# factors of the old shape must not be found again) and, as for a base matrix,
# its dimnames are dropped. Matrix's inherited method kept both, which left an
# invalid object whenever dimnames were present.

.amatrix_check_new_dim <- function(x, value) {
  if (!is.numeric(value) || length(value) != 2L || anyNA(value) || any(value < 0)) {
    stop("dim(x) must be a non-negative numeric vector of length 2", call. = FALSE)
  }
  if (prod(as.double(value)) != prod(as.double(dim(x)))) {
    stop(sprintf("dims [product %.0f] do not match the length of object [%.0f]",
                 prod(as.double(value)), prod(as.double(dim(x)))), call. = FALSE)
  }
  as.integer(value)
}

#' @noRd
setMethod("dim<-", "adgeMatrix", function(x, value) {
  value <- .amatrix_check_new_dim(x, value)
  .amatrix_cache_invalidate_object(x@object_id)
  .amatrix_new_dense(
    data = amatrix_materialize_dense(x)@x,
    dim = value,
    preferred_backend = x@preferred_backend,
    policy = x@policy,
    precision = x@precision
  )
})

#' @noRd
setMethod("dim<-", "adgCMatrix", function(x, value) {
  value <- .amatrix_check_new_dim(x, value)
  host <- amatrix_materialize_host(x)
  dimnames(host) <- list(NULL, NULL)
  dim(host) <- value
  .amatrix_cache_invalidate_object(x@object_id)
  new_adgCMatrix(
    methods::as(methods::as(methods::as(host, "dMatrix"), "generalMatrix"), "CsparseMatrix"),
    preferred_backend = x@preferred_backend,
    policy = x@policy,
    precision = x@precision
  )
})
