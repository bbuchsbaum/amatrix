# dispatch-hardening.R
#
# Additional S4 methods that close dispatch gaps where a plain matrix or numeric
# is passed as the *left-hand* argument and an adgeMatrix appears on the right.
# Without these, S4 falls through to the base R generic which coerces the
# adgeMatrix to a plain matrix, silently destroying GPU residency.
#
# Covered gaps:
#   crossprod(matrix,  adgeMatrix) — x(m×k), y(m×n), result k×n
#   tcrossprod(matrix, adgeMatrix) — x(k×m) %*% t(y)(n×m) = k×n
#   crossprod(numeric, adgeMatrix) — treat numeric as column vector, result = 1×n
#
# A CPU kernel can borrow an ordinary argument for the duration of the
# call. The full planner needs a temporary object with the same preferences
# as the wrapped operand. Preserve compressed storage on either path.

# Older Matrix methods keep names on the free axis of a sparse outer
# product. Probe the running installation once, only for named vectors.
# Do not read either operand back from a device to determine its labels.
.amatrix_sparse_outer_names <- function(v) {
  if (length(v) == 1L || is.null(names(v))) return(NULL)
  keep <- .amatrix_state$sparse_outer_names
  if (is.null(keep)) {
    probe <- new("dgCMatrix", Dim = c(2L, 1L), p = 0:1, i = 0L, x = 1)
    keep <- !is.null(colnames(probe %*% c(a = 1, b = 2)))
    .amatrix_state$sparse_outer_names <- keep
  }
  if (keep) names(v)
}

.amatrix_wrap_for_rhs <- function(x, y, vector_as) {
  if (inherits(x, "aMatrix")) {
    return(x)
  }

  rows <- NULL
  if (is.numeric(x) && is.null(dim(x))) {
    x <- if (identical(vector_as, "row")) {
      matrix(x, nrow = 1L)
    } else {
      if (inherits(y, "adgCMatrix")) rows <- .amatrix_sparse_outer_names(x)
      matrix(x, ncol = 1L)
    }
  }

  if (inherits(x, "dgCMatrix")) {
    return(new_adgCMatrix(
      x,
      preferred_backend = y@preferred_backend,
      policy = y@policy,
      precision = y@precision,
      automatic = isTRUE(y@finalizer_env$auto_spmm)
    ))
  }

  wrapped <- new_adgeMatrix(
    if (inherits(x, "dgeMatrix")) x else as.matrix(x),
    preferred_backend = y@preferred_backend,
    policy = y@policy,
    precision = y@precision
  )
  if (!is.null(rows)) wrapped@Dimnames[[1L]] <- rows
  wrapped
}

.amatrix_left_matmul <- function(x, y) {
  value <- .Call(am_cpu_product, .amatrix_state, x, y, 0L)
  if (!is.null(value)) return(value)
  orientation <- if (nrow(y) == 1L) "col" else "row"
  lhs <- .amatrix_wrap_for_rhs(x, y, orientation)
  # The caller cannot reuse a temporary upload. Release it on both
  # success and failure, without disturbing an existing wrapper.
  if (!inherits(x, "aMatrix")) on.exit(amatrix_release_resident(lhs))
  am_matmul(lhs, y)
}

.amatrix_left_crossprod <- function(x, y, ...) {
  if (!...length()) {
    value <- .Call(am_cpu_product, .amatrix_state, x, y, 1L)
    if (!is.null(value)) return(value)
  }
  # Some Matrix releases interpret a long vector against a one-row
  # sparse matrix as an outer product, others reject it.
  if (inherits(y, "adgCMatrix") && is.numeric(x) && is.null(dim(x)) &&
      y@Dim[1L] == 1L && length(x) != 1L && .amatrix_cpu_first(y) &&
      is.null(.amatrix_resident_entry(y))) {
    return(.amatrix_wrap_computed(y, Matrix::crossprod(x, amatrix_materialize_host(y), ...)))
  }
  lhs <- .amatrix_wrap_for_rhs(x, y, "col")
  if (!inherits(x, "aMatrix")) on.exit(amatrix_release_resident(lhs))
  am_crossprod(lhs, y, ...)
}

.amatrix_left_tcrossprod <- function(x, y, ...) {
  if (!...length()) {
    value <- .Call(am_cpu_product, .amatrix_state, x, y, 2L)
    if (!is.null(value)) return(value)
  }
  orientation <- if (ncol(y) == 1L) "col" else "row"
  lhs <- .amatrix_wrap_for_rhs(x, y, orientation)
  if (!inherits(x, "aMatrix")) on.exit(amatrix_release_resident(lhs))
  am_tcrossprod(lhs, y, ...)
}

# Keep the signatures explicit for tools/audit-dispatch.R.
#' @noRd
setMethod("crossprod", signature(x = "matrix", y = "adgeMatrix"), .amatrix_left_crossprod)
#' @noRd
setMethod("tcrossprod", signature(x = "matrix", y = "adgeMatrix"), .amatrix_left_tcrossprod)
#' @noRd
setMethod("crossprod", signature(x = "numeric", y = "adgeMatrix"), .amatrix_left_crossprod)
#' @noRd
setMethod("%*%", signature(x = "matrix", y = "adgCMatrix"), .amatrix_left_matmul)
#' @noRd
setMethod("%*%", signature(x = "numeric", y = "adgCMatrix"), .amatrix_left_matmul)
#' @noRd
setMethod("%*%", signature(x = "dgeMatrix", y = "adgCMatrix"), .amatrix_left_matmul)
#' @noRd
setMethod("%*%", signature(x = "dgCMatrix", y = "adgCMatrix"), .amatrix_left_matmul)
#' @noRd
setMethod("crossprod", signature(x = "matrix", y = "adgCMatrix"), .amatrix_left_crossprod)
#' @noRd
setMethod("crossprod", signature(x = "numeric", y = "adgCMatrix"), .amatrix_left_crossprod)
#' @noRd
setMethod("crossprod", signature(x = "dgeMatrix", y = "adgCMatrix"), .amatrix_left_crossprod)
#' @noRd
setMethod("crossprod", signature(x = "dgCMatrix", y = "adgCMatrix"), .amatrix_left_crossprod)
#' @noRd
setMethod("tcrossprod", signature(x = "matrix", y = "adgCMatrix"), .amatrix_left_tcrossprod)
#' @noRd
setMethod("tcrossprod", signature(x = "numeric", y = "adgCMatrix"), .amatrix_left_tcrossprod)
#' @noRd
setMethod("tcrossprod", signature(x = "dgeMatrix", y = "adgCMatrix"), .amatrix_left_tcrossprod)
#' @noRd
setMethod("tcrossprod", signature(x = "dgCMatrix", y = "adgCMatrix"), .amatrix_left_tcrossprod)
#' @noRd
setMethod("%*%", signature(x = "dgeMatrix", y = "adgeMatrix"), .amatrix_left_matmul)
#' @noRd
setMethod("%*%", signature(x = "dgCMatrix", y = "adgeMatrix"), .amatrix_left_matmul)
#' @noRd
setMethod("crossprod", signature(x = "dgeMatrix", y = "adgeMatrix"), .amatrix_left_crossprod)
#' @noRd
setMethod("crossprod", signature(x = "dgCMatrix", y = "adgeMatrix"), .amatrix_left_crossprod)
#' @noRd
setMethod("tcrossprod", signature(x = "numeric", y = "adgeMatrix"), .amatrix_left_tcrossprod)
#' @noRd
setMethod("tcrossprod", signature(x = "dgeMatrix", y = "adgeMatrix"), .amatrix_left_tcrossprod)
#' @noRd
setMethod("tcrossprod", signature(x = "dgCMatrix", y = "adgeMatrix"), .amatrix_left_tcrossprod)

# ── Signatures that Matrix otherwise wins ────────────────────────────────────
#
# S4 picks the method with the smallest total class distance. Matrix defines
# methods on (denseMatrix, vector), (denseMatrix, matrix),
# (denseMatrix, index, missing, replValue), ... and those beat amatrix's
# (adgeMatrix, ANY) fallbacks because "ANY" is further away than the
# two-step adgeMatrix -> denseMatrix inheritance. The inherited method then
# returns a plain dgeMatrix / dgCMatrix: values are right, but the amatrix
# class, its metadata and backend dispatch are silently lost. Which Matrix
# signatures exist differs between Matrix releases, so the pairs below are
# declared explicitly: each is exact on the amatrix argument and matches
# Matrix's class on the other, which makes the amatrix method strictly closer.

for (.cls in c("adgeMatrix", "adgCMatrix")) {
  setMethod("%*%", signature(x = .cls, y = "vector"), am_matmul)
  setMethod("crossprod", signature(x = .cls, y = "vector"), am_crossprod)
  setMethod("tcrossprod", signature(x = .cls, y = "vector"), am_tcrossprod)
}

# Early Matrix releases have an exact dgeMatrix,dgeMatrix method, which
# can win over adgeMatrix,denseMatrix even with a wrapped left operand.
for (.ycls in c("matrix", "denseMatrix", "dgeMatrix", "CsparseMatrix", "adgeMatrix", "adgCMatrix")) {
  setMethod("crossprod", signature(x = "adgeMatrix", y = .ycls), am_crossprod)
  setMethod("tcrossprod", signature(x = "adgeMatrix", y = .ycls), am_tcrossprod)
}

for (.pair in list(c("adgeMatrix", "denseMatrix"), c("denseMatrix", "adgeMatrix"),
                   c("adgeMatrix", "CsparseMatrix"), c("CsparseMatrix", "adgeMatrix"),
                   c("adgCMatrix", "CsparseMatrix"), c("CsparseMatrix", "adgCMatrix"),
                   c("adgCMatrix", "denseMatrix"), c("denseMatrix", "adgCMatrix"))) {
  setMethod("kronecker", signature(.pair[[1L]], .pair[[2L]]),
            function(X, Y, FUN = "*", make.dimnames = FALSE, ...) {
              .am_kronecker_result(X, Y, FUN, make.dimnames, ...)
            })
}

# Sub-assignment. `[<-` dispatches on (x, i, j, value) and Matrix declares its
# methods with value = "replValue".
for (.cls in c("adgeMatrix", "adgCMatrix")) {
  setReplaceMethod("[", signature(x = .cls, i = "index", j = "missing", value = "replValue"),
    function(x, i, j, ..., value) {
      am_subassign(x, i, j, ..., value = value, .linear = missing(j) && nargs() <= 3L)
    })
  setReplaceMethod("[", signature(x = .cls, i = "missing", j = "index", value = "replValue"),
    function(x, i, j, ..., value) {
      am_subassign(x, i, j, ..., value = value, .linear = FALSE)
    })
  setReplaceMethod("[", signature(x = .cls, i = "index", j = "index", value = "replValue"),
    function(x, i, j, ..., value) {
      am_subassign(x, i, j, ..., value = value, .linear = FALSE)
    })
  # Matrix-valued subscripts (logical masks, two-column index matrices) are
  # always the one-subscript form.
  for (.icls in c("matrix", "Matrix")) {
    setReplaceMethod("[", signature(x = .cls, i = .icls, j = "missing", value = "replValue"),
      function(x, i, j, ..., value) {
        am_subassign(x, i, value = value, .linear = TRUE)
      })
  }
}
rm(.cls, .ycls, .pair, .icls)

# Matrix defines `Logic` group methods on its logical classes. A method on the
# more specific group generic is preferred over one on `Ops`, so the amatrix
# `Ops` methods for the logical wrappers never saw `&` / `|` and the result
# came back as a plain lgCMatrix / lgeMatrix.
for (.e1 in c("adlgCMatrix", "adlgeMatrix")) {
  for (.e2 in c("adlgCMatrix", "adlgeMatrix")) {
    setMethod("Logic", signature(e1 = .e1, e2 = .e2), function(e1, e2) {
      .amatrix_rewrap_value(e1, callGeneric(.amatrix_logical_host_arg(e1), .amatrix_logical_host_arg(e2)))
    })
  }
}
rm(.e1, .e2)
