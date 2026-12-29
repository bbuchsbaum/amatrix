# Local functions for scripts that inspect exact Matrix classes. The
# constructors and generic method tables are unchanged. Keep generic calls
# lazy on other classes and use the same caller masking rules as wrap.
.amatrix_matrix_bindings <- function() {
  policy <- amatrix_default_policy()
  precision <- amatrix_default_precision()
  # Field order shared with matrix_cpu. Capture the preference of this
  # block, never a driver, device handle or native address.
  route <- list(preferred = .amatrix_default_preferred_backend(policy, precision),
                policy = policy, precision = precision)
  original <- list(
    `%*%` = base::`%*%`, crossprod = Matrix::crossprod, tcrossprod = Matrix::tcrossprod,
    rowSums = Matrix::rowSums, colSums = Matrix::colSums,
    rowMeans = Matrix::rowMeans, colMeans = Matrix::colMeans,
    `+` = base::`+`, `-` = base::`-`, `*` = base::`*`, `[` = base::`[`, as.matrix = Matrix::as.matrix
  )
  local <- list(
    `%*%` = function(x, y) {
      value <- .Call(am_matrix_product, .amatrix_state, x, y, 0L, route)
      if (is.list(value)) value <- .amatrix_matrix_compute(route, x, y, "%*%")
      if (!is.null(value)) return(value)
      base::`%*%`(x, y)
    },
    crossprod = .amatrix_matrix_cross(Matrix::crossprod, 1L, route),
    tcrossprod = .amatrix_matrix_cross(Matrix::tcrossprod, 2L, route),
    rowSums = .amatrix_matrix_margin(Matrix::rowSums, 0L, route),
    colSums = .amatrix_matrix_margin(Matrix::colSums, 1L, route),
    rowMeans = .amatrix_matrix_margin(Matrix::rowMeans, 2L, route),
    colMeans = .amatrix_matrix_margin(Matrix::colMeans, 3L, route),
    `+` = function(e1, e2) {
      if (missing(e2)) return(+e1)
      value <- .Call(am_matrix_arith, .amatrix_state, e1, e2, "+", route)
      if (is.list(value)) value <- .amatrix_matrix_compute(route, e1, e2, "+")
      if (!is.null(value)) return(value)
      empty <- .amatrix_empty_csc_sum(e1, e2)
      if (!is.null(empty)) return(empty)
      e1 + e2
    },
    `-` = function(e1, e2) {
      if (missing(e2)) return(-e1)
      value <- .Call(am_matrix_arith, .amatrix_state, e1, e2, "-", route)
      if (is.list(value)) value <- .amatrix_matrix_compute(route, e1, e2, "-")
      if (!is.null(value)) return(value)
      empty <- .amatrix_empty_csc_sum(e1, e2)
      if (!is.null(empty)) return(empty)
      e1 - e2
    },
    `*` = function(e1, e2) {
      value <- .Call(am_matrix_arith, .amatrix_state, e1, e2, "*", route)
      if (is.list(value)) value <- .amatrix_matrix_compute(route, e1, e2, "*")
      if (!is.null(value)) return(value)
      e1 * e2
    },
    `[` = .amatrix_matrix_bracket,
    as.matrix = function(x, ...) {
      if (!...length()) {
        value <- .Call(am_matrix_read, x)
        if (!is.null(value)) return(value)
      }
      Matrix::as.matrix(x, ...)
    }
  )
  list(original = original, local = local)
}

.amatrix_matrix_margin <- function(generic, kind, route) {
  force(kind)
  force(generic)
  force(route)
  function(x, na.rm = FALSE, ...) {
    if (!...length() && (missing(na.rm) || inherits(x, c("dgeMatrix", "dgCMatrix")))) {
      value <- .Call(am_matrix_reduce, .amatrix_state, x, kind, na.rm, route)
      if (is.list(value)) {
        input <- .amatrix_matrix_input(x, route)
        on.exit(amatrix_release_resident(input))
        return(generic(input, na.rm = na.rm))
      }
      if (!is.null(value)) return(value)
    }
    if (missing(na.rm)) generic(x, ...) else generic(x, na.rm = na.rm, ...)
  }
}

.amatrix_matrix_cross <- function(generic, kind, route) {
  force(kind)
  force(generic)
  force(route)
  function(x, y = NULL, ...) {
    if (!...length()) {
      value <- .Call(am_matrix_product, .amatrix_state, x, y, kind, route)
      if (is.list(value))
        value <- .amatrix_matrix_compute(route, x, y, if (kind == 1L) "crossprod" else "tcrossprod")
      if (!is.null(value)) return(value)
    }
    if (missing(y)) generic(x, ...) else generic(x, y, ...)
  }
}

.amatrix_matrix_bracket <- function(x, ..., drop = TRUE) {
  if (isS4(x) && ...length() == 2L && missing(..1) && !missing(..2) &&
      identical(class(x), .amatrix_dge_class)) {
    value <- .Call(am_matrix_columns, .amatrix_state, x, ..2, drop)
    if (!is.null(value)) return(value)
  }
  if (missing(drop)) x[...] else x[..., drop = drop]
}

.amatrix_dge_class <- structure("dgeMatrix", package = "Matrix")

# The native paths return ordinary results, NULL for the live generic,
# or the route list when a supported operation needs the full planner.
# Only fresh temporary wrappers own registry keys. A read-through slot
# owns its own device reference and can leave this scope without a key.
.amatrix_matrix_input <- function(x, route) {
  if (!isS4(x)) return(x)
  .amatrix_scope_inputs(list(x), route$policy, route$precision, route$preferred)[[1L]]
}

.amatrix_matrix_compute <- function(route, x, y, op) {
  # Cold sparse accelerators require a dense right-hand side. The
  # wrapped sparse pair may densify or return general storage.
  if (.amatrix_plain_csc(x) && (is.null(y) || .amatrix_plain_csc(y))) return(NULL)
  a <- .amatrix_matrix_input(x, route)
  b <- .amatrix_matrix_input(y, route)
  result <- NULL
  keep_view <- FALSE
  on.exit({
    .amatrix_release_resident(result, keep_view = keep_view)
    amatrix_release_resident(b)
    amatrix_release_resident(a)
  })
  result <- switch(op,
    `%*%` = am_matmul(a, b),
    crossprod = am_crossprod(a, b),
    tcrossprod = am_tcrossprod(a, b),
    am_ewise(op, a, b)
  )
  if (!is.null(y) && inherits(result, "adgeMatrix") &&
      isTRUE(result@finalizer_env$host_view) && !.amatrix_host_slot_stale(result)) {
    keep_view <- TRUE
    return(.amatrix_plain_dge(result@x, result@Dim, result@Dimnames, result@factors))
  }
  host <- amatrix_materialize_host(result)
  if (is.null(y)) .Call(am_matrix_upper, .amatrix_state, host) else host
}
