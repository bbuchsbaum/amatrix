.amatrix_cpu_dense_matrix <- function(x) {
  if (inherits(x, "adgeMatrix") || inherits(x, "dgeMatrix")) {
    return(.amatrix_dense_slot_matrix(x))
  }
  if (inherits(x, "denseMatrix")) {
    return(.amatrix_dense_slot_matrix(.amatrix_dense_base(x)))
  }
  if (is.matrix(x)) {
    if (!is.double(x)) {
      storage.mode(x) <- "double"
    }
    return(x)
  }
  if (inherits(x, "aMatrix")) {
    return(.amatrix_cpu_dense_matrix(amatrix_materialize_host(x)))
  }
  as.matrix(x)
}

# Some early releases (reproduced on Matrix 1.5-0) crash converting the
# empty triplet inside .Arith.Csparse. Both conformable inputs necessarily
# have no entries. Use the same first nonempty dimnames as the old method.
.amatrix_empty_csc_sum <- function(lhs, rhs) {
  if (!.amatrix_state$legacy_empty_csc ||
      !.amatrix_plain_csc(lhs) || !.amatrix_plain_csc(rhs) ||
      !any(lhs@Dim == 0L) || !identical(lhs@Dim, rhs@Dim)) return(NULL)
  dn <- if (identical(lhs@Dimnames, list(NULL, NULL))) rhs@Dimnames else lhs@Dimnames
  new("dgCMatrix", Dim = lhs@Dim, Dimnames = dn, p = lhs@p)
}

# Arithmetic on plain dgeMatrix operands, computed directly on the data slots.
# Matrix's own Arith methods build and validate a new S4 object on every call
# (~0.35 ms), which dominates small elementwise operations. Returns NULL for
# anything outside the simple cases so the caller falls back to Matrix.
.amatrix_cpu_dense_arith <- function(lhs, rhs, op, ...) {
  if (is.null(rhs) || ...length() > 0L || !is.character(op) || length(op) != 1L ||
      !op %in% c("+", "-", "*", "/", "^")) {
    return(NULL)
  }
  plain_dge <- function(v) identical(class(v), structure("dgeMatrix", package = "Matrix"))
  scalar <- function(v) is.numeric(v) && length(v) == 1L && is.null(attributes(v))
  if (plain_dge(lhs) && plain_dge(rhs)) {
    if (!identical(lhs@Dim, rhs@Dim) || !identical(lhs@Dimnames, rhs@Dimnames)) {
      return(NULL)
    }
    return(.amatrix_plain_dge(do.call(op, list(lhs@x, rhs@x)), lhs@Dim, lhs@Dimnames))
  }
  if (plain_dge(lhs) && scalar(rhs)) {
    return(.amatrix_plain_dge(as.double(do.call(op, list(lhs@x, rhs))), lhs@Dim, lhs@Dimnames))
  }
  if (scalar(lhs) && plain_dge(rhs)) {
    return(.amatrix_plain_dge(as.double(do.call(op, list(lhs, rhs@x))), rhs@Dim, rhs@Dimnames))
  }
  NULL
}

# Matrix operates on the existing data slots, including sparse indices.
# In particular, never expand an n x n sparse Gram matrix to a base matrix.
# Symmetric results need both triangles for our general-storage classes.
.amatrix_cpu_product <- function(kind, x, y = NULL, ...) {
  x <- amatrix_materialize_host(x)
  if (is.null(y) && kind != "matmul" && !...length() && inherits(x, "dgeMatrix")) {
    trans <- identical(kind, "tcrossprod")
    margin <- if (trans) 1L else 2L
    data <- .Call(am_dense_gram, .amatrix_state, x@x, x@Dim, trans)
    return(.amatrix_plain_dge(data, rep.int(x@Dim[margin], 2L),
                             x@Dimnames[c(margin, margin)]))
  }
  y <- amatrix_materialize_host(y)
  result <- switch(kind,
    matmul = x %*% y,
    crossprod = if (is.null(y)) Matrix::crossprod(x, ...) else Matrix::crossprod(x, y, ...),
    tcrossprod = if (is.null(y)) Matrix::tcrossprod(x, ...) else Matrix::tcrossprod(x, y, ...)
  )
  # Preserve the dense binary cross-product contract for filled-in
  # results. Self products and low-density products stay compressed.
  if (kind != "matmul" && !is.null(y) && inherits(result, "dgCMatrix") &&
      length(result@x) > 0.5 * prod(as.double(result@Dim))) {
    return(methods::as(result, "denseMatrix"))
  }
  if (inherits(result, "symmetricMatrix")) {
    return(methods::as(result, "generalMatrix"))
  }
  result
}

.amatrix_cpu_host_value <- function(x) {
  if (inherits(x, "adgCMatrix")) {
    return(amatrix_materialize_host(x))
  }
  if (inherits(x, "aMatrix")) {
    return(.amatrix_cpu_dense_matrix(x))
  }
  x
}

.amatrix_cpu_backend <- function() {
  capabilities <- c("matmul", "crossprod", "tcrossprod", "ewise", "broadcast_ewise", "argmax", "scatter_mean", "segment_sum", "segment_mean", "rowSums", "colSums", "solve", "chol", "qr", "svd", "eigen", "diag")
  features <- c("dense_f64", "dense_f32", "solve", "chol", "svd", "sparse_spmm")

  list(
    capabilities = function() {
      capabilities
    },
    features = function() {
      features
    },
    precision_modes = function() {
      c("strict", "fast")
    },
    available = function() {
      TRUE
    },
    supports = function(op, x, y = NULL) {
      TRUE
    },
    matmul = function(x, y) .amatrix_cpu_product("matmul", x, y),
    crossprod = function(x, y = NULL, ...) .amatrix_cpu_product("crossprod", x, y, ...),
    tcrossprod = function(x, y = NULL, ...) .amatrix_cpu_product("tcrossprod", x, y, ...),
    ewise = function(x, lhs, rhs = NULL, op, ...) {
      if (.amatrix_state$legacy_empty_csc && op %in% c("+", "-")) {
        empty <- .amatrix_empty_csc_sum(lhs, rhs)
        if (!is.null(empty)) return(empty)
      }
      fast <- .amatrix_cpu_dense_arith(lhs, rhs, op, ...)
      if (!is.null(fast)) {
        return(fast)
      }
      if (is.null(rhs)) {
        return(do.call(op, c(list(lhs), list(...))))
      }
      do.call(op, c(list(lhs, rhs), list(...)))
    },
    broadcast_ewise = function(x, lhs, v, margin, op, ...) {
      base::sweep(as.matrix(lhs), MARGIN = margin, STATS = v, FUN = op)
    },
    rowSums = function(x, na.rm = FALSE, dims = 1L) {
      Matrix::rowSums(x, na.rm = na.rm, dims = dims)
    },
    colSums = function(x, na.rm = FALSE, dims = 1L) {
      Matrix::colSums(x, na.rm = na.rm, dims = dims)
    },
    solve = function(x, b = NULL, ...) {
      x <- .amatrix_cpu_host_value(x)
      b <- if (is.null(b)) NULL else .amatrix_cpu_host_value(b)
      if (inherits(x, "sparseMatrix")) {
        if (is.null(b)) return(Matrix::solve(x, ...))
        return(Matrix::solve(x, b, ...))
      }
      if (is.null(b)) {
        return(base::solve(.amatrix_cpu_dense_matrix(x), ...))
      }
      base::solve(.amatrix_cpu_dense_matrix(x), .amatrix_cpu_dense_matrix(b), ...)
    },
    chol = function(x, ...) {
      x <- .amatrix_cpu_host_value(x)
      if (inherits(x, "sparseMatrix")) return(Matrix::chol(x, ...))
      base::chol(.amatrix_cpu_dense_matrix(x), ...)
    },
    qr = function(x, ...) {
      x <- .amatrix_cpu_host_value(x)
      if (inherits(x, "sparseMatrix")) return(Matrix::qr(x, ...))
      base::qr(.amatrix_cpu_dense_matrix(x), ...)
    },
    svd = function(x, nu = min(dim(x)), nv = min(dim(x)), LINPACK = FALSE, ...) {
      x <- .amatrix_cpu_host_value(x)
      if (isTRUE(LINPACK)) {
        stop("LINPACK is not supported", call. = FALSE)
      }
      base::svd(.amatrix_cpu_dense_matrix(x), nu = nu, nv = nv, ...)
    },
    eigen = function(x, symmetric, only.values = FALSE, EISPACK = FALSE) {
      base::eigen(.amatrix_cpu_dense_matrix(.amatrix_cpu_host_value(x)), symmetric = symmetric, only.values = only.values, EISPACK = EISPACK)
    },
    diag = function(x, nrow, ncol, names = TRUE) {
      x <- .amatrix_cpu_host_value(x)
      if (inherits(x, "sparseMatrix")) return(Matrix::diag(x))
      base::diag(.amatrix_cpu_dense_matrix(x), nrow = nrow, ncol = ncol, names = names)
    }
  )
}
