# Local functions for scripts that inspect exact Matrix classes. The
# constructors and generic method tables are unchanged. Keep generic calls
# lazy on other classes and use the same caller masking rules as wrap.
.amatrix_matrix_bindings <- function() {
  policy <- .amatrix_state$default_policy
  precision <- .amatrix_state$default_precision
  # Strict mode never discovers a preferred accelerator. Its validated
  # policy alone identifies the template. The operators still consult
  # the live registry, and the caller's bindings are checked on entry.
  cache <- .amatrix_state$matrix_scopes
  strict <- identical(precision, "strict") && is.null(attributes(policy))
  automatic <- identical(precision, "fast") && identical(policy, "auto")
  key <- if (strict) policy else if (automatic) "auto/fast" else paste0(policy, "/", precision)
  existing <- cache[[key]]
  if (strict && !is.null(existing)) return(existing)
  # Fast automatic selection depends on current registration and health.
  preferred <- if (automatic) .amatrix_default_fast_backend() else
    .amatrix_default_preferred_backend(policy, precision)
  if (identical(existing$preferred, preferred)) return(existing)
  route <- list(preferred = preferred, policy = policy, precision = precision)
  cache[[key]] <- .amatrix_make_matrix_bindings(route)
  cache[[key]]
}

.amatrix_make_matrix_bindings <- function(route) {
  # Field order shared with matrix_cpu. Capture the preference of this
  # block, never a driver, device handle or native address.
  force(route)
  original <- list(
    t = Matrix::t, diag = Matrix::diag,
    solve = Matrix::solve,
    chol = Matrix::chol, Cholesky = Matrix::Cholesky, chol2inv = Matrix::chol2inv,
    lu = Matrix::lu, BunchKaufman = Matrix::BunchKaufman, Schur = Matrix::Schur,
    qr = Matrix::qr, qr.Q = Matrix::qr.Q, qr.R = Matrix::qr.R, qr.solve = qr.solve,
    qrR = Matrix::qrR, qr2rankMatrix = Matrix::qr2rankMatrix,
    qr.qy = Matrix::qr.qy, qr.qty = Matrix::qr.qty, qr.coef = Matrix::qr.coef,
    qr.fitted = Matrix::qr.fitted, qr.resid = Matrix::qr.resid,
    `%*%` = base::`%*%`, crossprod = Matrix::crossprod, tcrossprod = Matrix::tcrossprod,
    rowSums = Matrix::rowSums, colSums = Matrix::colSums,
    rowMeans = Matrix::rowMeans, colMeans = Matrix::colMeans,
    `+` = base::`+`, `-` = base::`-`, `*` = base::`*`, `/` = base::`/`,
    `[` = base::`[`, as.matrix = Matrix::as.matrix
  )
  local <- list(
    diag = function(x = 1, ..., names = TRUE) {
      if (missing(x)) {
        if (missing(names)) return(Matrix::diag(...))
        return(Matrix::diag(..., names = names))
      }
      if (!...length() && isS4(x)) {
        value <- .Call(am_matrix_diagonal, .amatrix_state, x, names)
        if (!is.null(value)) return(value)
      }
      x <- .amatrix_plain_factor(x)
      if (missing(names)) Matrix::diag(x, ...) else Matrix::diag(x, ..., names = names)
    },
    t = function(x) {
      value <- .Call(am_matrix_transpose, .amatrix_state, x, FALSE)
      if (!is.null(value)) return(value)
      Matrix::t(.amatrix_plain_input(x))
    },
    # A pre-existing wrapper may carry a deferred host slot. Dispatch on
    # the current host value so Matrix chooses triangular storage, pivots,
    # factor classes and version-specific defaults itself.
    chol = function(x, ...) {
      if (nargs() == 1L) {
        f <- .Call(am_matrix_factor, .amatrix_state, environment(), quote(chol))
        if (identical(route$precision, "fast") &&
            (identical(class(x), .amatrix_dge_class) || inherits(x, "adgeMatrix")) &&
            .amatrix_standard_chol())
          return(.amatrix_matrix_compute(route, x, NULL, "chol"))
        if (is.function(f)) return(.amatrix_plain_chol(x, f))
      }
      Matrix::chol(.amatrix_plain_input(x), ...)
    },
    Cholesky = function(A, ...) {
      if (nargs() == 1L) {
        f <- .Call(am_matrix_factor, .amatrix_state, environment(), quote(Cholesky))
        if (is.function(f)) return(f(A))
        if (!is.null(f)) return(f)
      }
      Matrix::Cholesky(.amatrix_plain_input(A), ...)
    },
    chol2inv = .amatrix_factor_call(Matrix::chol2inv, quote(chol2inv)),
    lu = .amatrix_factor_call(Matrix::lu, quote(lu)),
    BunchKaufman = .amatrix_factor_call(function(x, ...) {
      Matrix::BunchKaufman(.amatrix_checked_bk_input(x), ...)
    }, quote(BunchKaufman)),
    Schur = function(x, ...) {
      if (nargs() == 1L) {
        f <- .Call(am_matrix_factor, .amatrix_state, environment(), quote(Schur))
        if (is.function(f)) return(.amatrix_plain_schur(x, f))
      }
      Matrix::Schur(.amatrix_plain_input(x), ...)
    },
    qr = function(x, ...) {
      if (!...length()) {
        value <- .Call(am_matrix_qr, .amatrix_state, environment())
        if (is.function(value)) return(value(x))
        if (!is.null(value)) return(value)
      }
      x <- .amatrix_plain_input(x)
      if (identical(class(x), .amatrix_dge_class)) {
        # Matrix delegates dense QR to UseMethod. Resolve caller-local S3
        # methods there. Keep ... lazy and evaluate the original x only once.
        call <- match.call()
        call[[1L]] <- Matrix::qr
        call[[2L]] <- x
        return(eval(call, parent.frame()))
      }
      Matrix::qr(x, ...)
    },
    qrR = .amatrix_scoped_qr_helper(Matrix::qrR)$run,
    qr2rankMatrix = .amatrix_scoped_qr_helper(Matrix::qr2rankMatrix)$run,
    qr.R = function(qr, complete = FALSE, ...) {
      if (!...length()) {
        value <- .Call(am_qr_apply, NULL, qr, NULL, 0L, complete)
        if (!is.null(value)) return(value)
      }
      Matrix::qr.R(.amatrix_plain_input(qr), complete, ...)
    },
    qr.Q = function(qr, complete = FALSE, Dvec) {
      if (!missing(Dvec)) return(Matrix::qr.Q(.amatrix_plain_input(qr), complete, Dvec))
      value <- .Call(am_qr_apply, NULL, qr, NULL, 1L, complete)
      if (!is.null(value)) return(value)
      Matrix::qr.Q(.amatrix_plain_input(qr), complete)
    },
    qr.qy = .amatrix_matrix_qr_rhs(Matrix::qr.qy, 2L),
    qr.qty = .amatrix_matrix_qr_rhs(Matrix::qr.qty, 3L),
    qr.coef = .amatrix_matrix_qr_rhs(Matrix::qr.coef, 4L),
    qr.fitted = function(qr, y, k) {
      if (!missing(k))
        return(Matrix::qr.fitted(.amatrix_plain_input(qr), .amatrix_plain_input(y), k))
      value <- .Call(am_qr_apply, NULL, qr, y, 5L, FALSE)
      if (!is.null(value)) return(value)
      Matrix::qr.fitted(.amatrix_plain_input(qr), .amatrix_plain_input(y))
    },
    qr.resid = .amatrix_matrix_qr_rhs(Matrix::qr.resid, 6L),
    qr.solve = function(a, b, tol = 1e-7) {
      if (missing(b)) return(qr.solve(.amatrix_plain_input(a), tol = tol))
      if (missing(tol)) {
        value <- .Call(am_qr_apply, NULL, a, b, 7L, FALSE)
        if (!is.null(value)) return(value)
      }
      qr.solve(.amatrix_plain_input(a), .amatrix_plain_input(b), tol)
    },
    solve = function(a, b, ...) {
      if (!...length() && !missing(a)) {
        # Native dispatch forces a then b exactly once, including on errors.
        value <- .Call(am_matrix_solve, .amatrix_state, environment(), missing(b), route)
        if (is.null(value) && inherits(a, "adgeMatrix") &&
            (missing(b) || inherits(b, c("adgeMatrix", "dgeMatrix"))))
          value <- route
        if (is.list(value)) {
          value <- .amatrix_matrix_compute(route, a, if (!missing(b)) b, "solve")
        } else if (!is.null(value)) {
          .amatrix_execution_event("solve", "cpu", "cold", "strict")
        }
        if (!is.null(value)) return(value)
      }
      if (missing(b)) Matrix::solve(.amatrix_plain_input(a), ...)
      else Matrix::solve(.amatrix_plain_input(a), .amatrix_plain_input(b), ...)
    },
    `%*%` = function(x, y) {
      value <- .Call(am_matrix_product, .amatrix_state, x, y, 0L, route)
      if (is.null(value) && .amatrix_wrapped_product(x, y)) value <- route
      if (is.list(value)) value <- .amatrix_matrix_compute(route, x, y, "%*%")
      if (!is.null(value)) return(value)
      base::`%*%`(.amatrix_plain_input(x), .amatrix_plain_input(y))
    },
    crossprod = .amatrix_matrix_cross(Matrix::crossprod, 1L, route),
    tcrossprod = .amatrix_matrix_cross(Matrix::tcrossprod, 2L, route),
    rowSums = .amatrix_matrix_margin(Matrix::rowSums, 0L, route),
    colSums = .amatrix_matrix_margin(Matrix::colSums, 1L, route),
    rowMeans = .amatrix_matrix_margin(Matrix::rowMeans, 2L, route),
    colMeans = .amatrix_matrix_margin(Matrix::colMeans, 3L, route),
    `+` = function(e1, e2) {
      if (missing(e2)) return(+.amatrix_plain_input(e1))
      value <- .Call(am_matrix_arith, .amatrix_state, e1, e2, "+", route)
      if (is.list(value)) value <- .amatrix_matrix_compute(route, e1, e2, "+")
      if (!is.null(value)) return(value)
      if (is.object(e1)) e1 <- .amatrix_plain_input(e1)
      if (is.object(e2)) e2 <- .amatrix_plain_input(e2)
      empty <- .amatrix_empty_csc_sum(e1, e2)
      if (!is.null(empty)) return(empty)
      e1 + e2
    },
    `-` = function(e1, e2) {
      if (missing(e2)) return(-.amatrix_plain_input(e1))
      value <- .Call(am_matrix_arith, .amatrix_state, e1, e2, "-", route)
      if (is.list(value)) value <- .amatrix_matrix_compute(route, e1, e2, "-")
      if (!is.null(value)) return(value)
      if (is.object(e1)) e1 <- .amatrix_plain_input(e1)
      if (is.object(e2)) e2 <- .amatrix_plain_input(e2)
      empty <- .amatrix_empty_csc_sum(e1, e2)
      if (!is.null(empty)) return(empty)
      e1 - e2
    },
    `*` = function(e1, e2) {
      value <- .Call(am_matrix_arith, .amatrix_state, e1, e2, "*", route)
      if (is.list(value)) value <- .amatrix_matrix_compute(route, e1, e2, "*")
      if (!is.null(value)) return(value)
      if (is.object(e1)) e1 <- .amatrix_plain_input(e1)
      if (is.object(e2)) e2 <- .amatrix_plain_input(e2)
      e1 * e2
    },
    `/` = function(e1, e2) {
      value <- .Call(am_matrix_arith, .amatrix_state, e1, e2, "/", route)
      if (is.list(value)) value <- .amatrix_matrix_compute(route, e1, e2, "/")
      if (!is.null(value)) return(value)
      if (is.object(e1)) e1 <- .amatrix_plain_input(e1)
      if (is.object(e2)) e2 <- .amatrix_plain_input(e2)
      e1 / e2
    },
    `[` = .amatrix_matrix_bracket,
    as.matrix = function(x, ...) {
      if (!...length()) {
        value <- .Call(am_matrix_read, .amatrix_state, x)
        if (!is.null(value)) return(value)
      }
      Matrix::as.matrix(.amatrix_plain_factor(x), ...)
    }
  )
  # A factor created outside this scope can still be an amChol, amLU
  # or amQR. Bind only the functions available in this installation.
  metadata <- c("dim", "dimnames", "nrow", "ncol", "NROW", "NCOL",
                "length", "rownames", "colnames")
  consumers <- c("det", "determinant", "rcond", "norm", "rankMatrix", "nnzero",
                 "isDiagonal", "isSymmetric", "isTriangular", "as.array",
                 "is.na", "is.finite", "is.infinite", "is.nan", "anyNA")
  api <- getNamespaceExports("Matrix")
  for (name in c(metadata, consumers)) {
    generic <- if (name %in% api) getExportedValue("Matrix", name) else baseenv()[[name]]
    if (!is.function(generic)) next
    original[[name]] <- generic
    local[[name]] <- if (name %in% metadata) .amatrix_factor_metadata(generic, name) else
      .amatrix_factor_consumer(generic, name)
  }
  # Newer Matrix releases split expand into separate single- and
  # multi-component helpers. Consult the version loaded in this session.
  for (name in intersect(c("expand", "expand1", "expand2"), api)) {
    original[[name]] <- getExportedValue("Matrix", name)
    local[[name]] <- .amatrix_expand_helper(original[[name]])
  }
  list(original = original[names(local)], local = local,
       symbols = lapply(names(local), as.name), preferred = route$preferred, route = route)
}

# Only convert a retained factor. In particular, leave device-resident
# matrices alone when the requested operation already has an S4 method.
.amatrix_plain_factor <- function(x) {
  if (inherits(x, c("amChol", "amLU", "amQR"))) amatrix_materialize_host(x) else x
}

.amatrix_factor_consumer <- function(generic, name) {
  force(generic)
  if (name %in% c("isDiagonal", "isSymmetric", "isTriangular"))
    return(function(object, ...) generic(.amatrix_plain_factor(object), ...))
  function(x, ...) generic(.amatrix_plain_factor(x), ...)
}

.amatrix_factor_metadata <- function(generic, name) {
  force(generic)
  labels <- name == "dimnames"
  needs_length <- name %in% c("length", "NROW", "NCOL")
  function(x, ...) {
    if (inherits(x, "amChol")) {
      # The resident wrapper knows both axes, even before its first read.
      x <- if (!length(x@factor) && inherits(x@factor_obj, "aMatrix")) x@factor_obj else x@factor
      if (labels) return(dimnames(x) %||% list(NULL, NULL))
    } else if (inherits(x, "amLU")) {
      # Do not reconstruct an absent LU just to recover the dimensions.
      # Use the stored class even for unlabelled factors. Matrix 1.5
      # returns NULL for dimnames(denseLU) and reports length one.
      x <- if (is.null(x@lu)) x@A else .amatrix_lu_host(x)
    } else if (inherits(x, "amQR")) {
      # Matrix's sparseQR has axes. A dense qr is a list without dim,
      # even though dim.amDenseQR reports the source matrix dimensions.
      x <- if (identical(x$representation, "base_qr")) .amatrix_unwrap_qr(x) else
        if (needs_length) .amatrix_qr_host(x) else x$state$factor
    }
    generic(x, ...)
  }
}

# A wrapped input here has the same host dispatch as dgeMatrix. A custom
# method must run even when the device supports this shape and precision.
.amatrix_standard_chol <- function() {
  tables <- .amatrix_state$factor_methods
  f <- tables$chol$dgeMatrix
  if (is.null(f))
    f <- methods::selectMethod("chol", "dgeMatrix", fdef = Matrix::chol, doCache = TRUE)
  identical(environment(f), tables$namespace)
}

# Reuse the triangular storage produced by Matrix's own factorization.
# Custom coercions and unrecognized formats always go through as().
.amatrix_chol_cast <- function(ch, to, tables) {
  from <- class(ch)[1L]
  convert <- tables$coerce[[paste0(from, "#", to)]]
  if (!is.function(convert) || !identical(environment(convert), tables$namespace))
    return(methods::as(ch, to))
  out <- tables$templates[[to]]
  if ((from == "Cholesky" && to == "dtrMatrix") ||
      (from == "pCholesky" && to == "dtpMatrix")) {
    attr(out, "uplo") <- ch@uplo
  } else if (from == "dCHMsimpl" && to == "dtCMatrix" &&
             identical(ch@p, c(0L, cumsum(ch@nz))) &&
             length(ch@i) == length(ch@x) && ch@p[length(ch@p)] == length(ch@x)) {
    # A noncompact CHOLMOD factor can have gaps between columns.
    attr(out, "p") <- ch@p
    attr(out, "i") <- ch@i
  } else return(methods::as(ch, to))
  attr(out, "Dim") <- ch@Dim
  attr(out, "x") <- ch@x
  out
}

.amatrix_plain_chol <- function(x, method) {
  tables <- .amatrix_state$factor_methods
  if (!isTRUE(tables$modern)) return(method(x))
  cls <- class(x)[1L]
  if (cls == "dgeMatrix" || cls == "dgCMatrix") {
    sym <- Matrix::forceSymmetric(x, "U")
    fun <- tables$chol[[class(sym)[1L]]]
    ch <- if (class(sym)[1L] %in% c("dsyMatrix", "dsCMatrix") &&
              is.function(fun) && identical(environment(fun), tables$namespace))
      .amatrix_plain_chol(sym, fun) else Matrix::chol(sym)
    ch@Dimnames <- x@Dimnames
    return(ch)
  }
  ch <- switch(cls,
    dsyMatrix = .amatrix_chol_cast(Matrix::Cholesky(x, perm = FALSE, tol = -1),
                                    "dtrMatrix", tables),
    dspMatrix = .amatrix_chol_cast(Matrix::Cholesky(x), "dtpMatrix", tables),
    dsCMatrix = Matrix::t(.amatrix_chol_cast(
      Matrix::Cholesky(x, perm = FALSE, LDL = FALSE, super = FALSE), "dtCMatrix", tables)),
    return(method(x)))
  ch@Dimnames <- dimnames(x)
  if (cls != "dsCMatrix" && ch@uplo != "U") Matrix::t(ch) else ch
}

# Use the installed matrix Schur method for a general real input. A
# symmetric input has a diagonal Schur form, with eigenvectors as Q.
# Reuse checked class prototypes just as in .amatrix_plain_dge().
.amatrix_plain_schur <- function(x, method) {
  tables <- .amatrix_state$factor_methods
  if (!isTRUE(tables$modern)) return(method(x))
  cls <- class(x)[1L]
  if (cls != "dgeMatrix" && cls != "dsyMatrix") return(method(x))
  shape <- x@Dim
  if (!shape[1L] || shape[1L] != shape[2L]) return(method(x))
  empty <- list(NULL, NULL)
  if (cls == "dgeMatrix") {
    decompose <- tables$Schur$matrix
    # Reshaping a numeric subclass can dispatch its own dim<- method.
    # Leave that payload and any non-finite diagnostics to Matrix.
    a <- x@x
    # The real form normally calls triu(matrix). A replacement may
    # change the class, issue diagnostics or decline the conversion.
    trim <- tables$triu$matrix
    if (!is.function(trim) || !identical(environment(trim), tables$namespace) ||
        !is.function(decompose) || !identical(environment(decompose), tables$namespace) ||
        is.object(a) || !is.double(a) || !.Call(am_all_finite, a)) return(method(x))
    dim(a) <- shape
    dec <- decompose(a)
    values <- dec$EValues
    q <- dec$Q
    labels <- x@Dimnames
    if (is.complex(values)) {
      triangular <- .amatrix_plain_dge(as.double(dec$T), shape, empty)
    } else {
      triangular <- tables$templates$dtrMatrix
      attr(triangular, "Dim") <- shape
      attr(triangular, "x") <- as.double(dec$T)
    }
  } else {
    dec <- base::eigen(x, symmetric = TRUE)
    values <- as.double(dec$values)
    q <- dec$vectors
    labels <- dimnames(x)
    triangular <- tables$templates$ddiMatrix
    attr(triangular, "Dim") <- shape
    attr(triangular, "x") <- values
  }
  out <- tables$templates$Schur
  attr(out, "Dim") <- shape
  attr(out, "Dimnames") <- labels
  attr(out, "Q") <- .amatrix_plain_dge(as.double(q), shape, empty)
  attr(out, "T") <- triangular
  attr(out, "EValues") <- values
  out
}

# A non-finite pivot can crash DSPTRF before it reports a singularity.
# Check only the installed packed method. A user method may handle NAs.
.amatrix_checked_bk_input <- function(x) {
  # LAPACK reads the doubles even when the slot is a numeric subclass
  # with its own is.finite method. Scan without allocating a packed mask.
  if (isS4(x) && is(x, "dspMatrix") && is.double(x@x) && !.Call(am_all_finite, x@x)) {
    m <- methods::selectMethod("BunchKaufman", class(x)[1L],
                               fdef = Matrix::BunchKaufman, optional = TRUE)
    if (is.function(m) && identical(environment(m), .amatrix_state$factor_methods$namespace))
      stop("BunchKaufman cannot factor a packed matrix with non-finite entries", call. = FALSE)
  }
  x
}

.amatrix_factor_call <- function(generic, op) {
  force(generic)
  force(op)
  function(x, ...) {
    if (nargs() == 1L) {
      f <- .Call(am_matrix_factor, .amatrix_state, environment(), op)
      if (is.function(f)) return(f(x))
      if (!is.null(f)) return(f)
    }
    generic(.amatrix_plain_input(x), ...)
  }
}

.amatrix_expand_helper <- function(generic) {
  force(generic)
  function(x, ...) generic(.amatrix_plain_input(x), ...)
}

# Only the class-preserving scope requests ordinary results for a wrapper.
# Preserve subclasses and the generic's own argument matching for other inputs.
.amatrix_plain_input <- function(x) {
  if (inherits(x, c("adgeMatrix", "adgCMatrix", "aTransposeView", "amQR", "amChol", "amLU")))
    amatrix_materialize_host(x)
  else x
}

.amatrix_inherited_operator <- function(name, fn) {
  # An outer block's amatrix functions yield to the inner policy. Never
  # inspect or evaluate the contents of an arbitrary caller's closure.
  if (!is.function(fn)) return(FALSE)
  # The aTransposeView methods create package-local S4 generics. An
  # ordinary script sees base's closures for the same two functions.
  if ((name == "nrow" && identical(fn, nrow)) ||
      (name == "ncol" && identical(fn, ncol))) return(TRUE)
  for (template in as.list(.amatrix_state$matrix_scopes)) {
    if (identical(fn, template$local[[name]])) return(TRUE)
  }
  FALSE
}

.amatrix_matrix_qr_rhs <- function(generic, kind) {
  force(generic)
  force(kind)
  function(qr, y) {
    value <- .Call(am_qr_apply, NULL, qr, y, kind, FALSE)
    if (!is.null(value)) return(value)
    generic(.amatrix_plain_input(qr), .amatrix_plain_input(y))
  }
}

.amatrix_matrix_margin <- function(generic, kind, route) {
  force(kind)
  force(generic)
  force(route)
  function(x, na.rm = FALSE, ...) {
    if (nargs() == 1L) {
      value <- .Call(am_matrix_reduce, .amatrix_state, x, kind, NULL, route)
    } else if (!...length()) {
      # A live S4 method may never force na.rm. Pass the frame until
      # dispatch has selected an ordinary Matrix method.
      value <- .Call(am_matrix_reduce, .amatrix_state, x, kind, environment(), route)
    } else value <- NULL
    if (is.list(value)) {
      input <- .amatrix_matrix_input(x, route)
      on.exit(amatrix_release_resident(input))
      return(generic(input, na.rm = na.rm))
    }
    if (!is.null(value)) return(value)
    x <- .amatrix_plain_factor(x)
    if (missing(na.rm)) generic(x, ...) else generic(x, na.rm = na.rm, ...)
  }
}

.amatrix_matrix_cross <- function(generic, kind, route) {
  force(kind)
  force(generic)
  force(route)
  function(x, y = NULL, ...) {
    if (!...length()) {
      # Matrix dispatches separately on "NULL" and "missing". Inspect y
      # only after forcing the first operand, just as the generic does.
      if (!missing(y)) {
        force(x)
        if (is.null(y)) return(generic(.amatrix_plain_input(x), y))
      }
      value <- .Call(am_matrix_product, .amatrix_state, x, y, kind, route)
      if (is.null(value) && .amatrix_wrapped_product(x, y)) value <- route
      if (is.list(value))
        value <- .amatrix_matrix_compute(route, x, y, if (kind == 1L) "crossprod" else "tcrossprod")
      if (!is.null(value)) return(value)
    }
    if (missing(y)) generic(.amatrix_plain_input(x), ...)
    else generic(.amatrix_plain_input(x), .amatrix_plain_input(y), ...)
  }
}

# Keep the planner and existing device keys for dense results. In particular
# a single sparse operand needs Matrix's own symmetric sparse storage.
.amatrix_wrapped_product <- function(x, y) {
  if (is.null(y)) return(inherits(x, "adgeMatrix"))
  (inherits(x, c("adgeMatrix", "adgCMatrix")) &&
     inherits(y, c("adgeMatrix", "dgeMatrix"))) ||
    (inherits(y, "adgeMatrix") && inherits(x, c("dgeMatrix", "dgCMatrix")))
}

.amatrix_matrix_bracket <- function(x, ..., drop = TRUE) {
  if (isS4(x) && ...length() == 2L && missing(..1) && !missing(..2) &&
      (identical(class(x), .amatrix_dge_class) || inherits(x, "adgeMatrix"))) {
    value <- .Call(am_matrix_columns, .amatrix_state, x, ..2, drop, missing(drop))
    if (!is.null(value)) return(value)
  }
  if (is.object(x)) x <- .amatrix_plain_input(x)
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

# The MLX view holds its own reference to the evaluated array. For ordinary
# dense inputs the three registry keys need only live through this call.
# Consult the same policy, calibration and health checks as a wrapped product.
.amatrix_matrix_product_view <- function(x, y, a, b, op) {
  method <- if (op == "%*%") "matmul" else op
  choice <- .amatrix_backend_for(a, method, b)
  backend <- choice$backend
  if (!identical(choice$name, "mlx") ||
      !isTRUE(attr(backend$supports, "amatrix.mlx.managed_upload")) ||
      !is.function(backend$reusable_view) || !is.function(backend$resident_view) ||
      !.amatrix_backend_supports_resident_op(backend, method, a, b)) return(NULL)
  i <- if (op == "crossprod") 2L else 1L
  j <- if (op == "tcrossprod") 1L else 2L
  dims <- c(x@Dim[[i]], y@Dim[[j]])
  lhs <- .amatrix_next_resident_key("mlx")
  rhs <- .amatrix_next_resident_key("mlx")
  out <- .amatrix_next_resident_key("mlx")
  on.exit({
    try(backend$resident_drop(out), silent = TRUE)
    try(backend$resident_drop(rhs), silent = TRUE)
    try(backend$resident_drop(lhs), silent = TRUE)
  })
  data <- tryCatch({
    backend$resident_store(lhs, x)
    backend$resident_store(rhs, y)
    backend[[paste0(method, "_resident")]](lhs, rhs, out, defer = TRUE)
    backend$resident_view(out, dims)
  }, error = function(e) NULL)
  if (!is.double(data) || !is.null(dim(data)) || length(data) != prod(dims)) return(NULL)
  result <- .amatrix_plain_dge(data, dims, list(NULL, NULL))
  .amatrix_execution_event(method, choice$name, "resident", a@precision)
  .amatrix_with_product_dimnames(result, x, i, y, j)
}

.amatrix_matrix_compute <- function(route, x, y, op) {
  # Cold sparse accelerators require a dense right-hand side. The
  # wrapped sparse pair may densify or return general storage.
  if (.amatrix_plain_csc(x) && (is.null(y) || .amatrix_plain_csc(y))) return(NULL)
  # Fold an unread transpose into the operation before creating the
  # device inputs. This also preserves a previous MLX or Metal result.
  if (op %in% c("%*%", "crossprod", "tcrossprod") && identical(class(x), .amatrix_dge_class) &&
      (is.null(y) || identical(class(y), .amatrix_dge_class))) {
    source <- if (is.null(y) || op != "tcrossprod")
      .Call(am_matrix_transpose, .amatrix_state, x, TRUE)
    if (!is.null(source)) {
      x <- source
      op <- if (is.null(y)) {
        if (op == "crossprod") "tcrossprod" else "crossprod"
      } else if (op == "%*%") "crossprod" else "%*%"
    } else if (!is.null(y) && op != "crossprod") {
      source <- .Call(am_matrix_transpose, .amatrix_state, y, TRUE)
      if (!is.null(source)) {
        y <- source
        op <- if (op == "%*%") "tcrossprod" else "%*%"
      }
    }
  }
  if (isS4(x) && isS4(y)) {
    pair <- .amatrix_scope_inputs(list(x, y), route$policy, route$precision, route$preferred)
    a <- pair[[1L]]
    b <- pair[[2L]]
    if (identical(route$preferred, "mlx") && identical(route$precision, "fast") &&
        is.null(getOption("amatrix.defer_host")) &&
        op %in% c("%*%", "crossprod", "tcrossprod") &&
        identical(class(x), .amatrix_dge_class) && identical(class(y), .amatrix_dge_class)) {
      view <- .amatrix_matrix_product_view(x, y, a, b, op)
      if (!is.null(view)) return(view)
    }
  } else {
    a <- .amatrix_matrix_input(x, route)
    b <- .amatrix_matrix_input(y, route)
  }
  result <- NULL
  keep_view <- FALSE
  on.exit({
    .amatrix_release_resident(result, keep_view = keep_view)
    if (!inherits(y, c("adgeMatrix", "adgCMatrix"))) amatrix_release_resident(b)
    if (!inherits(x, c("adgeMatrix", "adgCMatrix"))) amatrix_release_resident(a)
  })
  if (op == "chol") {
    if (identical(.amatrix_backend_for(a, "chol")$name, "cpu"))
      return(Matrix::chol(.amatrix_plain_input(x)))
    result <- am_chol(a)
    host <- amatrix_materialize_host(result)
    return(.amatrix_chol_triangle(host@x, host@Dim, x@Dimnames))
  }
  result <- switch(op,
    solve = am_solve(a, b),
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
  if (is.null(y) && op != "solve") .Call(am_matrix_upper, .amatrix_state, host) else host
}
