.amatrix_valid_policies   <- c("auto", "cpu", "mlx", "metal", "arrayfire", "opencl")
.amatrix_valid_precisions <- c("strict", "fast")
.amatrix_valid_modes      <- c("exact", "balanced", "fast", "float32")

.amatrix_default_preferred_backend <- function(
  policy = amatrix_default_policy(),
  precision = amatrix_default_precision()
) {
  if (is.null(policy) || !nzchar(policy) || identical(policy, "auto")) {
    if (identical(precision, "fast")) {
      return(.amatrix_default_fast_backend())
    }

    return("cpu")
  }

  policy
}

.amatrix_auto_fast_backend_order <- function() {
  c("mlx", "metal", "arrayfire", "opencl")
}

.amatrix_fast_candidate <- function(name, backend) {
  if (is.null(backend) || !.amatrix_backend_health_eligible(name)) return(FALSE)
  tryCatch(isTRUE(backend$available()) && "fast" %in% backend$precision_modes(),
           error = function(e) FALSE)
}

.amatrix_default_fast_backend <- function() {
  # Enumerating every installed backend can initialize multiple drivers
  # just to construct one matrix. Discover them in order and stop as soon
  # as one is usable. Already registered custom backends remain candidates.
  registry <- .amatrix_state$backends
  order <- .amatrix_auto_fast_backend_order()
  for (backend_name in order) {
    backend <- registry[[backend_name]]
    if (is.null(backend) && .amatrix_try_register_optional_backend(backend_name))
      backend <- registry[[backend_name]]
    if (.amatrix_fast_candidate(backend_name, backend)) return(backend_name)
  }
  # Listing and sorting the registry can cost more than the device probe.
  # Only inspect additional registrations when no standard backend works.
  for (name in setdiff(ls(registry), c("cpu", order))) {
    if (.amatrix_fast_candidate(name, registry[[name]])) return(name)
  }

  "cpu"
}

# Resolve mode= + backend= into the (preferred_backend, policy, precision) triple
# used by the internal constructors.
#
# mode="exact"    — strict float64, CPU-pinned. No GPU, no silent downcast.
# mode="balanced" — DEPRECATED. Historical "strict float64, auto-route to GPU
#                   where numerically safe" mode. The float64 GPU routing was
#                   never implemented (routes to CPU just like "exact"), so
#                   the mode is a source of user-expectation mismatch. Track 5
#                   maps `balanced` -> `exact` with a one-time deprecation
#                   warning per session. See planning_docs/quality-tracking.md
#                   §8. The `balanced` string is still accepted by
#                   .amatrix_valid_modes for backward compatibility.
# mode="fast"     — fast (float32-oriented), auto routing. Full GPU throughput.
#
# backend= is an escape hatch that overrides the mode-derived preferred_backend.
# The legacy preferred_backend/policy/precision params still work and take
# precedence over mode-derived values when explicitly supplied.

.amatrix_balanced_deprecation_warned <- function() {
  isTRUE(.amatrix_state$balanced_deprecation_warned)
}

.amatrix_warn_balanced_deprecation_once <- function() {
  if (.amatrix_balanced_deprecation_warned()) return(invisible())
  .amatrix_state$balanced_deprecation_warned <- TRUE
  warning(
    "mode = \"balanced\" is deprecated and will be removed in a future ",
    "release. It currently behaves identically to mode = \"exact\" ",
    "(CPU-pinned, strict float64); the float64 GPU routing it implied ",
    "was never implemented. Use mode = \"exact\" for strict float64 ",
    "CPU semantics or mode = \"fast\" for GPU throughput.",
    call. = FALSE
  )
}

.amatrix_resolve_mode <- function(mode, backend, preferred_backend, policy, precision) {
  if (!is.null(mode)) {
    mode <- match.arg(mode, .amatrix_valid_modes)
    if (identical(mode, "float32")) {
      # Explicit spelling of what "fast" means: single-precision arithmetic
      # is permitted so that an accelerator can be used.
      mode <- "fast"
    }
    if (identical(mode, "balanced")) {
      .amatrix_warn_balanced_deprecation_once()
      mode <- "exact"
    }
    pol <- if (!is.null(policy)) policy else amatrix_default_policy()
    derived_precision <- switch(mode,
      exact    = "strict",
      fast     = "fast"
    )
    pb <- if (!is.null(preferred_backend)) preferred_backend else if (!is.null(backend)) {
      backend
    } else if (mode == "exact") "cpu" else .amatrix_default_preferred_backend(pol, "fast")
    pre <- if (!is.null(precision)) precision else derived_precision
    return(list(preferred_backend = pb, policy = pol, precision = pre))
  }
  # No mode: honour explicit args or fall back to package defaults.
  pol <- if (!is.null(policy)) policy else amatrix_default_policy()
  pre <- if (!is.null(precision)) precision else amatrix_default_precision()
  list(
    preferred_backend = if (!is.null(preferred_backend)) preferred_backend else if (!is.null(backend)) backend else .amatrix_default_preferred_backend(pol, pre),
    policy            = pol,
    precision         = pre
  )
}

#' Get the session-level default dispatch policy
#'
#' Returns the dispatch policy used when an \code{aMatrix} object does
#' not specify its own policy. The policy controls which backend is
#' preferred for operations on new matrices.
#'
#' @return Character string, one of \code{"auto"}, \code{"cpu"},
#'   \code{"mlx"}, \code{"metal"}, \code{"arrayfire"}, or
#'   \code{"opencl"}.
#'
#' @examples
#' amatrix_default_policy()
#'
#' @seealso \code{\link{amatrix_set_default_policy}},
#'   \code{\link{amatrix_default_precision}}
#' @export
amatrix_default_policy <- function() {
  .amatrix_state$default_policy
}

#' Set the session-level default dispatch policy
#'
#' Sets the dispatch policy applied to new \code{aMatrix} objects that
#' do not specify their own policy. The change affects all subsequent
#' matrix constructions in the current session.
#'
#' @param policy Character string. Must be one of \code{"auto"},
#'   \code{"cpu"}, \code{"mlx"}, \code{"metal"}, \code{"arrayfire"},
#'   or \code{"opencl"}.
#'
#' @return Invisibly, \code{policy}.
#'
#' @examples
#' old <- amatrix_default_policy()
#' amatrix_set_default_policy("auto")
#' amatrix_set_default_policy(old) # restore
#'
#' @seealso \code{\link{amatrix_default_policy}},
#'   \code{\link{amatrix_set_default_precision}}
#' @export
amatrix_set_default_policy <- function(policy) {
  if (!is.character(policy) || length(policy) != 1L || !(policy %in% .amatrix_valid_policies)) {
    stop(errorCondition(
      sprintf("policy must be one of: %s", paste(.amatrix_valid_policies, collapse = ", ")),
      class = "amatrix_bad_arg",
      call = NULL
    ))
  }
  .amatrix_state$default_policy <- policy
  invisible(policy)
}

#' Get the session-level default precision mode
#'
#' Returns the precision mode used when constructing new \code{aMatrix}
#' objects that do not specify their own precision.
#'
#' @return Character string, either \code{"strict"} (double precision)
#'   or \code{"fast"} (single/mixed precision).
#'
#' @examples
#' amatrix_default_precision()
#'
#' @seealso \code{\link{amatrix_set_default_precision}},
#'   \code{\link{amatrix_default_policy}}
#' @export
amatrix_default_precision <- function() {
  .amatrix_state$default_precision
}

.amatrix_backend_precision_modes_safe <- function(backend_name) {
  if (is.null(backend_name) ||
      !nzchar(backend_name) ||
      backend_name %in% c("auto", "cpu")) {
    return(NULL)
  }

  backend <- tryCatch(.amatrix_get_backend(backend_name), error = function(e) NULL)
  if (is.null(backend) || !is.function(backend$precision_modes)) {
    return(NULL)
  }

  modes <- tryCatch(unique(backend$precision_modes()), error = function(e) character())
  modes[modes %in% .amatrix_valid_precisions]
}

.amatrix_resolve_backend_precision <- function(backend_name, precision, precision_missing = FALSE) {
  if (!isTRUE(precision_missing)) {
    return(precision)
  }

  modes <- .amatrix_backend_precision_modes_safe(backend_name)
  if (is.null(modes) || length(modes) == 0L || precision %in% modes) {
    return(precision)
  }

  if ("fast" %in% modes) {
    return("fast")
  }

  modes[[1L]]
}

.amatrix_check_backend_precision <- function(backend_name, precision) {
  modes <- .amatrix_backend_precision_modes_safe(backend_name)
  if (is.null(modes) || length(modes) == 0L || precision %in% modes) {
    return(invisible(TRUE))
  }

  stop(sprintf(
    "backend '%s' does not support precision '%s' (supports: %s)",
    backend_name,
    precision,
    paste(modes, collapse = ", ")
  ), call. = FALSE)
}

#' Set the session-level default precision mode
#'
#' Sets the precision mode applied to new \code{aMatrix} objects that
#' do not specify their own precision. Use \code{"strict"} for
#' reproducible double-precision results and \code{"fast"} for maximum
#' GPU throughput with single/mixed precision.
#'
#' @param precision Character string. Must be one of \code{"strict"}
#'   or \code{"fast"}.
#'
#' @return Invisibly, \code{precision}.
#'
#' @examples
#' old <- amatrix_default_precision()
#' amatrix_set_default_precision("strict")
#' amatrix_set_default_precision(old) # restore
#'
#' @seealso \code{\link{amatrix_default_precision}},
#'   \code{\link{amatrix_set_default_policy}}
#' @export
amatrix_set_default_precision <- function(precision) {
  if (!is.character(precision) || length(precision) != 1L ||
      !(precision %in% .amatrix_valid_precisions)) {
    stop(errorCondition(
      sprintf("precision must be one of: %s", paste(.amatrix_valid_precisions, collapse = ", ")),
      class = "amatrix_bad_arg",
      call = NULL
    ))
  }
  .amatrix_state$default_precision <- precision
  invisible(precision)
}

#' Evaluate code with temporary amatrix defaults
#'
#' Temporarily overrides the session-default dispatch policy and/or
#' precision mode for the duration of \code{code}, then restores the
#' previous values on exit, even when \code{code} errors.
#'
#' @param policy Optional temporary policy. Must be one of
#'   \code{"auto"}, \code{"cpu"}, \code{"mlx"}, \code{"metal"},
#'   or \code{"arrayfire"}.
#' @param precision Optional temporary precision. Must be either
#'   \code{"strict"} or \code{"fast"}.
#' @param code Expression to evaluate under the temporary defaults.
#' @param wrap If \code{TRUE}, evaluate \code{code} in a local scope where
#'   \code{Matrix()}, \code{sparseMatrix()}, \code{rsparsematrix()}, \code{bandSparse()} and
#'   \code{bdiag()} automatically wrap general double dense and compressed-column
#'   results. Local product and margin summary functions avoid repeated
#'   method lookup for these objects. Other storage classes and explicitly qualified calls such as
#'   \code{Matrix::Matrix()} retain their Matrix behavior. Assignments in the
#'   block stay local. Return the objects you want to keep from the block.
#'   To use existing inputs, pass a character vector of variable names, for
#'   example \code{wrap = c("X", "Y")}. This also enables the local constructors.
#'   The block wraps each named numeric base matrix, \code{dgeMatrix} or
#'   \code{dgCMatrix} once. Already wrapped objects keep their policy and
#'   precision. Other Matrix classes keep their original storage and methods.
#'
#' @return The result of evaluating \code{code}.
#'
#' @examples
#' with_amatrix(policy = "auto", precision = "fast", {
#'   adgeMatrix(matrix(1:4, nrow = 2))
#' })
#' product <- with_amatrix(precision = "fast", wrap = TRUE, code = {
#'   x <- Matrix(matrix(1:6, 3), sparse = FALSE)
#'   crossprod(x)
#' })
#' X <- matrix(1:6, 3)
#' Y <- matrix(1:4, 2)
#' with_amatrix(wrap = c("X", "Y"), code = as.matrix(X %*% Y))
#'
#' @seealso \code{\link{adgeMatrix}},
#'   \code{\link{amatrix_set_default_policy}},
#'   \code{\link{amatrix_set_default_precision}}
#' @export
with_amatrix <- function(policy = NULL, precision = NULL, code, wrap = FALSE) {
  inputs <- NULL
  if (is.character(wrap)) {
    if (!length(wrap) || anyNA(wrap) || any(!nzchar(wrap)) || anyDuplicated(wrap)) {
      stop("wrap needs distinct, nonempty input names", call. = FALSE)
    }
    inputs <- unname(wrap)
    wrap <- TRUE
  } else if (!is.logical(wrap) || length(wrap) != 1L || is.na(wrap)) {
    stop("wrap must be TRUE, FALSE or a character vector of input names", call. = FALSE)
  }
  old_policy <- .amatrix_state$default_policy
  old_precision <- .amatrix_state$default_precision

  # Restore the already validated values, even if code changed the defaults.
  on.exit({
    .amatrix_state$default_policy <- old_policy
    .amatrix_state$default_precision <- old_precision
  }, add = TRUE)

  if (!is.null(policy)) {
    amatrix_set_default_policy(policy)
  }
  if (!is.null(precision)) {
    amatrix_set_default_precision(precision)
  }

  if (!wrap) return(force(code))

  # Cache only the package functions. Look up the caller's functions every
  # time, including in nested blocks and after another package is attached.
  bindings <- .amatrix_state$scope_bindings
  if (is.null(bindings)) {
    bindings <- .amatrix_scope_bindings()
    .amatrix_state$scope_bindings <- bindings
  }
  caller <- parent.frame()
  scope <- bindings$local
  visible <- mget(names(scope), envir = caller, mode = "function",
                  ifnotfound = list(NULL), inherits = TRUE)
  if (!identical(visible, bindings$original)) {
    for (name in names(visible)) {
      fn <- visible[[name]]
      # Constructors can be absent in a namespace-only call. The operators
      # and margin functions may resolve to base instead of Matrix.
      if (!identical(fn, bindings$original[[name]]) && !identical(fn, baseenv()[[name]]))
        scope[[name]] <- NULL
    }
  }
  if (!is.null(inputs)) {
    # Resolve the requested bindings once in the caller. The extra level
    # lets a matrix named e.g. rowSums coexist with the scoped function.
    values <- mget(inputs, envir = caller, inherits = TRUE)
    caller <- list2env(scope, parent = caller)
    for (name in inputs) values[[name]] <- .amatrix_scope_input(values[[name]], name)
    scope <- values
  }
  eval(substitute(code), envir = scope, enclos = caller)
}

.amatrix_scope_input <- function(x, name) {
  if (is.matrix(x) && !is.object(x) && (is.double(x) || is.integer(x))) {
    return(new_adgeMatrix(x))
  }
  if (is(x, "Matrix")) return(.amatrix_wrap_general(x))
  stop(sprintf("wrap input '%s' must be a numeric matrix or Matrix object", name), call. = FALSE)
}

.amatrix_scope_bindings <- function() {
  constructors <- list(Matrix = Matrix::Matrix, sparseMatrix = Matrix::sparseMatrix,
                       rsparsematrix = Matrix::rsparsematrix, bandSparse = Matrix::bandSparse,
                       bdiag = Matrix::bdiag)
  local <- lapply(constructors, .amatrix_scoped_constructor)
  local$Matrix <- .amatrix_scoped_matrix
  ops <- .amatrix_scoped_ops()
  list(original = c(constructors, lapply(ops, "[[", "generic")),
       local = c(local, lapply(ops, "[[", "run")))
}

.amatrix_wrap_general <- function(value) {
  # Preserve specialized symmetric, triangular, diagonal, logical and
  # pattern classes chosen by the installed Matrix version.
  switch(class(value)[[1L]],
         dgeMatrix = new_adgeMatrix(value),
         dgCMatrix = new_adgCMatrix(value),
         value)
}

.amatrix_scoped_constructor <- function(make) {
  force(make)
  function(...) .amatrix_wrap_general(make(...))
}

.amatrix_scoped_matrix <- function(data = NA, ..., sparse = NULL) {
  # Plain rectangular numeric matrices cannot have specialized square
  # storage. For a square input require entries on both sides of the
  # diagonal and use the same symmetry test as Matrix, including tolerance.
  if (!...length() && !is.object(data) && is.matrix(data) &&
      (is.double(data) || is.integer(data)) && length(data) > 1L &&
      (identical(sparse, FALSE) ||
       (is.null(sparse) && 2 * Matrix::nnzero(data, na.counted = TRUE) > length(data)))) {
    n <- nrow(data)
    if (n != ncol(data) ||
        (isTRUE(data[2L] != 0) && isTRUE(data[n + 1L] != 0) && !base::isSymmetric(data))) {
      return(new_adgeMatrix(data))
    }
  }
  # Forward positional arguments unchanged, including a positional sparse.
  value <- if (missing(sparse)) Matrix::Matrix(data, ...) else Matrix::Matrix(data, ..., sparse = sparse)
  .amatrix_wrap_general(value)
}

# These shortcuts use exactly the same policy, validity, and residency
# checks as the S4 methods. A miss runs the original generic, preserving
# dispatch for subclasses, extra arguments and device-backed objects.
.amatrix_scoped_margin <- function(generic, kind) {
  force(kind)
  list(generic = generic, run = function(x, ...) {
    if (nargs() == 1L) {
      value <- .Call(am_cpu_reduce, .amatrix_state, x, kind)
      if (!is.null(value)) return(value)
    }
    generic(x, ...)
  })
}

.amatrix_scoped_cross <- function(generic, kind) {
  force(kind)
  list(generic = generic, run = function(x, ...) {
    if (nargs() == 1L) {
      value <- .Call(am_cpu_product, .amatrix_state, x, NULL, kind)
      if (!is.null(value)) return(value)
    }
    generic(x, ...)
  })
}

# Resolve the generics at block entry. An S4 method table serialized when
# amatrix was installed can be different from the one in this R session.
.amatrix_scoped_ops <- function() list(
  rowSums = .amatrix_scoped_margin(Matrix::rowSums, 0L),
  colSums = .amatrix_scoped_margin(Matrix::colSums, 1L),
  rowMeans = .amatrix_scoped_margin(Matrix::rowMeans, 2L),
  colMeans = .amatrix_scoped_margin(Matrix::colMeans, 3L),
  crossprod = .amatrix_scoped_cross(Matrix::crossprod, 1L),
  tcrossprod = .amatrix_scoped_cross(Matrix::tcrossprod, 2L),
  `%*%` = list(generic = base::`%*%`, run = function(x, y) {
    value <- .Call(am_cpu_product, .amatrix_state, x, y, 0L)
    if (!is.null(value)) return(value)
    base::`%*%`(x, y)
  })
)

.amatrix_backend_preference <- function(x, op = NULL) {
  pinned_backend <- .amatrix_live_resident_backend(x)
  explicit_policy <- nzchar(x@policy) && !identical(x@policy, "auto")
  force_cpu <- explicit_policy && identical(x@policy, "cpu")
  preferred_candidates <- function(...) {
    candidates <- c(...)
    candidates <- candidates[!is.na(candidates) & nzchar(candidates) & candidates != "auto"]
    unique(candidates)
  }

  if (!is.null(pinned_backend)) {
    pinned_available <- tryCatch(
      isTRUE(.amatrix_get_backend(pinned_backend)$available()),
      error = function(e) FALSE
    )

    if (isTRUE(pinned_available)) {
      return(preferred_candidates(
        pinned_backend,
        "cpu"
      ))
    }

    return(preferred_candidates(
      pinned_backend,
      if (force_cpu) "cpu" else x@preferred_backend,
      if (explicit_policy && !force_cpu) x@policy else NULL,
      if (force_cpu) x@preferred_backend else NULL,
      amatrix_default_policy(),
      "cpu"
    ))
  }

  preferred_candidates(
    if (force_cpu) "cpu" else x@preferred_backend,
    if (explicit_policy && !force_cpu) x@policy else NULL,
    if (force_cpu) x@preferred_backend else NULL,
    amatrix_default_policy(),
    "cpu"
  )
}
