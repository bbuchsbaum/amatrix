.amatrix_valid_policies   <- c("auto", "cpu", "gpu", "mlx", "metal", "arrayfire", "opencl")
.amatrix_valid_precisions <- c("strict", "fast")
.amatrix_valid_modes      <- c("exact", "balanced", "fast", "float32")

.amatrix_default_preferred_backend <- function(
  policy = amatrix_default_policy(),
  precision = amatrix_default_precision()
) {
  if (identical(policy, "gpu")) {
    if (identical(precision, "strict")) return("cpu")
    return(.amatrix_gpu_preference())
  }
  if (identical(policy, "auto") || is.null(policy) || !nzchar(policy)) {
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

.amatrix_gpu_order <- function() {
  standard <- .amatrix_auto_fast_backend_order()
  others <- setdiff(ls(.amatrix_state$backends), c("cpu", standard))
  if (!.amatrix_optional_backends_enabled()) return(others)
  specs <- .amatrix_optional_backend_specs()
  enabled <- vapply(specs[standard], .amatrix_optional_backend_enabled, logical(1))
  c(standard[enabled], others)
}

.amatrix_gpu_preference <- function() {
  for (name in .amatrix_gpu_order()) {
    backend <- .amatrix_state$backends[[name]]
    if (is.null(backend) && .amatrix_try_register_optional_backend(name))
      backend <- .amatrix_state$backends[[name]]
    if (.amatrix_fast_candidate(name, backend) && .amatrix_gpu_device(name, backend))
      return(name)
  }
  "cpu"
}

.amatrix_fast_candidate <- function(name, backend) {
  if (is.null(backend) || !.amatrix_backend_health_eligible(name)) return(FALSE)
  tryCatch({
    if (!isTRUE(backend$available())) return(FALSE)
    if (name %in% c("arrayfire", "opencl") && !.amatrix_gpu_device(name, backend)) return(FALSE)
    modes <- backend$precision_modes()
    identical(modes, "fast") || "fast" %in% modes
  }, error = function(e) FALSE)
}

.amatrix_default_fast_backend <- function() {
  # Enumerating every installed backend can initialize multiple drivers
  # just to construct one matrix. Discover them in order and stop as soon
  # as one is usable. Already registered custom backends remain candidates.
  first <- .Call(am_first_fast, .amatrix_state)
  if (!is.null(first)) return(first)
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
#' @return Character string, one of \code{"auto"}, \code{"cpu"}, \code{"gpu"},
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
#'   \code{"cpu"}, \code{"gpu"}, \code{"mlx"}, \code{"metal"}, \code{"arrayfire"},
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
#' @param policy Leave \code{NULL} to inherit the current policy. Choose
#'   \code{"auto"}, \code{"cpu"}, \code{"gpu"}, \code{"gpu-required"},
#'   \code{"mlx"}, \code{"metal"}, \code{"arrayfire"} or \code{"opencl"}.
#'   \code{"gpu"} prefers a confirmed GPU for eligible work and allows CPU
#'   fallback. \code{"gpu-required"} applies only to a block. It requires
#'   fast precision and a confirmed device on entry. Participating drivers
#'   can skip product size thresholds. The block must complete at least
#'   one confirmed GPU operation with no runtime fallback, including when
#'   \code{return()} or \code{break} leaves it early. Otherwise it stops with
#'   an error that lists the operations it traced. That error replaces a
#'   warning or message that a handler outside the block catches, unless
#'   the GPU work was already done. Planned CPU steps
#'   are allowed. See \code{\link{amatrix_trace}} for coverage. The check
#'   on exit does not undo side effects in the expression.
#' @param precision Optional temporary precision. Must be either
#'   \code{"strict"} or \code{"fast"}.
#' @param code Expression to evaluate under the temporary defaults.
#' @param wrap If \code{TRUE}, evaluate \code{code} in a local scope where
#'   \code{Matrix()}, \code{sparseMatrix()}, \code{rsparsematrix()}, \code{bandSparse()} and
#'   \code{bdiag()} automatically wrap general double dense and compressed-column
#'   results. Local product, margin summary and \code{as.matrix()} functions avoid repeated
#'   method lookup for these objects. Local \code{qrR()} and \code{qr2rankMatrix()}
#'   also accept wrapped QR factors. Other storage classes and explicitly qualified calls such as
#'   \code{Matrix::Matrix()} retain their Matrix behavior. Assignments in the
#'   block stay local. Return the objects you want to keep from the block.
#'   To use existing inputs, pass a character vector of variable names, for
#'   example \code{wrap = c("X", "Y")}. This also enables the local constructors.
#'   The block wraps each named numeric base matrix, \code{dgeMatrix} or
#'   \code{dgCMatrix} once. An explicitly strict scope takes local double
#'   snapshots of named fast inputs. Strict inputs stay strict in fast
#'   scopes. This cannot recover precision already lost. Other Matrix
#'   classes keep their original storage and methods.
#' @param keep_classes Use local operators on ordinary \code{dgeMatrix} and
#'   \code{dgCMatrix} inputs, preserving Matrix classes at intermediate steps.
#'   General products, cross-products, sums, means, arithmetic, transposes,
#'   diagonal and column extraction, dense solves, QR helpers and
#'   \code{as.matrix()} can use accelerated kernels. Dense solves cache
#'   factors privately and can leave the input's \code{factors} slot unchanged.
#'   For a previously wrapped matrix, unqualified \code{qr}, \code{lu},
#'   \code{chol}, \code{Cholesky}, \code{BunchKaufman} and \code{Schur}
#'   use the result classes of the installed Matrix version. Helpers such as
#'   \code{qr.R}, \code{solve} and \code{expand} can consume retained factors
#'   when the corresponding host method exists. Call
#'   \code{\link{amatrix_materialize_host}} to obtain the host factor explicitly.
#'   The block captures the current device preference and precision.
#'   Large eligible operations can use a GPU with \code{precision = "fast"}.
#'   An unread dense result can feed another product on MLX or Metal.
#'   MLX can also reuse this result for arithmetic and summaries.
#'   Reading the values, editing the data or changing dimensions ends this
#'   reuse. Set \code{options(amatrix.defer_host = FALSE)} for eager reads.
#'   The default \code{BunchKaufman} method on a packed symmetric matrix
#'   requires finite entries in this scope. Some LAPACK builds can crash on
#'   a non-finite pivot. A qualified \code{Matrix::BunchKaufman} call bypasses
#'   this check. Constructors and explicitly qualified functions retain their
#'   usual behavior. Use \code{wrap = FALSE} (the default).
#'   Assignments are local to the block. Functions defined elsewhere
#'   keep their own lexical scope.
#'
#' @details With \code{wrap} or \code{keep_classes}, \code{code} is evaluated
#'   as in \code{\link{with}}: \code{return()} ends the block and not the
#'   function that contains it, and \code{break} and \code{next} cannot refer to
#'   a loop outside the block.
#'
#'   Results are missing in the same positions as in \pkg{Matrix}, but a product
#'   of a transposed matrix can hold \code{NaN} where \pkg{Matrix} holds
#'   \code{NA}, or the reverse. R leaves this to the platform; see
#'   \code{\link{NA}}. Use \code{is.na()}, which is \code{TRUE} for both.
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
#' with_amatrix(keep_classes = TRUE, code = {
#'   x <- Matrix(X, sparse = FALSE)
#'   class(crossprod(x))
#' })
#'
#' @seealso \code{\link{adgeMatrix}},
#'   \code{\link{amatrix_set_default_policy}},
#'   \code{\link{amatrix_set_default_precision}}
#' @export
with_amatrix <- function(policy = NULL, precision = NULL, code, wrap = FALSE,
                         keep_classes = FALSE) {
  # If both switches are supplied, leave a computed keep_classes to the
  # R validators. An invalid wrap must fail before keep_classes is forced.
  # Pass policy and precision as expressions so precision can still depend
  # on the newly installed policy when the settings are not literals.
  if (!missing(code) && !identical(substitute(precision), "strict") &&
      !isTRUE(.amatrix_state$strict_scope)) {
    result <- if (nargs() == 2L) {
      .Call(am_short_scope, .amatrix_state, wrap, keep_classes,
            substitute(code), parent.frame())
    } else if (nargs() > 2L) {
      .Call(am_literal_scope, .amatrix_state, wrap,
            if (missing(wrap)) keep_classes else substitute(keep_classes),
            substitute(code), parent.frame(), substitute(policy), substitute(precision))
    }
    if (!is.null(result)) {
      if (result[[2L]]) return(result[[1L]])
      return(invisible(result[[1L]]))
    }
  }
  inputs <- NULL
  if (is.character(wrap)) {
    inputs <- if (is.null(attributes(wrap))) wrap else as.vector(wrap, mode = "character")
    wrap <- TRUE
  } else if (!is.logical(wrap) || length(wrap) != 1L || is.na(wrap)) {
    stop("wrap must be TRUE, FALSE or a character vector of input names", call. = FALSE)
  }
  if (!is.logical(keep_classes) || length(keep_classes) != 1L || is.na(keep_classes))
    stop("keep_classes must be TRUE or FALSE", call. = FALSE)
  if (keep_classes && wrap)
    stop("keep_classes requires wrap = FALSE", call. = FALSE)
  old_policy <- .amatrix_state$default_policy
  old_precision <- .amatrix_state$default_precision
  old_strict <- .amatrix_state$strict_scope

  # Restore the already validated values, even if code changed the defaults.
  on.exit({
    .amatrix_state$default_policy <- old_policy
    .amatrix_state$default_precision <- old_precision
    .amatrix_state$strict_scope <- old_strict
  }, add = TRUE)

  required <- identical(policy, "gpu-required")
  if (!is.null(policy)) amatrix_set_default_policy(if (required) "gpu" else policy)
  if (!is.null(precision)) amatrix_set_default_precision(precision)
  if (isTRUE(old_strict) || identical(precision, "strict")) {
    .amatrix_state$strict_scope <- TRUE
    .amatrix_state$default_precision <- "strict"
  }
  if (required) {
    if (!identical(amatrix_default_precision(), "fast"))
      stop("gpu-required: strict precision has no GPU implementation", call. = FALSE)
    if (identical(.amatrix_gpu_preference(), "cpu"))
      stop("gpu-required: no confirmed GPU available. Check amatrix_gpu_status()", call. = FALSE)
    execution <- .amatrix_execution_frame(required = TRUE)
    .amatrix_state$execution <- execution
    on.exit({
      .amatrix_state$execution <- execution$outer
      # Do not replace an error or interrupt from user code. A return() or
      # break that leaves the block early still has to pass the check.
      if (execution$leaving || !identical(returnValue(execution), execution))
        .amatrix_check_required(execution)
    }, add = TRUE, after = TRUE)
  }

  if (!wrap && !keep_classes)
    return(if (required) .amatrix_watch(execution, code) else force(code))

  # Cache only the package functions. Look up the caller's functions every
  # time, including in nested blocks and after another package is attached.
  bindings <- if (keep_classes) .amatrix_matrix_bindings() else .amatrix_state$scope_bindings
  if (is.null(bindings)) {
    bindings <- .amatrix_scope_bindings()
    .amatrix_state$scope_bindings <- bindings
  }
  caller <- parent.frame()
  # Explicit settings and automatic device selection have already been
  # resolved above. Use that exact template, without a second probe.
  if (is.null(inputs)) {
    result <- if (required)
      .amatrix_watch(execution, .Call(am_prepared_scope, .amatrix_state, bindings,
                                      substitute(code), caller))
    else .Call(am_prepared_scope, .amatrix_state, bindings, substitute(code), caller)
    if (!is.null(result)) {
      if (result[[2L]]) return(result[[1L]])
      return(invisible(result[[1L]]))
    }
  }
  scope <- bindings$local
  keys <- names(scope)
  masked <- !is.null(inputs) && .Call(am_scope_masked, inputs, keys)
  locals <- .Call(am_scope_lookup, caller, bindings$symbols,
                  if (!masked) bindings$original)
  if (!is.null(locals)) {
    if (is.logical(locals)) locals <- NULL
    if (masked) {
      if (is.null(locals)) locals <- integer(length(keys))
      locals[keys %in% inputs] <- 3L
    }
    original <- bindings$original
    if (!is.null(locals)) {
      scope <- scope[locals == 0L]
      original <- original[locals == 0L]
    }
    visible <- mget(names(scope), envir = caller, mode = "function",
                    ifnotfound = list(NULL), inherits = TRUE)
    if (!.Call(am_scope_matches, visible, original)) {
      for (name in names(visible)) {
        fn <- visible[[name]]
        # Constructors can be absent in a namespace-only call. The operators
        # and margin functions may resolve to base instead of Matrix.
        if (!identical(fn, original[[name]]) && !identical(fn, baseenv()[[name]]) &&
            !(keep_classes && .amatrix_inherited_operator(name, fn)))
          scope[[name]] <- NULL
      }
    }
  }
  if (!is.null(inputs))
    values <- .amatrix_named_inputs(inputs, caller)
  if (!is.null(locals)) {
    # Function lookup skips ordinary values. A data variable called t
    # must remain visible even when t(x) needs the block's transpose.
    fallback <- if (any(locals == 1L)) new.env(parent = caller, hash = FALSE) else caller
    env <- list2env(scope, parent = fallback, hash = FALSE)
    # Leave active bindings (2) in their original environment so that
    # successive uses of the same name still perform separate reads.
    for (i in which(locals == 1L | locals == 3L))
      .amatrix_delay_binding(keys[[i]], locals[[i]] == 3L, bindings, keep_classes, env, caller)
    if (!is.null(inputs)) env <- list2env(values, parent = env, hash = FALSE)
    return(if (required) .amatrix_watch(execution, eval(substitute(code), envir = env))
           else eval(substitute(code), envir = env))
  }
  if (!is.null(inputs)) scope <- c(scope, values)
  if (required)
    return(.amatrix_watch(execution, eval(substitute(code), envir = scope, enclos = caller)))
  eval(substitute(code), envir = scope, enclos = caller)
}

.amatrix_delay_binding <- function(key, input, bindings, keep_classes, env, caller) {
  # Capture the name before the loop advances. A named input occupies
  # the child frame, so look above its source for the function.
  force(key)
  where <- caller
  if (input) {
    while (!identical(where, emptyenv()) && !exists(key, envir = where, inherits = FALSE))
      where <- parent.env(where)
    if (!identical(where, emptyenv())) where <- parent.env(where)
  }
  resolve <- function(mode) {
    fn <- get0(key, envir = where, mode = mode, inherits = TRUE)
    if (is.function(fn) && (identical(fn, bindings$original[[key]]) ||
                            identical(fn, baseenv()[[key]]) ||
                            (keep_classes && .amatrix_inherited_operator(key, fn))))
      bindings$local[[key]]
    else fn
  }
  delayedAssign(key, resolve(if (input) "function" else "any"), assign.env = env)
  if (!input) {
    # Only reached for calls when the nearer promise yielded data. A
    # callable binding further up can itself be active, so read it afresh.
    makeActiveBinding(key, function(value) {
      if (!missing(value)) return(assign(key, value, envir = where, inherits = TRUE))
      resolve("function")
    }, parent.env(env))
  }
}

# Resolve all promises and active bindings once, before choosing a device.
# The grouped CPU path leaves already wrapped objects and their policy intact.
.amatrix_named_inputs <- function(inputs, caller) {
  values <- mget(inputs, envir = caller, inherits = TRUE)
  if (isTRUE(.amatrix_state$strict_scope)) {
    for (i in seq_along(values)) {
      x <- values[[i]]
      if (inherits(x, "aMatrix") && identical(x@precision, "fast")) {
        values[[i]] <- if (inherits(x, "adgCMatrix"))
          as_adgCMatrix(x, mode = "exact") else as_adgeMatrix(x, mode = "exact")
      }
    }
  }
  group <- .Call(am_scope_cpu, .amatrix_state, values)
  if (!is.null(group)) return(group)
  .amatrix_scope_inputs(values)
}

.amatrix_scope_inputs <- function(values,
                                  policy = .amatrix_state$default_policy,
                                  precision = .amatrix_state$default_precision,
                                  preferred = .amatrix_default_preferred_backend(policy, precision)) {
  # The default argument is a shared promise. Discover the device once,
  # and only when a named input actually needs a new wrapper.
  for (i in seq_along(values)) {
    x <- values[[i]]
    if (isS4(x)) {
      storage <- class(x)[[1L]]
      if (storage == "dgeMatrix" || storage == "dgCMatrix") {
        if (i == 1L && length(values) > 1L) {
          group <- .Call(am_scope_matrix, .amatrix_state, values, preferred, policy, precision,
                         .amatrix_state$auto_spmm[["nnz"]])
          if (!is.null(group)) return(group)
        }
        obj <- .Call(am_scope_matrix, .amatrix_state, x, preferred, policy, precision,
                     .amatrix_state$auto_spmm[["nnz"]])
        if (is.null(obj)) {
          make <- if (storage == "dgeMatrix") new_adgeMatrix else new_adgCMatrix
          obj <- make(x, preferred, policy, precision, automatic = TRUE)
        }
        values[[i]] <- obj
        next
      }
      # A concrete wrapper already has an identity and a dispatch policy.
      # Avoid walking its full S4 class hierarchy on every nested block.
      if (storage == "adgeMatrix" || storage == "adgCMatrix" || is(x, "Matrix")) next
    } else if (!is.object(x) && is.matrix(x) && (is.double(x) || is.integer(x))) {
      values[[i]] <- new_adgeMatrix(x, preferred, policy, precision, automatic = TRUE)
      next
    }
    stop(sprintf("wrap input '%s' must be a numeric matrix or Matrix object", names(values)[i]),
         call. = FALSE)
  }
  values
}

.amatrix_scope_bindings <- function() {
  constructors <- list(Matrix = Matrix::Matrix, sparseMatrix = Matrix::sparseMatrix,
                       rsparsematrix = Matrix::rsparsematrix, bandSparse = Matrix::bandSparse,
                       bdiag = Matrix::bdiag)
  local <- lapply(constructors, .amatrix_scoped_constructor)
  local$Matrix <- .amatrix_scoped_matrix
  ops <- .amatrix_scoped_ops()
  local <- c(local, lapply(ops, "[[", "run"))
  list(original = c(constructors, lapply(ops, "[[", "generic")),
       local = local, symbols = lapply(names(local), as.name))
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
  list(generic = generic, run = function(x, na.rm, ...) {
    if (nargs() == 1L) {
      value <- .Call(am_cpu_reduce, .amatrix_state, x, kind)
      if (!is.null(value)) return(value)
    } else if (!missing(na.rm) && !...length() && isS4(x)) {
      # Leave na.rm lazy for methods on unrelated S4 classes.
      cls <- class(x)[[1L]]
      if (cls == "adgeMatrix" || cls == "adgCMatrix") {
        value <- .Call(am_margin_options, .amatrix_state, x, kind, na.rm, 1L)
        if (!is.null(value)) return(value)
      }
    }
    if (missing(na.rm)) generic(x, ...) else generic(x, na.rm = na.rm, ...)
  })
}

.amatrix_scoped_cross <- function(generic, kind) {
  force(kind)
  list(generic = generic, run = function(x, y, ...) {
    if (nargs() == 1L) {
      value <- .Call(am_cpu_product, .amatrix_state, x, NULL, kind)
      if (!is.null(value)) return(value)
    } else if (!missing(y) && !...length()) {
      value <- .Call(am_cpu_product, .amatrix_state, x, y, kind)
      if (!is.null(value)) return(value)
    }
    if (missing(y)) generic(x, ...) else generic(x, y, ...)
  })
}

.amatrix_scoped_qr_helper <- function(generic) {
  list(generic = generic, run = function(qr, ...) {
    if (inherits(qr, "amQR")) qr <- .amatrix_qr_host(qr)
    generic(qr, ...)
  })
}

# Resolve the generics at block entry. An S4 method table serialized when
# amatrix was installed can be different from the one in this R session.
.amatrix_scoped_ops <- function() list(
  qrR = .amatrix_scoped_qr_helper(Matrix::qrR),
  qr2rankMatrix = .amatrix_scoped_qr_helper(Matrix::qr2rankMatrix),
  rowSums = .amatrix_scoped_margin(Matrix::rowSums, 0L),
  colSums = .amatrix_scoped_margin(Matrix::colSums, 1L),
  rowMeans = .amatrix_scoped_margin(Matrix::rowMeans, 2L),
  colMeans = .amatrix_scoped_margin(Matrix::colMeans, 3L),
  crossprod = .amatrix_scoped_cross(Matrix::crossprod, 1L),
  tcrossprod = .amatrix_scoped_cross(Matrix::tcrossprod, 2L),
  as.matrix = list(generic = Matrix::as.matrix, run = function(x, ...) {
    if (nargs() == 1L) {
      value <- .Call(am_cpu_read, .amatrix_state, x, NULL)
      if (!is.null(value)) return(value)
    }
    Matrix::as.matrix(x, ...)
  }),
  `%*%` = list(generic = base::`%*%`, run = function(x, y) {
    value <- .Call(am_cpu_product, .amatrix_state, x, y, 0L)
    if (!is.null(value)) return(value)
    base::`%*%`(x, y)
  })
)

.amatrix_backend_preference <- function(x, op = NULL,
                                        pinned_backend = .amatrix_live_resident_backend(x)) {
  if (identical(x@policy, "gpu") ||
      (identical(x@policy, "auto") && identical(amatrix_default_policy(), "gpu"))) {
    if (x@precision == "strict") return("cpu")
    order <- .amatrix_gpu_order()
    return(unique(c(intersect(c(pinned_backend, x@preferred_backend), order), order, "cpu")))
  }
  explicit_policy <- nzchar(x@policy) && !identical(x@policy, "auto")
  force_cpu <- explicit_policy && identical(x@policy, "cpu")
  preferred_candidates <- function(...) {
    candidates <- c(...)
    candidates <- candidates[!is.na(candidates) & nzchar(candidates) & !candidates %in% c("auto", "gpu")]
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
