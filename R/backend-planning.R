.amatrix_backend_health_eligible <- function(name) {
  # A missing record means unprobed. This predicate needs neither the
  # reporting defaults nor a new health registry just to read that state.
  !identical(.amatrix_state$backend_health[[name]]$status, "unhealthy")
}

#' Collect full dispatch information for an aMatrix object
#'
#' Returns a snapshot of the dispatch state for an \code{aMatrix},
#' including residency, preferred backend, policy, precision, and the
#' per-operation dispatch matrix for a set of operations.
#'
#' @param x An \code{aMatrix} object.
#' @param ops Character vector of operation names to include in the
#'   dispatch matrix. Default covers the six core operations.
#' @param y_map Named list mapping operation names to right-hand-side
#'   objects used when planning binary operations such as
#'   \code{"matmul"}.
#'
#' @return A named list with elements:
#'   \describe{
#'     \item{object_id}{Character. Internal object identifier.}
#'     \item{preferred_backend}{Character. Preferred backend slot value.}
#'     \item{pinned_backend}{Character or \code{NULL}. Backend to which
#'       the object is currently GPU-resident.}
#'     \item{policy}{Character. Dispatch policy slot value.}
#'     \item{precision}{Character. Precision mode (\code{"strict"} or
#'       \code{"fast"}).}
#'     \item{residency}{data.frame. Output of
#'       \code{\link{amatrix_residency_info}}.}
#'     \item{plans}{data.frame. Output of
#'       \code{\link{amatrix_backend_matrix}}.}
#'   }
#'
#' @examples
#' x <- adgeMatrix(matrix(rnorm(12), 3, 4))
#' info <- amatrix_execution_info(x, ops = c("matmul", "crossprod"))
#' names(info)
#'
#' @seealso \code{\link{amatrix_backend_plan}},
#'   \code{\link{amatrix_backend_matrix}},
#'   \code{\link{amatrix_explain}}
#' @export
amatrix_execution_info <- function(
  x,
  ops = c("matmul", "crossprod", "tcrossprod", "ewise", "rowSums", "colSums"),
  y_map = list()
) {
  stopifnot(inherits(x, "aMatrix"))

  residency <- amatrix_residency_info(x)
  plans <- amatrix_backend_matrix(x, ops = ops, y_map = y_map)

  list(
    object_id = x@object_id,
    preferred_backend = x@preferred_backend,
    pinned_backend = .amatrix_live_resident_backend(x),
    policy = x@policy,
    precision = x@precision,
    residency = residency,
    plans = plans
  )
}

.amatrix_cpu_first <- function(x) {
  inherits(x, "aMatrix") &&
    (identical(x@policy, "cpu") || identical(x@preferred_backend, "cpu")) &&
    !is.null(.amatrix_state$builtin_cpu) &&
    identical(.amatrix_state$builtin_cpu, .amatrix_state$backends$cpu) &&
    .amatrix_backend_health_eligible("cpu")
}

# MLX accelerates dense products, while Metal has a native sparse kernel.
# Delay discovery of the latter until both the shape and the opt-in match.
.amatrix_auto_metal_spmm <- function(x, y, op, reverse) {
  limits <- .amatrix_state$auto_spmm
  # For a dense left operand the result or both operands may need an
  # additional device transpose. Only a wider block pays for that work.
  min_width <- if (reverse && length(limits) >= 3L) limits[["right_width"]] else limits[["width"]]
  if (is.null(limits) || !inherits(x, "adgCMatrix") ||
      !isTRUE(x@finalizer_env$auto_spmm) || length(x@x) < limits[["nnz"]] ||
      !identical(x@preferred_backend, "mlx") || !identical(x@policy, "auto") ||
      !identical(x@precision, "fast") || !identical(amatrix_default_policy(), "auto") ||
      !(inherits(y, "dgeMatrix") || inherits(y, "aTransposeView") ||
        (is.matrix(y) && is.numeric(y))) ||
      .amatrix_rhs_width(y, op) < min_width ||
      (if (op == "tcrossprod") ncol(y) else nrow(y)) !=
        (if (op == "crossprod") nrow(x) else ncol(x)) ||
      !is.null(getOption("amatrix.mlx.spmm_min_nnz")) ||
      !.amatrix_optional_backends_enabled() || isTRUE(getOption("amatrix.disable_metal")) ||
      identical(Sys.getenv("AMATRIX_METAL_PROBE_GPU"), "0")) return(FALSE)

  if (inherits(y, "aTransposeView")) y <- y@source
  if (inherits(y, "aMatrix")) {
    resident <- .amatrix_live_resident_backend(y)
    if (!is.null(resident) && !identical(resident, "metal")) return(FALSE)
  }
  backend <- tryCatch(.amatrix_get_backend("metal"), error = function(e) NULL)
  if (is.null(backend) || !.amatrix_backend_health_eligible("metal")) return(FALSE)
  if (.amatrix_backend_available_safe(backend)) return(TRUE)
  if (!isNamespaceLoaded("amatrix.metal")) return(FALSE)
  .amatrix_contained_gpu_probe("metal", list(
    package = "amatrix.metal", probe_env = "AMATRIX_METAL_PROBE_GPU",
    available_bridge = "amatrix_metal_native_available_bridge", native_probe = TRUE
  ))
}

.amatrix_backend_for <- function(x, op, y = NULL, traced = FALSE) {
  if (!traced && !is.null(.amatrix_state$execution)) {
    choice <- .amatrix_backend_for(x, op, y, traced = TRUE)
    frame <- .amatrix_state$execution
    frame$why <- if (identical(choice$name, "cpu"))
      list(op = op, reason = .amatrix_cpu_reason(x, y))
    return(choice)
  }
  if (isTRUE(.amatrix_state$strict_scope) ||
      (inherits(y, "aMatrix") && y@precision == "strict" && x@precision == "fast"))
    return(list(name = "cpu", backend = .amatrix_get_backend("cpu")))
  if (identical(x@policy, "gpu") || identical(.amatrix_state$default_policy, "gpu"))
    return(.amatrix_plan(x, op, y, report = FALSE))
  resident_backend <- .amatrix_live_resident_backend(x)
  if (!is.null(resident_backend)) {
    if (op %in% c("rowSums", "colSums") && .Call(am_cached_margin, .amatrix_state, x))
      return(list(name = "cpu", backend = .amatrix_state$builtin_cpu))
    backend <- tryCatch(.amatrix_get_backend(resident_backend), error = function(e) NULL)
    if (!is.null(backend) &&
        isTRUE(.amatrix_backend_health_eligible(resident_backend)) &&
        .amatrix_backend_available_safe(backend) &&
        x@precision %in% unique(backend$precision_modes()) &&
        .amatrix_backend_supports_resident_op(backend, op, x = x, y = y)) {
      return(list(name = resident_backend, backend = backend))
    }
  }

  # The built-in CPU accepts every operation and precision and has no
  # calibration threshold. When first in line it wins without constructing
  # diagnostic records or probing lower-priority optional backends.
  if (is.null(resident_backend) && .amatrix_cpu_first(x)) {
    return(list(name = "cpu", backend = .amatrix_state$builtin_cpu))
  }

  .amatrix_plan(x, op, y, report = FALSE, pinned_backend = resident_backend)
}

#' Compute the dispatch plan for a single operation
#'
#' Evaluates each candidate backend in preference order and returns a
#' structured plan describing which backend was chosen and why each
#' candidate was accepted or rejected. The plan respects GPU residency,
#' precision compatibility, and calibration thresholds.
#'
#' @param x An \code{aMatrix} object. For matrix multiplication and binary
#'   cross-products one operand may be an ordinary numeric matrix,
#'   \code{dgeMatrix} or \code{dgCMatrix}.
#' @param op Character string naming the operation, e.g.
#'   \code{"matmul"}, \code{"crossprod"}, \code{"svd"}.
#' @param y Right-hand-side matrix or \code{NULL}. Used for
#'   binary operations such as \code{"matmul"} to check compatibility
#'   and calibration workload.
#'
#' @return A named list with elements:
#'   \describe{
#'     \item{op}{Character. The requested operation.}
#'     \item{pinned_backend}{Character or \code{NULL}. Backend to which
#'       \code{x} is currently GPU-resident.}
#'     \item{preferred}{Character vector. Backends evaluated in order.}
#'     \item{requested_precision}{Character. Precision mode of \code{x}.}
#'     \item{chosen}{Character. Name of the chosen backend.}
#'     \item{chosen_path}{Character. Either \code{"resident"} or
#'       \code{"cold"}.}
#'     \item{candidates}{List of per-candidate evaluation records, each
#'       a named list with logical flags for \code{registered},
#'       \code{available}, \code{precision_compatible},
#'       \code{supported_cold}, \code{supported_resident},
#'       \code{calibration_ok}, \code{supported}, and \code{chosen}.}
#'   }
#'
#' @examples
#' m <- adgeMatrix(matrix(1:6, 2, 3))
#' amatrix_backend_plan(m, "matmul")
#'
#' @seealso \code{\link{amatrix_backend_matrix}},
#'   \code{\link{amatrix_explain}},
#'   \code{\link{amatrix_execution_info}}
#' @export
amatrix_backend_plan <- function(x, op, y = NULL) {
  .amatrix_plan(x, op, y, report = TRUE)
}

# Dispatch and the public explanation share the eligibility checks. During
# execution stop at the first match, without probing lower-priority drivers
# or building per-driver diagnostic records.
.amatrix_plan <- function(x, op, y, report,
                          pinned_backend = .amatrix_live_resident_backend(x)) {
  requested <- op
  # Match the mixed S4 methods before determining orientation. Only a
  # wrapped operand carries a policy and an identity in the registry.
  if (!is.null(y) && op %in% c("matmul", "crossprod", "tcrossprod")) {
    if (!inherits(x, "aMatrix") && inherits(y, c("adgeMatrix", "adgCMatrix")) &&
        (inherits(x, c("dgeMatrix", "dgCMatrix")) || (is.matrix(x) && is.numeric(x)))) {
      x <- .amatrix_wrap_for_rhs(x, y, "row")
      pinned_backend <- .amatrix_live_resident_backend(x)
    } else if (inherits(x, "adgeMatrix") && .amatrix_plain_csc(y)) {
      y <- .amatrix_wrap_for_rhs(y, x, "row")
    }
  }
  reverse <- inherits(y, "adgCMatrix") && inherits(x, "adgeMatrix") &&
    isTRUE(y@finalizer_env$auto_spmm) && op %in% c("matmul", "crossprod", "tcrossprod") &&
    identical(x@precision, y@precision) && identical(x@policy, y@policy) &&
    identical(x@preferred_backend, y@preferred_backend)
  if (reverse) {
    # Inspect the same sparse operand and dimensions as the lowered
    # product. (D S)' = S' D', (D' S)' = S' D and (D S')' = S D'.
    dense <- x
    x <- y
    pinned_backend <- .amatrix_live_resident_backend(x)
    y <- if (op == "matmul") t(dense) else dense
    if (op == "matmul") op <- "crossprod"
  }
  strict <- isTRUE(.amatrix_state$strict_scope) ||
    (inherits(y, "aMatrix") && y@precision == "strict" && x@precision == "fast")
  require_gpu <- isTRUE(.amatrix_state$execution$enforce)
  gpu_policy <- identical(x@policy, "gpu") ||
    (identical(x@policy, "auto") && identical(.amatrix_state$default_policy, "gpu"))
  preferred <- if (strict) "cpu" else
    .amatrix_backend_preference(x, op = op, pinned_backend = pinned_backend)
  if (!strict && is.null(pinned_backend) && op %in% c("matmul", "crossprod", "tcrossprod") &&
      .amatrix_auto_metal_spmm(x, y, op, reverse)) {
    preferred <- unique(c(setdiff(preferred, "cpu"), "metal", "cpu"))
  }
  sparse_pair <- inherits(x, "adgCMatrix") && inherits(y, "sparseMatrix") &&
    op %in% c("matmul", "crossprod", "tcrossprod")
  if (report) candidates <- vector("list", length(preferred))
  found <- FALSE

  for (idx in seq_along(preferred)) {
    candidate_name <- preferred[[idx]]
    backend <- .amatrix_state$backends[[candidate_name]]
    if (is.null(backend)) {
      backend <- tryCatch(.amatrix_get_backend(candidate_name), error = function(e) NULL)
    }
    registered <- !is.null(backend)
    eligible <- calibration_ok <- TRUE
    available <- compatible <- active <- cold <- resident <- supported <- cached <- FALSE
    if (report) {
      capabilities <- features <- modes <- character()
      health <- NULL
    }
    if (registered) {
      if (report) {
        health <- .amatrix_backend_health_get(candidate_name)
        capabilities <- unique(backend$capabilities())
      }
      if (report || sparse_pair) features <- unique(backend$features())
      modes <- backend$precision_modes()
      eligible <- .amatrix_backend_health_eligible(candidate_name)
      available <- .amatrix_backend_available_safe(backend)
      if (available && gpu_policy && candidate_name != "cpu")
        eligible <- eligible && .amatrix_gpu_device(candidate_name, backend)
      compatible <- x@precision %in% modes
      if (available && compatible && eligible) {
        # SpMM denotes sparse-by-dense multiplication. Keep sparse pairs
        # on the compressed CPU path when that is the driver's interface.
        dense_rhs_only <- sparse_pair && candidate_name != "cpu" &&
          "sparse_spmm" %in% features
        ignore_size <- require_gpu && candidate_name != "cpu"
        cold <- !dense_rhs_only && if (ignore_size && "ignore_size" %in% names(formals(backend$supports)))
          isTRUE(backend$supports(op = op, x = x, y = y, ignore_size = TRUE))
        else isTRUE(backend$supports(op = op, x = x, y = y))
        active <- identical(pinned_backend, candidate_name)
        resident <- active && .amatrix_backend_supports_resident_op(backend, op, x = x, y = y)
        # A resident handle has paid for the upload, but a current host
        # copy can still save a kernel launch and synchronous vector read.
        cached <- active && op %in% c("rowSums", "colSums") &&
          .Call(am_cached_margin, .amatrix_state, x)
        calibration_ok <- ignore_size || (!cached && (resident || .amatrix_calibration_ok(x, op, candidate_name, y = y)))
        supported <- isTRUE((cold || resident) && calibration_ok)
      }
    }
    if (!report) {
      if (supported) return(list(name = candidate_name, backend = backend))
      next
    }
    candidates[[idx]] <- list(
      name = candidate_name,
      registered = registered,
      capabilities = capabilities,
      features = features,
      precision_modes = unique(modes),
      health = health$status %||% "unprobed",
      health_reason = health$reason %||% NA_character_,
      health_eligible = eligible,
      available = available,
      precision_compatible = compatible,
      resident_active = active,
      supported_cold = cold,
      supported_resident = resident,
      calibration_ok = calibration_ok,
      # What kept a supported operation off this backend: a current host copy,
      # a calibrated threshold, or (NULL) the built-in size rules.
      skipped_by = if (!calibration_ok) {
        if (cached) "host copy" else .amatrix_calibrated(x, op, candidate_name, y)
      },
      supported = supported,
      chosen_path = if (resident) "resident" else if (supported) "cold" else NA_character_,
      chosen = !found && supported
    )
    found <- found || supported
  }

  if (!report) return(list(name = "cpu", backend = .amatrix_get_backend("cpu")))

  if (!found) {
    cpu_idx <- match("cpu", vapply(candidates, `[[`, character(1), "name"))
    if (is.na(cpu_idx)) {
      candidates[[length(candidates) + 1L]] <- list(
        name = "cpu",
        registered = TRUE,
        capabilities = amatrix_backend_capabilities("cpu"),
        features = amatrix_backend_features("cpu"),
        precision_modes = amatrix_backend_precision_modes("cpu"),
        health = .amatrix_backend_health_get("cpu")$status,
        health_reason = .amatrix_backend_health_get("cpu")$reason %||% NA_character_,
        health_eligible = TRUE,
        available = TRUE,
        precision_compatible = TRUE,
        resident_active = FALSE,
        supported_cold = TRUE,
        supported_resident = FALSE,
        calibration_ok = TRUE,
        supported = TRUE,
        chosen_path = "cold",
        chosen = TRUE
      )
    } else {
      candidates[[cpu_idx]]$chosen <- TRUE
      candidates[[cpu_idx]]$registered <- TRUE
      candidates[[cpu_idx]]$capabilities <- amatrix_backend_capabilities("cpu")
      candidates[[cpu_idx]]$features <- amatrix_backend_features("cpu")
      candidates[[cpu_idx]]$precision_modes <- amatrix_backend_precision_modes("cpu")
      candidates[[cpu_idx]]$health <- .amatrix_backend_health_get("cpu")$status
      candidates[[cpu_idx]]$health_reason <- .amatrix_backend_health_get("cpu")$reason %||% NA_character_
      candidates[[cpu_idx]]$health_eligible <- TRUE
      candidates[[cpu_idx]]$available <- TRUE
      candidates[[cpu_idx]]$precision_compatible <- TRUE
      candidates[[cpu_idx]]$resident_active <- FALSE
      candidates[[cpu_idx]]$supported_cold <- TRUE
      candidates[[cpu_idx]]$supported_resident <- FALSE
      candidates[[cpu_idx]]$calibration_ok <- TRUE
      candidates[[cpu_idx]]$supported <- TRUE
      candidates[[cpu_idx]]$chosen_path <- "cold"
    }
  }

  chosen_idx <- match(TRUE, vapply(candidates, function(candidate) isTRUE(candidate$chosen), logical(1)))

  list(
    op = requested,
    pinned_backend = pinned_backend,
    preferred = preferred,
    requested_precision = if (strict) "strict" else x@precision,
    chosen = candidates[[chosen_idx]]$name,
    chosen_path = candidates[[chosen_idx]]$chosen_path,
    candidates = candidates
  )
}

#' Tabulate dispatch plans across multiple operations
#'
#' Runs \code{\link{amatrix_backend_plan}} for each requested operation
#' and returns the results as a single data.frame, one row per
#' operation. Useful for inspecting which backend will be used across an
#' entire workload.
#'
#' @param x An \code{aMatrix} object.
#' @param ops Character vector of operation names. Defaults to the
#'   twelve standard operations.
#' @param y_map Named list mapping operation names to right-hand-side
#'   objects. Use to supply a \code{y} argument for binary operations
#'   such as \code{"matmul"}.
#'
#' @return A data.frame with one row per operation and columns:
#'   \describe{
#'     \item{op}{Character. Operation name.}
#'     \item{precision}{Character. Precision mode.}
#'     \item{pinned_backend}{Character. Backend to which \code{x} is
#'       GPU-resident, or \code{NA}.}
#'     \item{preferred}{Character. Preference order string.}
#'     \item{chosen}{Character. Selected backend.}
#'     \item{chosen_path}{Character. \code{"resident"} or
#'       \code{"cold"}.}
#'     \item{resident_reuse}{Logical. Whether the resident path is
#'       active.}
#'     \item{cpu_fallback}{Logical. Whether CPU was chosen despite not
#'       being first preference.}
#'     \item{candidate_summary}{Character. Compact flag string for all
#'       candidates.}
#'   }
#'
#' @examples
#' m <- adgeMatrix(matrix(1:6, 2, 3))
#' amatrix_backend_matrix(m, ops = c("matmul", "crossprod"))
#'
#' @seealso \code{\link{amatrix_backend_plan}},
#'   \code{\link{amatrix_execution_info}}
#' @export
amatrix_backend_matrix <- function(
  x,
  ops = c("matmul", "crossprod", "tcrossprod", "ewise", "rowSums", "colSums", "solve", "chol", "qr", "svd", "eigen", "diag"),
  y_map = list()
) {
  stopifnot(is.character(ops), length(ops) >= 1L)

  rows <- lapply(ops, function(op) {
    y <- if (!is.null(y_map[[op]])) y_map[[op]] else NULL
    plan <- amatrix_backend_plan(x, op, y = y)

    data.frame(
      op = op,
      precision = plan$requested_precision,
      pinned_backend = if (is.null(plan$pinned_backend)) NA_character_ else plan$pinned_backend,
      preferred = paste(plan$preferred, collapse = " > "),
      chosen = plan$chosen,
      chosen_path = plan$chosen_path,
      resident_reuse = identical(plan$chosen_path, "resident"),
      # cpu_fallback is TRUE iff cpu was chosen AND the user's first
      # preference was NOT cpu. Matches the authoritative semantics from
      # amatrix-15n (tests/testthat/test-regression-backend-preference-summary.R).
      cpu_fallback = identical(plan$chosen, "cpu") &&
        length(plan$preferred) >= 1L &&
        !identical(plan$preferred[[1]], "cpu"),
      candidate_summary = paste(
        vapply(
          plan$candidates,
          function(candidate) {
            paste0(
              candidate$name,
              "[",
              if (candidate$registered) "R" else "-",
              if (candidate$available) "A" else "-",
              if (candidate$precision_compatible) "P" else "-",
              if (candidate$resident_active) "r" else "-",
              if (candidate$supported_cold) "C" else "-",
              if (candidate$supported_resident) "D" else "-",
              if (isTRUE(candidate$calibration_ok)) "K" else "-",
              if (candidate$supported) "S" else "-",
              if (candidate$chosen) "X" else "-",
              "]"
            )
          },
          character(1)
        ),
        collapse = " "
      ),
      stringsAsFactors = FALSE
    )
  })

  do.call(rbind, rows)
}

#' Low-level backend dispatch for a single operation
#'
#' Resolves the best available backend for \code{op} on \code{x},
#' attempts the GPU-resident path when applicable, and falls back to
#' the cold path (materializing \code{x} to host) if needed. If the
#' chosen backend does not implement \code{method}, the \code{fallback}
#' function is called instead.
#'
#' @param x An \code{aMatrix} object.
#' @param op Character string. Operation key used for backend selection
#'   (e.g. \code{"matmul"}, \code{"svd"}).
#' @param method Character string. Name of the backend list element to
#'   call. Defaults to \code{op}; override when the backend method name
#'   differs from the operation key.
#' @param y Right-hand-side \code{aMatrix} or \code{NULL}. Passed to
#'   the backend method and used during backend selection.
#' @param args Named list of additional arguments forwarded to the
#'   backend method on the cold path.
#' @param fallback Zero-argument function called when the chosen
#'   backend does not implement \code{method}.
#'
#' @return The result of the backend method, or the result of
#'   \code{fallback()} if the method is unavailable.
#'
#' @examples
#' x <- adgeMatrix(matrix(1:6, 2, 3))
#' # Dispatch rowSums through the planned backend, with a base-R fallback
#' amatrix_dispatch_op(
#'   x, op = "rowSums", method = "rowSums",
#'   args = list(na.rm = FALSE, dims = 1L),
#'   fallback = function() rowSums(as.matrix(x))
#' )
#'
#' @seealso \code{\link{amatrix_backend_plan}},
#'   \code{\link{amatrix_materialize_host}}
#' @export
amatrix_dispatch_op <- function(x, op, method = op, y = NULL, args = list(), fallback) {
  stopifnot(is.function(fallback))
  # A failure in a backend's resident kernel is only evidence against the
  # backend if the same request then succeeds some other way. Record it as
  # pending and apply it after the dispatch returns normally; if the request
  # itself is invalid the error propagates and the backend stays healthy.
  health <- new.env(parent = emptyenv())
  result <- .amatrix_dispatch_op_impl(x, op, method = method, y = y, args = args,
                                      fallback = fallback, health = health)
  if (!is.null(health$pending)) {
    .amatrix_backend_health_mark(health$pending$backend, "unhealthy", health$pending$reason)
  }
  result
}

.amatrix_dispatch_op_impl <- function(x, op, method = op, y = NULL, args = list(), fallback, health) {
  choice <- .amatrix_backend_for(x, op, y = y)
  chosen_name <- choice$name
  backend_method <- choice$backend[[method]]

  if (!is.function(backend_method)) {
    if (!identical(chosen_name, "cpu")) {
      .amatrix_log_fallback(
        op = op,
        backend = chosen_name,
        reason = sprintf("backend '%s' does not implement method '%s'",
                         chosen_name, method),
        from_backend = chosen_name
      )
    }
    result <- fallback()
    .amatrix_execution_event(op, "cpu", "cold", "strict")
    return(result)
  }

  # Try resident path if x is GPU-resident and the backend supports this op
  # as a resident operation. This avoids dropping the binding + re-uploading.
  resident_backend_name <- .amatrix_live_resident_backend(x)
  if (identical(resident_backend_name, chosen_name)) {
    backend <- .amatrix_get_backend(resident_backend_name)
    resident_op_name <- paste0(method, "_resident")
    # This generic branch calls the kernel as f(x_key, out_key), so it is only
    # valid for unary resident ops with exactly that signature. Binary kernels
    # such as matmul_resident(x_key, y_key, out_key) have their own callers;
    # invoking them here raised an argument error that was then mistaken for a
    # backend fault.
    resident_fn <- backend[[resident_op_name]]
    # An invocation with just two keys must never discard user arguments
    # such as pivot = TRUE in chol().
    unary_key_form <- is.function(resident_fn) && is.null(y) && !length(args) && local({
      fm <- formals(resident_fn)
      nm <- names(fm)
      length(nm) >= 2L && identical(nm[[2L]], "out_key") &&
        all(vapply(fm[-(1:2)], function(d) !(is.symbol(d) && !nzchar(as.character(d))), logical(1)))
    })
    if (unary_key_form &&
        .amatrix_backend_supports_resident_op(backend, method, x = x, y = y)) {
      lhs <- .amatrix_prepare_resident_arg(x, resident_backend_name)
      if (!is.null(lhs)) {
        out_key <- .amatrix_next_resident_key(resident_backend_name)
        keep_out_key <- FALSE
        on.exit({
          try(.amatrix_cleanup_temp_resident_safe(list(lhs), resident_backend_name), silent = TRUE)
          if (!isTRUE(keep_out_key) &&
              is.function(backend$resident_has) &&
              isTRUE(backend$resident_has(out_key))) {
            try(backend$resident_drop(out_key), silent = TRUE)
          }
        }, add = TRUE)
        result <- tryCatch(
          backend[[resident_op_name]](lhs$key, out_key),
          error = function(e) {
            .amatrix_log_fallback(
              op = op,
              backend = resident_backend_name,
              reason = sprintf("resident %s error: %s", method, conditionMessage(e)),
              from_backend = resident_backend_name
            )
            health$pending <- list(
              backend = resident_backend_name,
              reason = sprintf("resident %s error: %s", method, conditionMessage(e))
            )
            NULL
          }
        )
        if (!is.null(result)) {
          keep_out_key <- TRUE
          .amatrix_execution_event(op, chosen_name, "resident", x@precision, sparse = inherits(x, "adgCMatrix"))
          return(result)
        }
      }
    }

    # No resident path available or it failed — materialize but preserve
    # the binding so future ops on x don't need to re-upload.
  }

  # Wrap the cold-path backend call in tryCatch: on runtime error we
  #   (1) re-signal the ORIGINAL backend condition via signalCondition() so
  #       outer withCallingHandlers can observe the original classed error
  #       (amatrix-uu2 contract)
  #   (2) signal an amatrix_fallback condition with structured metadata so
  #       callers can observe fallback events (amatrix-hjj contract)
  #   (3) log a structured fallback event (internal telemetry)
  #   (4) mark the backend unhealthy
  #   (5) re-dispatch via the caller-supplied fallback
  # See planning_docs/quality-tracking.md §7 rule 7 (non-empty fallback log
  # is stop-ship).
  tryCatch(
    {
      value <- do.call(backend_method, c(list(x = amatrix_materialize_host(x)), args))
      .amatrix_execution_event(op, chosen_name, "cold", x@precision, sparse = inherits(x, "adgCMatrix"))
      value
    },
    error = function(e) {
      if (!identical(chosen_name, "cpu")) {
        reason <- sprintf("%s runtime error: %s", method, conditionMessage(e))

        # (1) Emit a fresh observation condition carrying the ORIGINAL classes
        # of the backend error. Must not inherit from "error" because (a) we
        # have already handled the real error in this tryCatch, and (b) R's
        # signalCondition falls through to stop() on unhandled error
        # conditions and does not reach outer withCallingHandlers from inside
        # a consumed tryCatch error-handler frame. Stripping "error" gives us
        # a plain calling-handler-only signal.
        orig_classes <- setdiff(class(e), c("error", "simpleError", "condition"))
        if (length(orig_classes) > 0L) {
          observed_cond <- structure(
            class = c(orig_classes, "amatrix_observed_backend_error", "condition"),
            list(
              message = conditionMessage(e),
              call = NULL,
              op = op,
              backend = chosen_name,
              original_condition = e
            )
          )
          tryCatch(signalCondition(observed_cond), error = function(ee) NULL)
        }

        # (2) Signal a classed amatrix_fallback condition (not an error) so
        # observers can catch fallback events generically.
        fallback_cond <- structure(
          class = c("amatrix_fallback", "condition"),
          list(
            message = reason,
            call = NULL,
            op = op,
            backend = chosen_name,
            reason = reason,
            original_condition = e
          )
        )
        tryCatch(signalCondition(fallback_cond), error = function(ee) NULL)

        # (3) Internal telemetry log.
        .amatrix_log_fallback(
          op = op,
          backend = chosen_name,
          reason = reason,
          from_backend = chosen_name
        )

        # (4) Run the caller's fallback. If it fails too, the problem is the
        # request itself (e.g. non-conformable arguments), not the backend:
        # the error propagates and the backend's health is left alone.
        result <- fallback()
        .amatrix_execution_event(op, "cpu", "cold", "strict", reason)

        # (5) CPU succeeded where the backend failed: mark it unhealthy.
        .amatrix_backend_health_mark(chosen_name, "unhealthy", reason)
        return(result)
      }
      stop(e)  # CPU errors are real bugs; don't swallow them.
    }
  )
}
