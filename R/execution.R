# One frame per trace or required block. Required blocks keep a tally of
# distinct operations and the first failure. An enclosing trace sees nested
# dispatches as well.
.amatrix_execution_frame <- function(required = FALSE) {
  frame <- new.env(parent = emptyenv())
  frame$outer <- .amatrix_state$execution
  frame$required <- required
  frame$enforce <- required || isTRUE(frame$outer$enforce)
  frame$used <- FALSE
  frame$leaving <- FALSE
  frame$tally <- integer()
  frame$n <- 0L
  frame
}

.amatrix_execution_event <- function(op, name, path, precision, reason = NA_character_,
                                     sparse = FALSE) {
  frame <- .amatrix_state$execution
  if (is.null(frame)) return(invisible())
  failed <- identical(path, "fallback")
  if (!failed) {
    # The planner left its reason for a CPU choice on the innermost frame.
    # Ignore it if it was for another operation, one that recorded nothing.
    if (identical(name, "cpu") && is.na(reason) &&
        identical(frame$why$op, .amatrix_planned_op(op)))
      reason <- frame$why$reason
    frame$why <- NULL
  }
  backend <- .amatrix_state$backends[[name]]
  device <- if (identical(name, "cpu")) "cpu" else "unknown"
  if (!failed && .amatrix_gpu_device(name, backend)) {
    if (is.function(backend$execution_device)) {
      kernel <- if (sparse && op %in% c("matmul", "crossprod", "tcrossprod")) "spmm" else op
      where <- tryCatch(backend$execution_device(kernel, path), error = function(e) NULL)
      if (identical(where, "fallback")) {
        reason <- paste(name, "used its host product after device dispatch")
        .amatrix_execution_event(op, name, "fallback", precision, reason)
        device <- "cpu"
      } else if (identical(where, "gpu") || identical(where, "cpu")) device <- where
    }
  } else if (name == "arrayfire" && isNamespaceLoaded("amatrix.arrayfire") &&
             .amatrix_arrayfire_on_cpu(asNamespace("amatrix.arrayfire"))) {
    device <- "cpu"
  }
  while (!is.null(frame)) {
    if (frame$required) {
      if (failed && is.null(frame$failure)) frame$failure <- reason
      if (device == "gpu") frame$used <- TRUE
      where <- if (failed) paste(name, "failed") else if (device == "unknown")
        paste0(name, ", device not confirmed") else if (device == name) device else
        paste0(name, ", on ", device)
      key <- paste0(op, ": ", where, if (!is.na(reason)) paste0(" (", reason, ")"))
      if (key %in% names(frame$tally)) frame$tally[[key]] <- frame$tally[[key]] + 1L
      else if (length(frame$tally) < 50L) frame$tally[[key]] <- 1L
    } else {
      frame$n <- frame$n + 1L
      frame[[as.character(frame$n)]] <- list(
        op = op, backend = name, device = device, path = path,
        precision = if (identical(name, "cpu")) "strict" else precision,
        success = !failed, reason = reason)
    }
    frame <- frame$outer
  }
  invisible()
}

# Some functions ask the planner about a related operation.
.amatrix_planned_op <- function(op) switch(op,
  rowargmax = , rowargmin = , colargmax = , colargmin = "argmax",
  rowMeans = "rowSums", colMeans = "colSums", pairwise_sqdist_argmin = "matmul", op)

# Why the planner would give this operation to the CPU. Used for messages
# only, never to make the choice.
.amatrix_cpu_reason <- function(x, y = NULL) {
  if (isTRUE(.amatrix_state$strict_scope)) return("strict block")
  if (identical(x@precision, "strict")) return("strict input")
  if (inherits(y, "aMatrix") && identical(y@precision, "strict")) return("strict second input")
  if (identical(x@policy, "cpu") ||
      (x@policy %in% c("", "auto") && identical(.amatrix_state$default_policy, "cpu")))
    return("CPU policy")
  "no suitable GPU kernel, or below its size limit"
}

# Run a kernel that calls a driver directly, outside amatrix_dispatch_op(),
# and record how it ended. Callers still decide what to do about an error.
# A driver returns FALSE to decline the work. Some callers also take NULL as
# a refusal. For the rest it is the normal result of a deferred kernel.
.amatrix_device_call <- function(op, name, precision, code, path = "resident",
                                 null_declines = FALSE) {
  if (is.null(.amatrix_state$execution)) return(code)
  value <- withCallingHandlers(code, error = function(e)
    .amatrix_execution_event(op, name, "fallback", NA_character_,
                             sprintf("%s runtime error: %s", op, conditionMessage(e))))
  if (!identical(value, FALSE) && !(null_declines && is.null(value)))
    .amatrix_execution_event(op, name, path, precision)
  value
}

.amatrix_cpu_call <- function(op, code) {
  value <- code
  .amatrix_execution_event(op, "cpu", "cold", "strict")
  value
}

# Evaluate the code of a required block. A return() or break in that code can
# leave with_amatrix() without returning from it, so note whether an error, an
# interrupt or a skipped test is the cause. Those must keep their own message.
.amatrix_watch <- function(frame, code) {
  frame$leaving <- TRUE
  stopped <- function(e) frame$leaving <- FALSE
  withCallingHandlers(code, error = stopped, interrupt = stopped, skip = stopped)
}

.amatrix_check_required <- function(frame) {
  if (!is.null(frame$failure))
    stop("gpu-required: runtime fallback: ", frame$failure, call. = FALSE)
  if (frame$used) return(invisible())
  ran <- names(frame$tally)
  times <- ifelse(frame$tally > 1L, paste0(" x", frame$tally), "")
  shown <- utils::head(paste0("  ", ran, times), 8L)
  if (length(ran) > 8L) shown <- c(shown, sprintf("  and %d more", length(ran) - 8L))
  stop("gpu-required: no confirmed GPU operation completed in this block. ",
       "Only traced operations count.\n",
       if (length(ran)) paste(c("Traced operations:", shown), collapse = "\n") else
         "No traced operation ran. Ordinary R code and some functions are not traced.",
       "\nSee ?amatrix_trace.", call. = FALSE)
}

#' Trace completed amatrix dispatches in an expression
#'
#' Records core matrix products, arithmetic, margins, solves, Cholesky
#' and generic backend dispatch. Randomized SVD, covariance, pairwise distances, kernels,
#' segment and scatter reductions, row and column argmax, Sinkhorn scaling
#' and resident handle updates are also recorded. A CPU step can be planned
#' in a mixed calculation. Its \code{reason} says why the planner chose
#' the CPU when that is known. A failed attempt has path
#' \code{"fallback"} and a reason. The device is \code{"unknown"} when
#' the driver does not establish where a kernel ran. Precision describes
#' the dispatch contract, not measured floating point accuracy.
#'
#' Tracing uses the instrumented dispatch path. It excludes ordinary R
#' computation, direct driver calls and operations outside these dispatch
#' paths, such as LU, batched factorizations and solves that reuse a
#' saved factor. It is intended for diagnosis, not for timing.
#'
#' @param code Expression to run once.
#' @return A list with the expression's \code{value} and an \code{events}
#'   data frame in completion order.
#' @examples
#' x <- adgeMatrix(diag(3), mode = "exact")
#' amatrix_trace(x %*% x)$events
#' @export
amatrix_trace <- function(code) {
  frame <- .amatrix_execution_frame()
  .amatrix_state$execution <- frame
  on.exit(.amatrix_state$execution <- frame$outer)
  value <- force(code)
  events <- data.frame(op = character(), backend = character(), device = character(),
                       path = character(), precision = character(), success = logical(),
                       reason = character())
  if (frame$n) {
    rows <- mget(as.character(seq_len(frame$n)), envir = frame, inherits = FALSE)
    columns <- as.list(events)
    for (key in names(events))
      columns[[key]] <- unname(vapply(rows, "[[", events[[key]][NA_integer_], key))
    events <- as.data.frame(columns, stringsAsFactors = FALSE)
  }
  list(value = value, events = events)
}
