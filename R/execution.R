# One frame per trace or required block. Required blocks keep only a count
# and the first failure. An enclosing trace sees nested dispatches as well.
.amatrix_execution_frame <- function(required = FALSE) {
  frame <- new.env(parent = emptyenv())
  frame$outer <- .amatrix_state$execution
  frame$required <- required
  frame$enforce <- required || isTRUE(frame$outer$enforce)
  frame$used <- FALSE
  frame$n <- 0L
  frame
}

.amatrix_execution_event <- function(op, name, path, precision, reason = NA_character_,
                                     sparse = FALSE) {
  frame <- .amatrix_state$execution
  if (is.null(frame)) return(invisible())
  failed <- identical(path, "fallback")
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

.amatrix_check_required <- function(frame) {
  if (!is.null(frame$failure))
    stop("gpu-required: runtime fallback: ", frame$failure, call. = FALSE)
  if (!frame$used)
    stop("gpu-required: no confirmed GPU operation completed in this block", call. = FALSE)
}

#' Trace completed amatrix dispatches in an expression
#'
#' Records core matrix products, arithmetic, margins, solves, Cholesky
#' and generic backend dispatch, including logged fallbacks. A CPU step
#' can be planned in a mixed calculation. A failed attempt has path
#' \code{"fallback"} and a reason. The device is \code{"unknown"} when
#' the driver does not establish where a kernel ran. Precision describes
#' the dispatch contract, not measured floating point accuracy.
#'
#' Tracing uses the instrumented dispatch path. It excludes ordinary R
#' computation, direct driver calls and operations outside these dispatch
#' paths. It is intended for diagnosis, not for timing.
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
