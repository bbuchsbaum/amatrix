#' Doubly-stochastic scaling via Sinkhorn-Knopp iterations
#'
#' Alternates row and column normalization until the matrix is approximately
#' doubly stochastic. When the chosen backend supports resident broadcast and
#' reduction kernels, the iterations run on a private device buffer.
#' The result stays resident and its Matrix slots are readable by default.
#' Setting \code{options(amatrix.defer_host = TRUE)} requests device-only
#' storage until materialization. The input is never modified.
#'
#' @param A A dense numeric matrix or \code{adgeMatrix}. Sparse inputs are not
#'   yet supported in this surface.
#' @param max_iter Maximum number of Sinkhorn iterations.
#' @param tol Convergence tolerance on the maximum row/column sum error.
#'   Zero runs all iterations. With \code{return_info = TRUE}, errors are
#'   measured on the final result even when early stopping is disabled.
#' @param check_every Check convergence every \code{check_every} iterations.
#' @param eps Floor applied to row/column sums before division.
#' @param mode Execution mode used when coercing a plain matrix.
#'   \code{"fast"} permits single precision, which a GPU needs. The default
#'   \code{NULL} uses the precision of the enclosing
#'   \code{\link{with_amatrix}()} block or of the session. A block with
#'   \code{precision = "strict"} always uses double precision on the CPU.
#' @param backend Backend name used when coercing a plain matrix. When single
#'   precision is allowed for the block or the session, sufficiently large
#'   plain inputs may use an eligible resident backend automatically. Exact
#'   mode, small automatic workloads and unsafe float32 ranges stay on the CPU.
#'   Ignored for an \code{adgeMatrix}.
#' @param return_info When \code{TRUE}, return convergence metadata alongside
#'   the scaled matrix.
#'
#' @return By default, an \code{adgeMatrix}. With \code{return_info = TRUE}, a
#'   list containing \code{result}, \code{iterations}, \code{converged},
#'   \code{row_error}, \code{col_error}, \code{backend}, and \code{method}.
#'
#' @examples
#' A <- abs(matrix(rnorm(16), nrow = 4)) + 0.1
#' S <- am_sinkhorn(A, max_iter = 50L)
#' # Row sums should be close to 1
#' rowSums(as.matrix(S))
#'
#' @seealso \code{\link{am_dist_matrix}}
#' @export
am_sinkhorn <- function(
  A,
  max_iter = 200L,
  tol = 1e-8,
  check_every = 5L,
  eps = 1e-15,
  mode = NULL,
  backend = NULL,
  return_info = FALSE
) {
  max_iter <- .amatrix_sinkhorn_validate_count(max_iter, "max_iter")
  check_every <- .amatrix_sinkhorn_validate_count(check_every, "check_every")
  tol <- .amatrix_sinkhorn_validate_positive(tol, "tol", allow_zero = TRUE)
  eps <- .amatrix_sinkhorn_validate_positive(eps, "eps", allow_zero = FALSE)

  if (!is.logical(return_info) || length(return_info) != 1L || is.na(return_info)) {
    stop("return_info must be TRUE or FALSE", call. = FALSE)
  }

  first_check <- if (tol > 0) min(check_every, max_iter) else max_iter
  prepared <- .amatrix_sinkhorn_prepare_input(A, mode = mode, backend = backend,
                                              first_check = first_check)

  host <- prepared$host
  if (!is.numeric(host)) stop("A must be numeric", call. = FALSE)
  if (!is.double(host)) storage.mode(host) <- "double"
  checked <- .Call(am_sinkhorn_validate, host)
  resident_backend <- .amatrix_sinkhorn_resident_backend(prepared$arg)
  if (!length(host) ||
      (isTRUE(resident_backend %in% c("mlx", "opencl")) &&
       (!checked[[2L]] || eps < 2^-126 || eps > (2 - 2^-23) * 2^127))) {
    resident_backend <- NULL
  }
  fit <- if (!is.null(resident_backend)) {
    .amatrix_sinkhorn_resident(
      prepared$arg, host, resident_backend, diagnostics = return_info,
      max_iter = max_iter,
      tol = tol,
      check_every = check_every,
      eps = eps
    )
  } else {
    .amatrix_sinkhorn_host(
      host, initial = checked[[1L]],
      meta = prepared$meta,
      max_iter = max_iter,
      tol = tol,
      check_every = check_every,
      eps = eps
    )
  }

  if (isTRUE(return_info)) {
    fit
  } else {
    fit$result
  }
}

.amatrix_sinkhorn_validate_count <- function(value, name) {
  if (!is.numeric(value) || length(value) != 1L || !is.finite(value) ||
      value < 1 || value > .Machine$integer.max || value != trunc(value)) {
    stop(sprintf("%s must be a single positive integer", name), call. = FALSE)
  }
  as.integer(value)
}

.amatrix_sinkhorn_validate_positive <- function(value, name, allow_zero = FALSE) {
  if (!is.numeric(value) || length(value) != 1L || is.na(value) || !is.finite(value)) {
    stop(sprintf("%s must be a single finite numeric value", name), call. = FALSE)
  }
  if (allow_zero) {
    if (value < 0) {
      stop(sprintf("%s must be non-negative", name), call. = FALSE)
    }
  } else if (value <= 0) {
    stop(sprintf("%s must be positive", name), call. = FALSE)
  }
  as.double(value)
}

.amatrix_sinkhorn_prepare_input <- function(A, mode, backend, first_check) {
  if (inherits(A, "adgCMatrix") || inherits(A, "sparseMatrix")) {
    stop("sinkhorn() currently requires a dense matrix or adgeMatrix", call. = FALSE)
  }

  if (inherits(A, "adgeMatrix")) {
    host <- as.matrix(A)
    return(list(
      host = host,
      arg = A,
      meta = list(
        preferred_backend = A@preferred_backend,
        policy = A@policy,
        precision = A@precision
      )
    ))
  }

  if (!(is.matrix(A) || inherits(A, "denseMatrix"))) {
    stop("A must be a dense numeric matrix or adgeMatrix", call. = FALSE)
  }

  host <- as.matrix(A)
  params <- .amatrix_resolve_mode(
    mode = mode,
    backend = backend,
    preferred_backend = NULL,
    policy = NULL,
    precision = NULL
  )

  arg <- NULL
  # A cold dispatch must pay for upload and host readback. Require at least
  # five 512-square sweeps of work before the first scheduled check.
  auto <- identical(params$precision, "fast") &&
    identical(amatrix_default_precision(), "fast") &&
    nrow(host) >= 512L && as.double(length(host)) * first_check >= 5 * 512^2
  if ((!is.null(backend) || auto) && !identical(params$preferred_backend, "cpu")) {
    arg <- new_adgeMatrix(
      host,
      preferred_backend = params$preferred_backend,
      policy = params$policy,
      precision = params$precision
    )
  }

  list(
    host = host,
    arg = arg,
    meta = params
  )
}

.amatrix_sinkhorn_resident_backend <- function(x) {
  if (!inherits(x, "adgeMatrix") || .amatrix_host_only(x)) {
    return(NULL)
  }

  backend_name <- .amatrix_live_resident_backend(x)
  if (is.null(backend_name)) {
    backend_name <- x@preferred_backend
  }
  if (!is.character(backend_name) || length(backend_name) != 1L || !nzchar(backend_name)) {
    return(NULL)
  }

  backend <- tryCatch(.amatrix_get_backend(backend_name), error = function(e) NULL)
  if (is.null(backend) || !.amatrix_backend_health_eligible(backend_name) ||
      !.amatrix_backend_available_safe(backend) || !.amatrix_backend_residency_capable(backend) ||
      !(x@precision %in% backend$precision_modes())) {
    return(NULL)
  }

  # This loop acquires a handle before running the kernels. An individual
  # cold broadcast may disallow an implicit upload (notably on OpenCL).
  required_ops <- c("broadcast_ewise", "rowSums", "colSums")
  supports <- vapply(
    required_ops,
    function(op) .amatrix_backend_supports_resident_op(backend, op),
    logical(1)
  )
  if (!all(supports)) {
    return(NULL)
  }

  backend_name
}

.amatrix_sinkhorn_finish <- function(result, iterations, converged, row_error, col_error, backend, method) {
  list(
    result = result,
    iterations = as.integer(iterations),
    converged = isTRUE(converged),
    row_error = as.double(row_error),
    col_error = as.double(col_error),
    backend = as.character(backend),
    method = as.character(method)
  )
}

.amatrix_sinkhorn_host <- function(host, initial, meta, max_iter, tol, check_every, eps) {
  fit <- .amatrix_cpu_call("sinkhorn",
    .Call(am_sinkhorn_host, host, initial, max_iter, tol, check_every, eps))
  result <- .amatrix_new_dense(
    fit[[1L]], dim = dim(host), dimnames = base::dimnames(host),
    preferred_backend = meta$preferred_backend,
    policy = meta$policy,
    precision = meta$precision
  )
  .amatrix_sinkhorn_finish(
    result = result,
    iterations = fit[[2L]],
    converged = max(fit[[3L]], fit[[4L]]) < tol,
    row_error = fit[[3L]],
    col_error = fit[[4L]],
    backend = "cpu",
    method = "host"
  )
}

.amatrix_sinkhorn_resident <- function(A, host, backend_name, diagnostics,
                                        max_iter, tol, check_every, eps) {
  # The input is already available for validation. Upload it into an owned
  # key so a mutable sweep can never overwrite a caller's resident matrix.
  h <- resident_handle(host, backend = backend_name)
  on.exit({
    if (isTRUE(h$active) && isTRUE(h$owns_key)) {
      try(.rh_drop_key(.rh_backend(h), h$resident_key), silent = TRUE)
    }
  }, add = TRUE)
  h$precision <- A@precision
  h$policy <- A@policy
  h$dimnames <- A@Dimnames
  backend <- .rh_backend(h)
  steps <- backend[["sinkhorn_steps"]]
  iter <- 0L
  row_error <- col_error <- Inf
  converged <- FALSE
  while (iter < max_iter) {
    # Bound the size of a lazy device graph and keep R interruptible.
    batch <- min(32L, max_iter - iter)
    if (tol > 0) batch <- min(batch, check_every - iter %% check_every)
    if (!is.function(steps) || !isTRUE(.amatrix_device_call("sinkhorn", backend_name, A@precision,
                                     steps(h$resident_key, batch, eps)))) {
      # Older backends cannot floor a resident vector of divisors.
      for (i in seq_len(batch)) {
        am_sweep_inplace(h, 1L, pmax(am_rh_rowSums(h), eps), "/")
        am_sweep_inplace(h, 2L, pmax(am_rh_colSums(h), eps), "/")
      }
    }
    iter <- iter + batch
    if ((tol > 0 && (iter %% check_every == 0L || iter == max_iter)) ||
        (diagnostics && iter == max_iter)) {
      row_error <- max(abs(am_rh_rowSums(h) - 1))
      col_error <- max(abs(am_rh_colSums(h) - 1))
      if (max(row_error, col_error) < tol) {
        converged <- TRUE
        break
      }
    }
  }
  # Match the normal product contract. A read-through slot is safe for
  # inherited Matrix methods, a device-only placeholder requires opt-in.
  if (is.null(getOption("amatrix.defer_host")) && is.function(backend[["resident_view"]])) {
    resident <- list(backend = backend_name, resident_key = h$resident_key)
    result <- .amatrix_resident_wrap(A, resident, h$dim)
    h$active <- h$owns_key <- FALSE
    h$resident_key <- NULL
  } else {
    result <- as_adgeMatrix.resident_handle(h, defer_host = .amatrix_defer_host_active(backend))
  }
  .amatrix_sinkhorn_finish(
    result = result,
    iterations = iter,
    converged = converged,
    row_error = row_error,
    col_error = col_error,
    backend = backend_name,
    method = "resident"
  )
}
