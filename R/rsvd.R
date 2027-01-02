#' Randomized truncated SVD (Halko et al. 2011)
#'
#' Computes the leading singular values and vectors by random projection. An
#' \code{adgeMatrix} in \code{"fast"} precision can use a GPU backend, except in
#' a strict block or with \code{policy = "cpu"}. All other input uses
#' \code{irlba::svdr()}, or \code{svd()} if 'irlba' isn't installed. For a
#' sparse or transposed matrix, \code{svdr()} calls this package's products,
#' which follow their own rules.
#'
#' With the MLX backend, the products with \code{x} run on the GPU in single
#' precision. The smaller steps between them run on the CPU in double precision.
#' \code{x} stays on the GPU afterwards, so another call with the same matrix
#' doesn't copy it again. Small problems are faster on the CPU and stay there:
#' those where \code{nrow(x) * ncol(x) * (k + n_oversamples)} is below
#' \code{getOption("amatrix.mlx.rsvd_min_work", 5e6)}. Set that option to 0 to
#' always use MLX. Inside a \code{"gpu-required"} block the limit is ignored.
#'
#' @param x   An \code{adgeMatrix} or plain numeric matrix.
#' @param k   Number of singular values/vectors to compute.
#' @param n_oversamples  Extra columns for the random projection (default 10).
#'   Increasing this improves accuracy at modest cost.
#' @param n_iter  Number of power-iteration passes (default 2).
#'   More passes give better accuracy for matrices with slowly decaying spectra.
#' @param ...  Ignored (for forward compatibility).
#'
#' @return A list with components \code{u} (m x k), \code{d} (length-k
#'   singular values, decreasing), and \code{v} (n x k).
#'
#' @references Halko, N., Martinsson, P. G., & Tropp, J. A. (2011).
#'   Finding structure with randomness: Probabilistic algorithms for
#'   constructing approximate matrix decompositions.
#'   \emph{SIAM Review}, 53(2), 217-288.
#'
#' @examples
#' A <- matrix(rnorm(200), nrow = 20)
#' res <- am_rsvd(A, k = 3L)
#' length(res$d)
#'
#' @seealso \code{\link{am_block_lanczos}}, \code{\link{am_eigh}}
#' @export
am_rsvd <- function(x, k, n_oversamples = 10L, n_iter = 2L, ...) {
  k             <- as.integer(k)
  n_oversamples <- as.integer(n_oversamples)
  n_iter        <- as.integer(n_iter)
  if (length(k) != 1L || is.na(k) || k < 1L || k > min(dim(x))) {
    stop(sprintf("k must be a single integer between 1 and min(dim(x)) = %d", min(dim(x))), call. = FALSE)
  }

  for (arg in c("n_oversamples", "n_iter")) {
    value <- get(arg)
    if (length(value) != 1L || is.na(value) || value < 0L) {
      stop(sprintf("%s must be a non-negative integer", arg), call. = FALSE)
    }
  }
  # The sketch is never wider than x. This keeps k + n_oversamples an integer.
  n_oversamples <- min(n_oversamples, max(dim(x)))

  if (is(x, "adgeMatrix")) {
    bk_name <- tryCatch(.amatrix_svd_factor_rsvd_backend(x), error = function(e) NULL)
    # am_svd_factor() has its own size rule and passes .any_size.
    if (!is.null(bk_name) && is.function(.amatrix_get_backend(bk_name)$rsvd) &&
        (isTRUE(list(...)$.any_size) ||
         .amatrix_rsvd_worthwhile(bk_name, x, k + n_oversamples))) {
      return(.amatrix_backend_rsvd(bk_name, x, k, n_oversamples, n_iter))
    }
  }
  .amatrix_host_rsvd(x, k, n_oversamples, n_iter)
}

# A backend can decline problems that are too small to gain from it.
.amatrix_rsvd_worthwhile <- function(name, x, width) {
  check <- .amatrix_get_backend(name)$rsvd_worthwhile
  isTRUE(.amatrix_state$execution$enforce) || !is.function(check) ||
    isTRUE(check(x, min(width, dim(x))))
}

.amatrix_backend_rsvd <- function(name, x, k, n_oversamples, n_iter) {
  .amatrix_device_call("rsvd", name, x@precision, .amatrix_get_backend(name)$rsvd(
    x, k = k, n_oversamples = n_oversamples, n_iter = n_iter
  ))
}

.amatrix_host_rsvd <- function(x, k, n_oversamples, n_iter) {
  reason <- if (is(x, "adgeMatrix")) .amatrix_cpu_reason(x) else NA_character_
  on.exit(if (!is.null(returnValue()))
    .amatrix_execution_event("rsvd", "cpu", "cold", "strict", reason), add = TRUE)

  mat <- if (is(x, "adgeMatrix")) as.matrix(x) else x
  if (requireNamespace("irlba", quietly = TRUE)) {
    res <- irlba::svdr(mat, k = k, extra = n_oversamples, it = n_iter)
    # svdr() returns plain vectors when k is 1.
    column <- function(v) if (is.null(dim(v))) matrix(v, ncol = 1L) else v
    return(list(u = column(res$u), d = res$d, v = column(res$v)))
  }

  # Last resort: base svd (full decomposition — only for small matrices)
  res <- base::svd(mat, nu = k, nv = k)
  list(u = res$u[, seq_len(k), drop = FALSE],
       d = res$d[seq_len(k)],
       v = res$v[, seq_len(k), drop = FALSE])
}
