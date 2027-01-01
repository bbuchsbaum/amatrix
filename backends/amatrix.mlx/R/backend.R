amatrix_mlx_capabilities <- function() {
  c("matmul", "crossprod", "tcrossprod", "ewise", "broadcast_ewise", "argmax", "scatter_mean", "segment_sum", "segment_mean", "addmm",
    "rowSums", "colSums", "solve",
    "qr", "svd", "rsvd", "chol", "chol_gpu", "batched_trsm", "eigen", "covariance")
}

amatrix_mlx_features <- function() {
  c("dense_f32", "resident_dense", "unified_memory", "custom_ops",
    "qr", "rsvd", "chol_gpu", "batched_trsm", "eigen_sym", "sparse_spmm")
}

amatrix_mlx_precision_modes <- function() {
  "fast"
}

.amatrix_mlx_rhs_width <- function(y, op = "matmul") {
  if (is.null(y)) {
    return(NA_integer_)
  }

  dims <- dim(y)
  if (is.null(dims)) {
    return(1L)
  }

  if (length(dims) == 1L) {
    return(1L)
  }

  as.integer(dims[[if (identical(op, "tcrossprod")) 1L else 2L]])
}

amatrix_mlx_native_available <- function() {
  ready <- .Call(amatrix_mlx_configured_available_bridge)
  if (!is.na(ready)) return(ready)
  # No session decision yet. Probe in a disposable child process before
  # creating a stream in this process. Success sets AMATRIX_MLX_PROBE_GPU.
  contained <- tryCatch({
    core <- asNamespace("amatrix")
    core$.amatrix_contained_gpu_probe(
      "mlx",
      core$.amatrix_optional_backend_specs()[["mlx"]]
    )
  }, error = function(e) FALSE)
  if (!isTRUE(contained)) return(FALSE)
  .Call(amatrix_mlx_native_available_bridge)
}

# Explicitly activate the Metal GPU probe for the current session,
# overriding any AMATRIX_MLX_PROBE_GPU=0 opt-out. Probing is default-on
# since mlx >= 0.31 (the historical `Rscript file.R` NSRangeException,
# upstream https://github.com/ml-explore/mlx/issues/2691, no longer
# reproduces; certified via tools/certify-mlx-file-entry.R in the core
# repo). Kept exported for back-compatibility and for forcing a probe.
amatrix_mlx_enable_gpu_probe <- function() {
  Sys.setenv(AMATRIX_MLX_PROBE_GPU = "1")
  invisible(amatrix_mlx_native_available())
}

amatrix_mlx_is_available <- function() {
  forced <- getOption("amatrix.mlx.available")
  if (!is.null(forced) && isTRUE(forced)) return(TRUE)
  # The native probe already returns one non-missing logical. Check it on
  # each call so disabling GPU access affects existing backend objects too.
  amatrix_mlx_native_available()
}

# Positive evidence for automatic selection by the core package. This
# query never starts discovery. An undecided probe, an unloaded package
# or an override goes through the normal availability method.
.amatrix_mlx_fast_ready <- function() {
  if (!.amatrix_mlx_session$active) return(NA)
  .Call(amatrix_mlx_configured_available_bridge)
}

amatrix_mlx_bridge_info <- function() {
  info <- .Call("amatrix_mlx_bridge_info_bridge")
  # The engine describes the build. A linked mlx-c library alone does
  # not establish that this process can actually create a device stream.
  info$native <- isTRUE(info$native) && isTRUE(amatrix_mlx_native_available())
  info$available <- isTRUE(getOption("amatrix.mlx.available", FALSE)) || info$native
  info$capabilities <- amatrix_mlx_capabilities()
  info
}

.amatrix_mlx_spectral_safe_mode <- function() {
  option <- getOption("amatrix.mlx.safe_spectral", NULL)
  if (!is.null(option)) {
    return(isTRUE(option))
  }

  env <- Sys.getenv("AMATRIX_MLX_SAFE_SPECTRAL", unset = "")
  if (nzchar(env)) {
    return(tolower(env) %in% c("1", "true", "yes"))
  }

  # Default off. Historically this defaulted to TRUE under direct
  # `Rscript file.R` launch because combined multi-step native spectral
  # sessions could abort with NSException on older MLX; 20/20 combined
  # svd+matmul+eigen file-entry runs pass on mlx >= 0.31 (2026-07-01),
  # so native spectral is the default in every launch mode. Set
  # options(amatrix.mlx.safe_spectral = TRUE) or
  # AMATRIX_MLX_SAFE_SPECTRAL=1 to force the CPU spectral fallback.
  FALSE
}

.amatrix_mlx_spectral_fallback <- function(x, method = c("svd", "rsvd"), nu = NULL, nv = NULL, k = NULL, n_oversamples = 10L, n_iter = 2L) {
  method <- match.arg(method)
  mat <- as.matrix(x)
  if (!is.double(mat)) {
    storage.mode(mat) <- "double"
  }

  if (identical(method, "svd")) {
    return(base::svd(mat, nu = nu, nv = nv))
  }

  if (requireNamespace("irlba", quietly = TRUE)) {
    res <- irlba::svdr(mat, k = as.integer(k), extra = as.integer(n_oversamples), it = as.integer(n_iter))
    return(list(
      u = res$u,
      d = res$d,
      v = res$v,
      iter = if (is.null(res$iter)) NA_integer_ else res$iter,
      mprod = if (is.null(res$mprod)) NA_integer_ else res$mprod
    ))
  }

  res <- base::svd(mat, nu = as.integer(k), nv = as.integer(k))
  list(u = res$u[, seq_len(k), drop = FALSE], d = res$d[seq_len(k)], v = res$v[, seq_len(k), drop = FALSE])
}

amatrix_mlx_matmul <- function(x, y) {
  x_mat <- as.matrix(x)
  y_mat <- as.matrix(y)

  if (!is.double(x_mat)) {
    storage.mode(x_mat) <- "double"
  }

  if (!is.double(y_mat)) {
    storage.mode(y_mat) <- "double"
  }

  .Call("amatrix_mlx_matmul_bridge", x_mat, y_mat)
}

amatrix_mlx_crossprod <- function(x, y = NULL) {
  x_mat <- as.matrix(x)
  y_mat <- if (is.null(y)) NULL else as.matrix(y)

  if (!is.double(x_mat)) {
    storage.mode(x_mat) <- "double"
  }

  if (!is.null(y_mat) && !is.double(y_mat)) {
    storage.mode(y_mat) <- "double"
  }

  .Call("amatrix_mlx_crossprod_bridge", x_mat, y_mat)
}

amatrix_mlx_tcrossprod <- function(x, y = NULL) {
  x_mat <- as.matrix(x)
  y_mat <- if (is.null(y)) NULL else as.matrix(y)

  if (!is.double(x_mat)) {
    storage.mode(x_mat) <- "double"
  }

  if (!is.null(y_mat) && !is.double(y_mat)) {
    storage.mode(y_mat) <- "double"
  }

  .Call("amatrix_mlx_tcrossprod_bridge", x_mat, y_mat)
}

amatrix_mlx_spmm <- function(x_sp, y, trans_lhs = FALSE) {
  # x_sp: dgCMatrix (materialized from adgCMatrix via amatrix_materialize_host)
  # y:    dense host matrix
  # trans_lhs=TRUE: compute t(x_sp) %*% y; FALSE: x_sp %*% y
  y_mat <- if (is.matrix(y)) y else as.matrix(y)
  if (!is.double(y_mat)) storage.mode(y_mat) <- "double"
  .Call("amatrix_mlx_spmm_bridge",
        as.double(x_sp@x), as.integer(x_sp@p), as.integer(x_sp@i),
        as.integer(x_sp@Dim), y_mat, as.logical(trans_lhs),
        PACKAGE = "amatrix.mlx")
}

amatrix_mlx_spmm_resident_key <- function(sp_key, y_key, out_key, trans_lhs = FALSE, defer = FALSE) {
  .Call(
    "amatrix_mlx_spmm_resident_key_opts_bridge",
    as.character(sp_key),
    as.character(y_key),
    as.character(out_key),
    as.logical(trans_lhs),
    as.logical(defer),
    PACKAGE = "amatrix.mlx"
  )
}

amatrix_mlx_ewise <- function(lhs, rhs = NULL, op) {
  lhs_mat <- as.matrix(lhs)
  rhs_mat <- if (is.null(rhs)) NULL else as.matrix(rhs)

  if (!is.double(lhs_mat)) {
    storage.mode(lhs_mat) <- "double"
  }

  if (!is.null(rhs_mat) && !is.double(rhs_mat)) {
    storage.mode(rhs_mat) <- "double"
  }

  .Call("amatrix_mlx_ewise_bridge", lhs_mat, rhs_mat, op)
}

amatrix_mlx_axis_sums <- function(x, axis, na.rm = FALSE) {
  x_mat <- as.matrix(x)
  if (!is.double(x_mat)) {
    storage.mode(x_mat) <- "double"
  }
  out <- .Call(amatrix_mlx_sum_axis_bridge, x_mat, as.integer(axis), na.rm)
  # Cold input is still on the host. Resolve only ambiguous float results.
  if (!isTRUE(na.rm) && anyNA(out))
    return(if (axis == 1L) base::rowSums(x_mat, na.rm) else base::colSums(x_mat, na.rm))
  labels <- dimnames(x_mat)[[2L - axis]]
  if (!is.null(labels)) names(out) <- labels
  out
}

.amatrix_mlx_qr_rank_from_r <- function(r_mat) {
  stopifnot(is.matrix(r_mat))
  diag_len <- min(dim(r_mat))
  if (diag_len == 0L) {
    return(0L)
  }
  diag_abs <- abs(diag(r_mat[seq_len(diag_len), seq_len(diag_len), drop = FALSE]))
  scale <- if (length(diag_abs) == 0L) 0 else max(diag_abs)
  tol <- max(dim(r_mat)) * .Machine$double.eps * scale
  as.integer(sum(diag_abs > tol))
}

.amatrix_mlx_qr_explicit_raw <- function(x_mat) {
  q_key <- amatrix:::.amatrix_next_resident_key("mlx")
  qr_raw <- .Call("amatrix_mlx_qr_bridge", x_mat, q_key)
  qr_raw$representation <- "explicit_qr"
  qr_raw$rank <- .amatrix_mlx_qr_rank_from_r(qr_raw$r)
  qr_raw$backend_ops <- "mlx"
  qr_raw
}

.amatrix_mlx_host_qr_factor_builder <- function(x_mat) {
  force(x_mat)
  function() base::qr(x_mat)
}

.amatrix_mlx_qr_explicit <- function(x_mat, include_factor = FALSE, lazy_factor = FALSE) {
  qr_raw <- .amatrix_mlx_qr_explicit_raw(x_mat)
  c(
    qr_raw,
    list(
      factor = if (isTRUE(include_factor)) base::qr(x_mat) else NULL,
      factor_builder = if (!isTRUE(include_factor) && isTRUE(lazy_factor)) .amatrix_mlx_host_qr_factor_builder(x_mat) else NULL,
      factor_source = if (isTRUE(include_factor) || isTRUE(lazy_factor)) "host_compact" else "reconstructable"
    )
  )
}

.amatrix_mlx_qr_compact_method <- function() {
  mode <- getOption("amatrix.mlx.qr_compact_method", "auto")
  match.arg(mode, c("auto", "bridge", "tsqr"))
}

.amatrix_mlx_qr_block_rows <- function(n, p) {
  override <- getOption("amatrix.mlx.qr_tsqr_block_rows", NULL)
  if (!is.null(override)) {
    return(max(1L, min(as.integer(override), as.integer(n))))
  }
  as.integer(max(2L * p, ceiling(n / 4L)))
}

.amatrix_mlx_qr_use_tsqr <- function(x_mat) {
  mode <- .amatrix_mlx_qr_compact_method()
  if (identical(mode, "bridge")) {
    return(FALSE)
  }
  if (identical(mode, "tsqr")) {
    return(TRUE)
  }
  n <- nrow(x_mat)
  p <- ncol(x_mat)
  isTRUE(n >= (4L * p) && n > p)
}

amatrix_mlx_qr_cache_signature <- function(x) {
  dims <- if (length(x) == 2L && is.numeric(x) && is.null(dim(x))) {
    as.integer(x)
  } else {
    as.integer(dim(x))
  }

  if (length(dims) != 2L || anyNA(dims)) {
    stop("x must supply two dimensions", call. = FALSE)
  }

  helper_mode <- .amatrix_mlx_qr_helper_mode()
  if (identical(helper_mode, "native")) {
    return("mlx:native")
  }

  compact_method <- .amatrix_mlx_qr_compact_method()
  n <- dims[[1]]
  p <- dims[[2]]
  use_tsqr <- identical(compact_method, "tsqr") || (identical(compact_method, "auto") && isTRUE(n >= (4L * p) && n > p))
  if (!use_tsqr) {
    return("mlx:compact:bridge")
  }

  sprintf("mlx:compact:tsqr:%d", .amatrix_mlx_qr_block_rows(n, p))
}

.amatrix_mlx_tsqr_block_factor <- function(x_mat, block_rows = NULL) {
  stopifnot(is.matrix(x_mat), is.double(x_mat))
  n <- nrow(x_mat)
  p <- ncol(x_mat)
  if (is.null(block_rows)) {
    block_rows <- .amatrix_mlx_qr_block_rows(n, p)
  }
  nblocks <- ceiling(n / block_rows)
  block_q_keys <- vapply(seq_len(nblocks), function(...) amatrix:::.amatrix_next_resident_key("mlx"), character(1))
  top_q_key <- amatrix:::.amatrix_next_resident_key("mlx")
  top_r_key <- amatrix:::.amatrix_next_resident_key("mlx")
  r_stack_key <- amatrix:::.amatrix_next_resident_key("mlx")
  payload <- .Call(
    "amatrix_mlx_tsqr_build_bridge",
    x_mat,
    as.integer(block_rows),
    block_q_keys,
    top_q_key,
    top_r_key,
    r_stack_key
  )
  factor_cache <- new.env(parent = emptyenv())
  factor_cache$block_factors <- vector("list", length(payload$block_rows))
  factor_cache$top_factor <- NULL
  factor_cache$r_stack <- NULL
  factor_cache$r <- NULL
  structure(
    list(
      kind = "tsqr_blocked",
      source_dim = c(n, p),
      block_rows = as.integer(payload$block_rows),
      cache_env = factor_cache,
      block_q_keys = as.character(payload$block_q_keys),
      r_stack_key = as.character(payload$r_stack_key),
      top_q_key = as.character(payload$top_q_key),
      top_r_key = as.character(payload$top_r_key),
      rank = as.integer(payload$rank),
      thin = TRUE,
      pivot = NULL,
      pivoted = FALSE
    ),
    class = "amatrix_mlx_tsqr_factor"
  )
}

.amatrix_mlx_tsqr_block_slices <- function(factor) {
  widths <- as.integer(factor$block_rows)
  ends <- cumsum(widths)
  starts <- ends - widths + 1L
  Map(seq.int, starts, ends)
}

.amatrix_mlx_tsqr_head_slices <- function(factor) {
  p <- factor$source_dim[[2]]
  count <- length(factor$block_rows)
  starts <- ((seq_len(count) - 1L) * p) + 1L
  ends <- starts + p - 1L
  Map(seq.int, starts, ends)
}

.amatrix_mlx_tsqr_get_block_factor <- function(factor, idx) {
  cached <- factor$cache_env$block_factors[[idx]]
  if (!is.null(cached)) {
    return(cached)
  }

  q_mat <- amatrix_mlx_resident_materialize(factor$block_q_keys[[idx]])
  r_rows <- .amatrix_mlx_tsqr_head_slices(factor)[[idx]]
  fac <- base::qr(q_mat %*% .amatrix_mlx_tsqr_r_stack(factor)[r_rows, , drop = FALSE])
  factor$cache_env$block_factors[[idx]] <- fac
  fac
}

.amatrix_mlx_tsqr_r_stack <- function(factor) {
  cached <- factor$cache_env$r_stack
  if (!is.null(cached)) {
    return(cached)
  }

  r_stack <- amatrix_mlx_resident_materialize(factor$r_stack_key)
  factor$cache_env$r_stack <- r_stack
  r_stack
}

.amatrix_mlx_tsqr_r <- function(factor) {
  cached <- factor$cache_env$r
  if (!is.null(cached)) {
    return(cached)
  }

  r <- amatrix_mlx_resident_materialize(factor$top_r_key)
  factor$cache_env$r <- r
  r
}

.amatrix_mlx_tsqr_get_top_factor <- function(factor) {
  cached <- factor$cache_env$top_factor
  if (!is.null(cached)) {
    return(cached)
  }

  q_top <- amatrix_mlx_resident_materialize(factor$top_q_key)
  fac <- base::qr(q_top %*% .amatrix_mlx_tsqr_r(factor))
  factor$cache_env$top_factor <- fac
  fac
}

.amatrix_mlx_tsqr_local_head_qty <- function(factor, y_mat) {
  row_slices <- .amatrix_mlx_tsqr_block_slices(factor)
  p <- factor$source_dim[[2]]
  Map(
    function(rows, q_key, idx) {
      y_block <- y_mat[rows, , drop = FALSE]
      if (!is.null(q_key) && nzchar(q_key)) {
        return(amatrix_mlx_qr_qty_key(q_key, y_block))
      }
      base::qr.qty(.amatrix_mlx_tsqr_get_block_factor(factor, idx), y_block)[seq_len(p), , drop = FALSE]
    },
    row_slices,
    as.list(factor$block_q_keys),
    seq_along(row_slices)
  )
}

.amatrix_mlx_tsqr_top_qty <- function(factor, head_stack) {
  base::qr.qty(.amatrix_mlx_tsqr_get_top_factor(factor), head_stack)
}

amatrix_mlx_tsqr_qty <- function(factor, y) {
  y_mat <- as.matrix(y)
  row_slices <- .amatrix_mlx_tsqr_block_slices(factor)
  head_slices <- .amatrix_mlx_tsqr_head_slices(factor)
  local_qty <- Map(
    function(rows, idx) {
      base::qr.qty(.amatrix_mlx_tsqr_get_block_factor(factor, idx), y_mat[rows, , drop = FALSE])
    },
    row_slices,
    seq_along(row_slices)
  )
  head_stack <- do.call(
    rbind,
    lapply(local_qty, function(qi) qi[seq_len(factor$source_dim[[2]]), , drop = FALSE])
  )
  top_qty <- .amatrix_mlx_tsqr_top_qty(factor, head_stack)
  for (idx in seq_along(local_qty)) {
    local_qty[[idx]][seq_len(factor$source_dim[[2]]), ] <- top_qty[head_slices[[idx]], , drop = FALSE]
  }
  do.call(rbind, local_qty)
}

amatrix_mlx_tsqr_qy <- function(factor, y) {
  y_mat <- as.matrix(y)
  row_slices <- .amatrix_mlx_tsqr_block_slices(factor)
  head_slices <- .amatrix_mlx_tsqr_head_slices(factor)
  local_in <- lapply(row_slices, function(rows) y_mat[rows, , drop = FALSE])
  head_stack <- do.call(
    rbind,
    lapply(local_in, function(qi) qi[seq_len(factor$source_dim[[2]]), , drop = FALSE])
  )
  top_qy <- base::qr.qy(.amatrix_mlx_tsqr_get_top_factor(factor), head_stack)
  out <- vector("list", length(local_in))
  for (idx in seq_along(local_in)) {
    local_in[[idx]][seq_len(factor$source_dim[[2]]), ] <- top_qy[head_slices[[idx]], , drop = FALSE]
    out[[idx]] <- base::qr.qy(.amatrix_mlx_tsqr_get_block_factor(factor, idx), local_in[[idx]])
  }
  do.call(rbind, out)
}

amatrix_mlx_tsqr_coef <- function(factor, y) {
  y_mat <- as.matrix(y)
  p <- factor$source_dim[[2]]
  rank <- factor$rank
  top_q_key <- factor$top_q_key
  top_r_key <- factor$top_r_key
  if (!is.null(top_q_key) && nzchar(top_q_key) && !is.null(top_r_key) && nzchar(top_r_key) && identical(rank, p)) {
    return(.Call(
      "amatrix_mlx_tsqr_coef_resident_bridge",
      as.character(factor$block_q_keys),
      as.integer(factor$block_rows),
      as.character(top_q_key),
      as.character(top_r_key),
      y_mat
    ))
  }
  head_stack <- do.call(rbind, .amatrix_mlx_tsqr_local_head_qty(factor, y_mat))
  top_qty <- .amatrix_mlx_tsqr_top_qty(factor, head_stack)
  coef <- matrix(NA_real_, nrow = p, ncol = ncol(y_mat))
  if (rank > 0L) {
    r_top <- .amatrix_mlx_tsqr_r(factor)[seq_len(rank), seq_len(rank), drop = FALSE]
    qty_top <- top_qty[seq_len(rank), , drop = FALSE]
    coef[seq_len(rank), ] <- amatrix_mlx_solve_triangular(r_top, qty_top, upper = TRUE)
  }
  coef
}

amatrix_mlx_tsqr_solve <- function(factor, b = NULL, tol = 1e-07) {
  source_dim <- factor$source_dim
  p <- source_dim[[2]]
  rank <- as.integer(factor$rank)

  if (is.null(b)) {
    if (source_dim[[1]] != source_dim[[2]]) {
      stop("only square matrices can be inverted", call. = FALSE)
    }
    b <- diag(p)
  } else {
    b <- as.matrix(b)
  }

  if (rank < p) {
    stop("singular matrix 'a' in solve", call. = FALSE)
  }

  amatrix_mlx_tsqr_coef(factor, b)
}

amatrix_mlx_tsqr_fitted <- function(factor, y, k = NULL) {
  y_mat <- as.matrix(y)
  qty <- amatrix_mlx_tsqr_qty(factor, y_mat)
  if (is.null(k)) {
    k <- factor$rank
  }
  if (k <= 0L) {
    return(matrix(0, nrow = factor$source_dim[[1]], ncol = ncol(y_mat)))
  }
  qty_trunc <- qty
  if (k < nrow(qty_trunc)) {
    qty_trunc[(k + 1L):nrow(qty_trunc), ] <- 0
  }
  amatrix_mlx_tsqr_qy(factor, qty_trunc)
}

amatrix_mlx_tsqr_resid <- function(factor, y) {
  y_mat <- as.matrix(y)
  y_mat - amatrix_mlx_tsqr_fitted(factor, y_mat)
}

amatrix_mlx_tsqr_q <- function(factor, complete = FALSE) {
  n <- factor$source_dim[[1]]
  p <- factor$source_dim[[2]]
  seed <- if (isTRUE(complete)) {
    diag(n)
  } else {
    rbind(diag(p), matrix(0, nrow = n - p, ncol = p))
  }
  amatrix_mlx_tsqr_qy(factor, seed)
}

amatrix_mlx_qr <- function(x) {
  x_mat <- as.matrix(x)
  if (!is.double(x_mat)) {
    storage.mode(x_mat) <- "double"
  }
  helper_mode <- .amatrix_mlx_qr_helper_mode()
  if (identical(helper_mode, "compact") && .amatrix_mlx_qr_use_tsqr(x_mat)) {
    factor <- .amatrix_mlx_tsqr_block_factor(x_mat)
    return(list(
      representation = "mlx_compact_qr",
      r_key = factor$top_r_key,
      rank = factor$rank,
      factor = factor,
      factor_source = "tsqr_blocked",
      backend_ops = "mlx"
    ))
  }

  qr_raw <- .amatrix_mlx_qr_explicit(
    x_mat,
    include_factor = FALSE,
    lazy_factor = identical(helper_mode, "compact")
  )
  qr_raw$representation <- if (identical(helper_mode, "compact")) "mlx_compact_qr" else "explicit_qr"
  qr_raw
}

.amatrix_mlx_qr_helper_mode <- function() {
  mode <- getOption("amatrix.mlx.qr_helper_mode", "native")
  match.arg(mode, c("native", "compact"))
}

amatrix_mlx_solve_triangular <- function(a, b, upper = TRUE) {
  a_mat <- as.matrix(a)
  b_mat <- as.matrix(b)

  if (!is.double(a_mat)) {
    storage.mode(a_mat) <- "double"
  }
  if (!is.double(b_mat)) {
    storage.mode(b_mat) <- "double"
  }

  .Call("amatrix_mlx_solve_triangular_bridge", a_mat, b_mat, as.logical(upper))
}

amatrix_mlx_qr_qty_key <- function(q_key, y) {
  y_mat <- as.matrix(y)
  if (!is.double(y_mat)) {
    storage.mode(y_mat) <- "double"
  }
  .Call("amatrix_mlx_qr_qty_key_bridge", as.character(q_key), y_mat)
}

amatrix_mlx_qr_qy_key <- function(q_key, y) {
  y_mat <- as.matrix(y)
  if (!is.double(y_mat)) {
    storage.mode(y_mat) <- "double"
  }
  .Call("amatrix_mlx_qr_qy_key_bridge", as.character(q_key), y_mat)
}

amatrix_mlx_qr_coef_key <- function(q_key, r, y) {
  r_mat <- as.matrix(r)
  y_mat <- as.matrix(y)

  if (!is.double(r_mat)) {
    storage.mode(r_mat) <- "double"
  }
  if (!is.double(y_mat)) {
    storage.mode(y_mat) <- "double"
  }

  .Call("amatrix_mlx_qr_coef_key_bridge", as.character(q_key), r_mat, y_mat)
}

amatrix_mlx_tsqr_coef_key <- function(q_keys, block_rows, top_q_key, r, y) {
  r_mat <- as.matrix(r)
  y_mat <- as.matrix(y)

  if (!is.double(r_mat)) {
    storage.mode(r_mat) <- "double"
  }
  if (!is.double(y_mat)) {
    storage.mode(y_mat) <- "double"
  }

  .Call(
    "amatrix_mlx_tsqr_coef_key_bridge",
    as.character(q_keys),
    as.integer(block_rows),
    as.character(top_q_key),
    r_mat,
    y_mat
  )
}

amatrix_mlx_qr_qty <- function(q, y) {
  if (is.character(q) && length(q) == 1L) {
    return(amatrix_mlx_qr_qty_key(q, y))
  }
  amatrix_mlx_crossprod(q, y)
}

amatrix_mlx_qr_qy <- function(q, y) {
  if (is.character(q) && length(q) == 1L) {
    return(amatrix_mlx_qr_qy_key(q, y))
  }
  amatrix_mlx_matmul(q, y)
}

amatrix_mlx_qr_coef <- function(q, r, y, rank = NULL) {
  r_mat <- as.matrix(r)
  y_mat <- as.matrix(y)
  p <- ncol(r_mat)
  rank <- if (is.null(rank)) p else as.integer(rank)
  if (is.character(q) && length(q) == 1L && identical(rank, p)) {
    return(amatrix_mlx_qr_coef_key(q, r_mat, y_mat))
  }
  q_mat <- as.matrix(q)
  qty <- amatrix_mlx_qr_qty(q_mat, y_mat)
  coef <- matrix(NA_real_, nrow = p, ncol = ncol(y_mat))

  if (rank > 0L) {
    r_top <- r_mat[seq_len(rank), seq_len(rank), drop = FALSE]
    qty_top <- qty[seq_len(rank), , drop = FALSE]
    coef[seq_len(rank), ] <- amatrix_mlx_solve_triangular(r_top, qty_top, upper = TRUE)
  }

  coef
}

amatrix_mlx_qr_fitted <- function(q, y, rank = NULL) {
  q_mat <- if (is.character(q) && length(q) == 1L) NULL else as.matrix(q)
  y_mat <- as.matrix(y)
  if (is.null(q_mat) && is.null(rank)) {
    stop("rank must be supplied when q is an MLX resident key")
  }
  p <- if (is.null(q_mat)) ncol(y_mat) else ncol(q_mat)
  rank <- if (is.null(rank)) p else as.integer(rank)
  qty <- amatrix_mlx_qr_qty(if (is.null(q_mat)) q else q_mat, y)

  if (rank <= 0L) {
    return(matrix(0, nrow = if (is.null(q_mat)) nrow(y_mat) else nrow(q_mat), ncol = ncol(y_mat)))
  }

  if (is.character(q) && length(q) == 1L && is.null(q_mat) && identical(rank, p)) {
    return(amatrix_mlx_qr_qy(q, qty))
  }

  amatrix_mlx_qr_qy(q_mat[, seq_len(rank), drop = FALSE], qty[seq_len(rank), , drop = FALSE])
}

amatrix_mlx_qr_resid <- function(q, y, rank = NULL) {
  y_mat <- as.matrix(y)
  y_mat - amatrix_mlx_qr_fitted(q, y_mat, rank = rank)
}

amatrix_mlx_resident_has <- function(key) {
  .Call("amatrix_mlx_resident_has_bridge", as.character(key))
}

amatrix_mlx_resident_store <- function(key, x) {
  if (isS4(x) && identical(class(x)[[1L]], "dgeMatrix")) {
    return(invisible(.Call("amatrix_mlx_resident_store_bridge", as.character(key), x)))
  }
  x_mat <- as.matrix(x)
  if (!is.double(x_mat)) {
    storage.mode(x_mat) <- "double"
  }
  invisible(.Call("amatrix_mlx_resident_store_bridge", as.character(key), x_mat))
}

amatrix_mlx_resident_drop <- function(key) {
  invisible(.Call("amatrix_mlx_resident_drop_bridge", as.character(key)))
}

amatrix_mlx_resident_materialize <- function(key) {
  .Call("amatrix_mlx_resident_materialize_bridge", as.character(key))
}

amatrix_mlx_transpose_resident <- function(x_key, out_key) {
  invisible(.Call("amatrix_mlx_transpose_resident_bridge", as.character(x_key), as.character(out_key)))
}

amatrix_mlx_matmul_resident <- function(x_key, y_key, out_key, defer = FALSE) {
  .Call("amatrix_mlx_matmul_resident_bridge", as.character(x_key), as.character(y_key), as.character(out_key), defer)
}

amatrix_mlx_matmul_resident_host <- function(x_key, y) {
  y_mat <- as.matrix(y)
  if (!is.double(y_mat)) {
    storage.mode(y_mat) <- "double"
  }
  .Call("amatrix_mlx_matmul_resident_host_bridge", as.character(x_key), y_mat)
}

amatrix_mlx_crossprod_resident <- function(x_key, y_key = NULL, out_key, defer = FALSE) {
  rhs_key <- if (is.null(y_key)) NULL else as.character(y_key)
  .Call("amatrix_mlx_crossprod_resident_bridge", as.character(x_key), rhs_key, as.character(out_key), defer)
}

amatrix_mlx_tcrossprod_resident <- function(x_key, y_key = NULL, out_key, defer = FALSE) {
  rhs_key <- if (is.null(y_key)) NULL else as.character(y_key)
  .Call("amatrix_mlx_tcrossprod_resident_bridge", as.character(x_key), rhs_key, as.character(out_key), defer)
}

amatrix_mlx_qr_Q_resident <- function(x_key, q_out_key) {
  invisible(.Call("amatrix_mlx_qr_Q_resident_bridge",
                  as.character(x_key), as.character(q_out_key)))
}

# ts_svd: QR on CPU + two GPU matmuls for tall-skinny matrices.
# For A [m×n] with m >> n, QR→SVD(R) reduces the problem to an n×n SVD on CPU:
#   A = Q R  (CPU QR, Q [m×n])
#   SVD(R)   (CPU, R is n×n)
#   U = Q U_R  (GPU matmul, result [m×k])
# This avoids sending a large [m×n] matrix through mlx_linalg_svd and returns
# the back-transform matmul to the GPU where it scales well.
amatrix_mlx_ts_svd <- function(x, nu, nv) {
  mat <- as.matrix(x)
  if (!is.double(mat)) storage.mode(mat) <- "double"
  m <- nrow(mat); n <- ncol(mat); k <- min(m, n)
  # Step 1: thin QR on CPU
  Q <- qr.Q(qr(mat))          # m×k orthonormal
  storage.mode(Q) <- "double"
  # Step 2: B = Q^T A  [k×n] on GPU
  B <- .Call("amatrix_mlx_crossprod_bridge", Q, mat, PACKAGE = "amatrix.mlx")
  # Step 3: exact SVD of small B on CPU
  nu_eff <- min(as.integer(nu), k)
  nv_eff <- min(as.integer(nv), k)
  sv_B <- base::svd(B, nu = nu_eff, nv = nv_eff)
  # Step 4: U = Q * U_B  [m×nu_eff] on GPU
  U_B <- sv_B$u
  storage.mode(U_B) <- "double"
  U <- .Call("amatrix_mlx_matmul_bridge", Q, U_B, PACKAGE = "amatrix.mlx")
  list(u = U, d = sv_B$d, v = sv_B$v)
}

amatrix_mlx_svd <- function(x, nu, nv) {
  x_mat <- as.matrix(x)
  if (!is.double(x_mat)) storage.mode(x_mat) <- "double"
  if (.amatrix_mlx_spectral_safe_mode()) {
    return(.amatrix_mlx_spectral_fallback(x_mat, method = "svd", nu = nu, nv = nv))
  }
  m <- nrow(x_mat); n <- ncol(x_mat)
  # Route tall-skinny matrices (aspect ratio > 4, narrow dim ≤ 512) to ts_svd.
  # For m >> n, QR→SVD(R) reduces the SVD from O(mn²) to O(n³) on CPU plus
  # two GPU matmuls — significantly cheaper than full mlx_linalg_svd.
  ts_max_n <- getOption("amatrix.mlx.ts_svd_max_n", 512L)
  if (m > 4L * n && n <= ts_max_n) {
    return(amatrix_mlx_ts_svd(x_mat, nu = nu, nv = nv))
  }
  .Call("amatrix_mlx_svd_bridge", x_mat, as.integer(nu), as.integer(nv))
}

amatrix_mlx_rowSums_resident <- function(x_key, na.rm = FALSE, dims = 1L) {
  if (!identical(dims, 1L) && !identical(dims, 1)) {
    return(base::rowSums(amatrix_mlx_resident_materialize(x_key), na.rm = na.rm, dims = dims))
  }
  .Call(amatrix_mlx_sum_axis_resident_bridge, as.character(x_key), 1L, na.rm)
}

amatrix_mlx_colSums_resident <- function(x_key, na.rm = FALSE, dims = 1L) {
  if (!identical(dims, 1L) && !identical(dims, 1)) {
    return(base::colSums(amatrix_mlx_resident_materialize(x_key), na.rm = na.rm, dims = dims))
  }
  .Call(amatrix_mlx_sum_axis_resident_bridge, as.character(x_key), 0L, na.rm)
}

# Factoring a square system on the host and applying its inverse by GEMM
# pays off only with many RHS columns. Ordinary solves use pivoted LAPACK.
.amatrix_mlx_wide_solve <- function(n, p) {
  n >= 256L && !is.na(p) && p >= max(4096, 3.5 * n)
}

amatrix_mlx_solve_resident <- function(a_key, b_key = NULL, out_key) {
  amatrix_mlx_solve_host_resident(amatrix_mlx_resident_materialize(a_key), b_key, out_key)
}

amatrix_mlx_solve_host_resident <- function(a, b_key, out_key) {
  if (!is.null(b_key)) {
    rhs_dim <- .Call("amatrix_mlx_resident_dim_bridge", as.character(b_key),
                     PACKAGE = "amatrix.mlx")
    if (nrow(a) != rhs_dim[1]) stop("incompatible right hand side", call. = FALSE)
    if (.amatrix_mlx_wide_solve(nrow(a), rhs_dim[2])) {
      # The bridge factors the original double coefficients with pivoting.
      # Rejected systems fall through to the caller's double host solve.
      done <- FALSE
      on.exit(if (!done) amatrix_mlx_resident_drop(out_key), add = TRUE)
      value <- .Call("amatrix_mlx_wide_solve_bridge", a, as.character(b_key),
                     as.character(out_key), PACKAGE = "amatrix.mlx")
      done <- TRUE
      return(value)
    }
  }
  a <- as.matrix(a)
  value <- if (is.null(b_key)) base::solve(a) else
    base::solve(a, amatrix_mlx_resident_materialize(b_key))
  amatrix_mlx_resident_store(out_key, value)
  value
}

amatrix_mlx_chol_resident <- function(x_key, out_key) {
  x <- amatrix_mlx_resident_materialize(x_key)
  value <- .Call("amatrix_mlx_chol_factor_bridge", x, PACKAGE = "amatrix.mlx")
  amatrix_mlx_resident_store(out_key, value)
  value
}

# GPU-accelerated triangular solve for am_chol_solve: two trsm calls on the
# cached upper-triangular R factor.  Both calls stay on the MLX GPU stream.
amatrix_mlx_chol_solve_factor <- function(R, B) {
  R_mat <- as.matrix(R)
  B_mat <- as.matrix(B)
  storage.mode(R_mat) <- "double"
  storage.mode(B_mat) <- "double"
  # forward substitution: L z = B  where L = R^T
  Rt <- t(R_mat)
  z <- .Call("amatrix_mlx_solve_triangular_bridge", Rt, B_mat, FALSE,
             PACKAGE = "amatrix.mlx")
  # backward substitution: R x = z
  .Call("amatrix_mlx_solve_triangular_bridge", R_mat, z, TRUE,
        PACKAGE = "amatrix.mlx")
}

amatrix_mlx_scatter_mean <- function(x_key, labels, K) {
  .Call("amatrix_mlx_scatter_mean_bridge",
        as.character(x_key), as.integer(labels), as.integer(K),
        PACKAGE = "amatrix.mlx")
}

amatrix_mlx_segment_sum <- function(x_key, labels, K, out_key) {
  .Call("amatrix_mlx_segment_sum_bridge",
        as.character(x_key), as.integer(labels), as.integer(K),
        as.character(out_key), PACKAGE = "amatrix.mlx")
}

amatrix_mlx_segment_mean <- function(x_key, labels, K, out_key) {
  .Call("amatrix_mlx_segment_mean_bridge",
        as.character(x_key), as.integer(labels), as.integer(K),
        as.character(out_key), PACKAGE = "amatrix.mlx")
}

amatrix_mlx_addmm <- function(a_key, b_r, c_r, alpha, beta, out_key) {
  .Call("amatrix_mlx_addmm_bridge",
        as.character(a_key), b_r, c_r,
        as.double(alpha)[1L], as.double(beta)[1L],
        as.character(out_key), PACKAGE = "amatrix.mlx")
}

amatrix_mlx_argreduce <- function(x_key, axis, is_max) {
  .Call("amatrix_mlx_argreduce_bridge",
        as.character(x_key), as.integer(axis), as.logical(is_max),
        PACKAGE = "amatrix.mlx")
}

amatrix_mlx_broadcast_ewise_resident <- function(lhs_key, v, margin, op, out_key,
                                                  defer = FALSE) {
  .Call(amatrix_mlx_broadcast_ewise_resident_bridge,
        as.character(lhs_key), as.double(v), as.integer(margin),
        as.character(op), as.character(out_key), defer)
}

amatrix_mlx_rowSums_resident_key <- function(x_key, out_key, na.rm = FALSE, dims = 1L) {
  if (!identical(dims, 1L) && !identical(dims, 1)) stop("invalid 'dims'")
  .Call(amatrix_mlx_sum_axis_resident_key_bridge,
        as.character(x_key), 1L, as.character(out_key), na.rm)
  invisible(NULL)
}

amatrix_mlx_colSums_resident_key <- function(x_key, out_key, na.rm = FALSE, dims = 1L) {
  if (!identical(dims, 1L) && !identical(dims, 1)) stop("invalid 'dims'")
  .Call(amatrix_mlx_sum_axis_resident_key_bridge,
        as.character(x_key), 0L, as.character(out_key), na.rm)
  invisible(NULL)
}

amatrix_mlx_broadcast_ewise_resident_inplace <- function(lhs_key, v, margin, op) {
  amatrix_mlx_broadcast_ewise_resident(lhs_key, v, margin, op, lhs_key, defer = TRUE)
  invisible(NULL)
}

amatrix_mlx_broadcast_ewise_resident_inplace_key <- function(lhs_key, v_key, margin, op) {
  .Call(amatrix_mlx_broadcast_ewise_resident_inplace_key_bridge,
        as.character(lhs_key), as.character(v_key),
        as.integer(margin), as.character(op))
  invisible(NULL)
}

amatrix_mlx_ewise_resident <- function(lhs_key, rhs, op, out_key, defer = FALSE) {
  rhs_arg <- rhs
  if (is.character(rhs_arg)) {
    rhs_arg <- as.character(rhs_arg)
  } else if (is.numeric(rhs_arg) && length(rhs_arg) == 1L) {
    rhs_arg <- as.double(rhs_arg)
  } else if (!is.null(rhs_arg)) {
    stop("rhs must be NULL, a resident key, or a numeric scalar")
  }

  .Call("amatrix_mlx_ewise_resident_bridge", as.character(lhs_key), rhs_arg, as.character(op), as.character(out_key), defer)
}

.amatrix_mlx_product_thresholds <- function() {
  # Match MLX_PARALLEL_COPY and copy_parts() in the native bridge.
  parallel_upload <- startsWith(R.version$platform, "aarch64-apple-darwin") &&
    is.na(Sys.getenv("_R_CHECK_LIMIT_CORES_", unset = NA_character_))
  gram_min_dim <- if (parallel_upload) 1152L else 1408L
  list(
    parallel_upload = parallel_upload,
    matmul_min_dim = getOption("amatrix.mlx.matmul_min_dim", 512L),
    crossprod_min_dim = getOption("amatrix.mlx.crossprod_min_dim", gram_min_dim),
    tcrossprod_min_dim = getOption("amatrix.mlx.tcrossprod_min_dim", gram_min_dim),
    qr_min_dim = getOption("amatrix.mlx.qr_min_dim", 256L),
    svd_min_dim = getOption("amatrix.mlx.svd_min_dim", 512L),
    rsvd_min_dim = getOption("amatrix.mlx.rsvd_min_dim", 512L),
    covariance_min_dim = getOption("amatrix.mlx.covariance_min_dim", 512L),
    chol_min_dim = getOption("amatrix.mlx.chol_min_dim", 512L),
    solve_min_dim = getOption("amatrix.mlx.solve_min_dim", 256L),
    sinkhorn_min_dim = getOption("amatrix.mlx.sinkhorn_min_dim", 512L),
    ewise_min_dim = getOption("amatrix.mlx.ewise_min_dim", 512L)
  )
}

.amatrix_mlx_forced_available <- function() {
  isTRUE(getOption("amatrix.mlx.available", FALSE))
}

.amatrix_mlx_meets_threshold <- function(x, threshold) {
  dims <- dim(x)
  !is.null(dims) && length(dims) == 2L && max(dims) >= threshold
}

amatrix_mlx_rsvd <- function(x, k, n_oversamples = 10L, n_iter = 2L) {
  if (.amatrix_mlx_spectral_safe_mode()) {
    return(.amatrix_mlx_spectral_fallback(
      x,
      method = "rsvd",
      k = k,
      n_oversamples = n_oversamples,
      n_iter = n_iter
    ))
  }

  engine <- getOption("amatrix.mlx.rsvd.engine", "resident")
  if (!identical(engine, "native")) {
    return(amatrix_mlx_rsvd_resident(
      x,
      k = k,
      n_oversamples = n_oversamples,
      n_iter = n_iter
    ))
  }

  mat <- if (is(x, "adgeMatrix")) as.matrix(x) else x
  .Call("amatrix_mlx_rsvd_bridge",
        mat,
        as.integer(k),
        as.integer(n_oversamples),
        as.integer(n_iter))
}

amatrix_mlx_rsvd_resident <- function(x, k, n_oversamples = 10L, n_iter = 2L) {
  mat <- if (is(x, "adgeMatrix")) as.matrix(x) else as.matrix(x)
  if (!is.double(mat)) {
    storage.mode(mat) <- "double"
  }

  m <- nrow(mat)
  n <- ncol(mat)
  p <- min(as.integer(k) + as.integer(n_oversamples), m, n)
  k_eff <- min(as.integer(k), p)

  x_am <- if (is(x, "adgeMatrix") &&
              identical(x@preferred_backend, "mlx") &&
              identical(x@precision, "fast")) {
    x
  } else {
    amatrix::adgeMatrix(mat, preferred_backend = "mlx", precision = "fast")
  }

  release_plan <- get(".amatrix_release_product_plan", envir = asNamespace("amatrix"), inherits = FALSE)
  left_plan <- tryCatch(
    amatrix::amatrix_compile_product(x_am, op = "matmul", backend = "mlx", precision = "fast"),
    error = function(e) NULL
  )
  right_plan <- tryCatch(
    amatrix::amatrix_compile_product(x_am, op = "crossprod", backend = "mlx", precision = "fast"),
    error = function(e) NULL
  )
  on.exit(try(release_plan(left_plan), silent = TRUE), add = TRUE)
  on.exit(try(release_plan(right_plan), silent = TRUE), add = TRUE)

  left_apply <- function(rhs) {
    if (inherits(left_plan, "am_product_plan")) {
      return(as.matrix(left_plan(rhs)))
    }
    amatrix_mlx_matmul(mat, rhs)
  }
  right_apply <- function(rhs) {
    if (inherits(right_plan, "am_product_plan")) {
      return(as.matrix(right_plan(rhs)))
    }
    amatrix_mlx_crossprod(mat, y = rhs)
  }

  Omega <- matrix(stats::rnorm(n * p), nrow = n, ncol = p)
  storage.mode(Omega) <- "double"
  Q <- qr.Q(qr(left_apply(Omega)))
  storage.mode(Q) <- "double"

  if (n_iter > 0L) {
    for (idx in seq_len(as.integer(n_iter))) {
      Z <- right_apply(Q)
      Q <- qr.Q(qr(Z))
      storage.mode(Q) <- "double"
      Y <- left_apply(Q)
      Q <- qr.Q(qr(Y))
      storage.mode(Q) <- "double"
    }
  }

  # B = t(Q) %*% A, computed as t(A^T %*% Q) through the resident A^T product.
  B <- t(right_apply(Q))
  svd_B <- base::svd(B, nu = k_eff, nv = k_eff)
  U_B <- svd_B$u[, seq_len(k_eff), drop = FALSE]
  storage.mode(U_B) <- "double"
  U <- amatrix_mlx_matmul(Q, U_B)

  list(
    u = U,
    d = svd_B$d[seq_len(k_eff)],
    v = svd_B$v[, seq_len(k_eff), drop = FALSE],
    iter = as.integer(n_iter),
    mprod = as.integer(2L * as.integer(n_iter) + 2L)
  )
}

amatrix_mlx_eigh <- function(x) {
  mat <- if (is(x, "adgeMatrix") || is(x, "dgeMatrix")) as.matrix(x) else x
  storage.mode(mat) <- "double"
  .Call("amatrix_mlx_eigh_bridge", mat, PACKAGE = "amatrix.mlx")
}

amatrix_mlx_covariance <- function(x, center = TRUE, denom) {
  mat <- as.matrix(x)
  if (!is.double(mat)) storage.mode(mat) <- "double"
  .Call("amatrix_mlx_covariance_bridge",
        mat,
        as.logical(center),
        as.double(denom),
        PACKAGE = "amatrix.mlx")
}

amatrix_mlx_backend <- function() {
  cpu <- amatrix:::.amatrix_cpu_backend()
  capabilities <- amatrix_mlx_capabilities()
  features <- amatrix_mlx_features()
  precision_modes <- amatrix_mlx_precision_modes()
  thresholds <- .amatrix_mlx_product_thresholds()
  sparse_min_nnz <- c(amatrix.mlx.spmv_min_nnz = Inf,
                      amatrix.mlx.spmm_min_nnz = Inf)
  backend <- list(
    capabilities = function() {
      capabilities
    },
    features = function() {
      features
    },
    precision_modes = function() {
      precision_modes
    },
    available = function() {
      amatrix_mlx_is_available()
    },
    execution_device = function(op, path) {
      if (op == "spmm") {
        if (path == "cold") return("cpu")
        gpu <- .Call(amatrix_mlx_last_spmm_gpu_bridge)
        return(if (isTRUE(gpu)) "gpu" else if (isFALSE(gpu)) "fallback" else "unknown")
      }
      # MLX has no GPU kernel for these. The bridges always use its CPU stream.
      # A tall SVD mixes both devices, so "svd" stays unknown.
      if (op %in% c("chol", "qr", "eigen")) return("cpu")
      if (op %in% c("rowSums", "colSums")) {
        gpu <- .Call(amatrix_mlx_last_axis_gpu_bridge)
        return(if (isTRUE(gpu)) "gpu" else if (isFALSE(gpu)) "cpu" else "unknown")
      }
      # These bridges stop if there is no GPU stream, so a result came from it.
      if (op %in% c("matmul", "crossprod", "tcrossprod", "covariance") ||
          (path == "resident" && op %in% c(
            "ewise", "broadcast_ewise", "addmm", "sinkhorn", "segment_sum", "segment_mean",
            "scatter_mean", "rowMeans", "colMeans",
            "rowargmax", "rowargmin", "colargmax", "colargmin"
          ))) return("gpu")
      "unknown"
    },
    supports = function(op, x, y = NULL, ignore_size = FALSE) {
      # ── Sparse SpMM path ─────────────────────────────────────────────────
      if (is(x, "adgCMatrix")) {
        if (!(op %in% c("matmul", "crossprod", "tcrossprod"))) return(FALSE)
        if (op %in% c("crossprod", "tcrossprod") && is.null(y)) return(FALSE)
        nnz <- length(x@x)
        rhs_width <- .amatrix_mlx_rhs_width(y, op)
        idx <- if (!is.na(rhs_width) && rhs_width <= 1L) 1L else 2L
        min_nnz <- getOption(names(sparse_min_nnz)[idx], sparse_min_nnz[[idx]])
        return((ignore_size && is.finite(min_nnz)) || nnz >= min_nnz)
      }

      if (!is(x, "adgeMatrix") || !(op %in% capabilities)) {
        return(FALSE)
      }

      if (!(x@precision %in% precision_modes)) {
        return(FALSE)
      }

      # Required execution can bypass cost estimates, never shape checks.
      if (ignore_size && op %in% c("matmul", "crossprod", "tcrossprod", "ewise",
                                  "broadcast_ewise", "rowSums", "colSums"))
        return(all(dim(x) > 0L))
      # Test and benchmarking workflows use the availability override to force
      # MLX dispatch below the normal size thresholds.
      if (.amatrix_mlx_forced_available()) {
        return(TRUE)
      }

      if (identical(op, "matmul")) {
        return(.amatrix_mlx_meets_threshold(x, thresholds$matmul_min_dim))
      }

      if (identical(op, "crossprod")) {
        return(.amatrix_mlx_meets_threshold(x, thresholds$crossprod_min_dim))
      }

      if (identical(op, "tcrossprod")) {
        return(.amatrix_mlx_meets_threshold(x, thresholds$tcrossprod_min_dim))
      }

      if (identical(op, "qr")) {
        return(.amatrix_mlx_meets_threshold(x, thresholds$qr_min_dim))
      }

      if (identical(op, "eigen")) {
        dims <- dim(x)
        return(!is.null(dims) && length(dims) == 2L && dims[1L] == dims[2L] &&
               dims[1L] >= getOption("amatrix.mlx.eigen_min_dim", 200L))
      }

      if (identical(op, "broadcast_ewise") || identical(op, "ewise")) {
        return(.amatrix_mlx_meets_threshold(x, thresholds$ewise_min_dim))
      }

      if (identical(op, "svd")) {
        return(.amatrix_mlx_meets_threshold(x, thresholds$svd_min_dim))
      }

      if (identical(op, "rsvd")) {
        return(.amatrix_mlx_meets_threshold(x, thresholds$rsvd_min_dim))
      }

      if (identical(op, "covariance")) {
        return(.amatrix_mlx_meets_threshold(x, thresholds$covariance_min_dim))
      }

      if (identical(op, "chol")) {
        return(.amatrix_mlx_meets_threshold(x, thresholds$chol_min_dim))
      }

      if (identical(op, "solve")) {
        return((inherits(y, "dgeMatrix") || (is.matrix(y) && is.numeric(y))) &&
               ncol(x) == nrow(x) && nrow(y) == nrow(x) &&
               .amatrix_mlx_meets_threshold(x, thresholds$solve_min_dim) &&
               .amatrix_mlx_wide_solve(nrow(x), .amatrix_mlx_rhs_width(y)))
      }

      if (op %in% c("rowSums", "colSums")) {
        return(.amatrix_mlx_meets_threshold(x, thresholds$ewise_min_dim))
      }

      if (identical(op, "argmax") || identical(op, "scatter_mean") ||
          identical(op, "segment_sum") || identical(op, "segment_mean")) {
        return(.amatrix_mlx_meets_threshold(x, thresholds$ewise_min_dim))
      }

      # Default: require minimum dimension for any unlisted op
      .amatrix_mlx_meets_threshold(x, thresholds$ewise_min_dim)
    },
    matmul = function(x, y) {
      if (inherits(x, "dgCMatrix"))
        return(amatrix_mlx_spmm(x, y, trans_lhs = FALSE))
      amatrix_mlx_matmul(x, y)
    },
    crossprod = function(x, y = NULL, ...) {
      if (inherits(x, "dgCMatrix")) {
        y_mat <- if (is.matrix(y)) y else as.matrix(y)
        if (!is.double(y_mat)) storage.mode(y_mat) <- "double"
        return(amatrix_mlx_spmm(x, y_mat, trans_lhs = TRUE))
      }
      amatrix_mlx_crossprod(x, y = y)
    },
    tcrossprod = function(x, y = NULL, ...) {
      if (inherits(x, "dgCMatrix")) {
        y_mat <- if (is.matrix(y)) y else as.matrix(y)
        if (!is.double(y_mat)) storage.mode(y_mat) <- "double"
        return(amatrix_mlx_spmm(x, t(y_mat), trans_lhs = FALSE))
      }
      amatrix_mlx_tcrossprod(x, y = y)
    },
    ewise = function(x, lhs, rhs = NULL, op, ...) {
      amatrix_mlx_ewise(lhs = lhs, rhs = rhs, op = op)
    },
    broadcast_ewise = function(x, lhs, v, margin, op, ...) {
      base::sweep(as.matrix(lhs), MARGIN = margin, STATS = v, FUN = op)
    },
    broadcast_ewise_resident = function(lhs_key, v, margin, op, out_key, defer = FALSE) {
      amatrix_mlx_broadcast_ewise_resident(lhs_key, v, margin, op, out_key, defer = defer)
    },
    scatter_mean_resident = function(x_key, labels, K) {
      amatrix_mlx_scatter_mean(x_key, labels, K)
    },
    segment_sum_resident = function(x_key, labels, K, out_key) {
      amatrix_mlx_segment_sum(x_key, labels, K, out_key)
    },
    segment_mean_resident = function(x_key, labels, K, out_key) {
      amatrix_mlx_segment_mean(x_key, labels, K, out_key)
    },
    addmm_resident = function(a_key, b_r, c_r = NULL, alpha = 1.0, beta = 1.0, out_key) {
      amatrix_mlx_addmm(a_key, b_r, c_r, alpha, beta, out_key)
    },
    rowargmax_resident = function(x_key) amatrix_mlx_argreduce(x_key, 1L, TRUE),
    rowargmin_resident = function(x_key) amatrix_mlx_argreduce(x_key, 1L, FALSE),
    colargmax_resident = function(x_key) amatrix_mlx_argreduce(x_key, 0L, TRUE),
    colargmin_resident = function(x_key) amatrix_mlx_argreduce(x_key, 0L, FALSE),
    rowSums = function(x, na.rm = FALSE, dims = 1L) {
      if (!identical(dims, 1L) && !identical(dims, 1)) {
        return(cpu$rowSums(x, na.rm = na.rm, dims = dims))
      }
      amatrix_mlx_axis_sums(x, axis = 1L, na.rm = na.rm)
    },
    colSums = function(x, na.rm = FALSE, dims = 1L) {
      if (!identical(dims, 1L) && !identical(dims, 1)) {
        return(cpu$colSums(x, na.rm = na.rm, dims = dims))
      }
      amatrix_mlx_axis_sums(x, axis = 0L, na.rm = na.rm)
    },
    qr = function(x, ...) {
      amatrix_mlx_qr(x)
    },
    resident_has = function(key) {
      isTRUE(amatrix_mlx_resident_has(key))
    },
    resident_store = function(key, x) {
      amatrix_mlx_resident_store(key, x)
    },
    resident_drop = function(key) {
      amatrix_mlx_resident_drop(key)
    },
    resident_materialize = function(key) {
      amatrix_mlx_resident_materialize(key)
    },
    reusable_view = function(x) {
      inherits(x, c("dgeMatrix", "adgeMatrix")) &&
        .Call("amatrix_mlx_reusable_view_bridge", x@x, x@Dim, PACKAGE = "amatrix.mlx")
    },
    resident_view = function(key, dim) {
      .Call("amatrix_mlx_resident_view_bridge", as.character(key), as.integer(dim))
    },
    transpose_resident = function(x_key, out_key) {
      amatrix_mlx_transpose_resident(x_key, out_key)
    },
    matmul_resident = function(x_key, y_key, out_key, defer = FALSE) {
      amatrix_mlx_matmul_resident(x_key, y_key, out_key, defer = defer)
    },
    matmul_resident_host = function(x_key, y) {
      amatrix_mlx_matmul_resident_host(x_key, y)
    },
    crossprod_resident = function(x_key, y_key = NULL, out_key, defer = FALSE) {
      amatrix_mlx_crossprod_resident(x_key, y_key = y_key, out_key = out_key, defer = defer)
    },
    tcrossprod_resident = function(x_key, y_key = NULL, out_key, defer = FALSE) {
      amatrix_mlx_tcrossprod_resident(x_key, y_key = y_key, out_key = out_key, defer = defer)
    },
    ewise_resident = function(lhs_key, rhs, op, out_key, defer = FALSE) {
      amatrix_mlx_ewise_resident(lhs_key, rhs, op, out_key, defer = defer)
    },
    ewise_resident_left = function(key, scalar, op, out_key, defer = FALSE) {
      amatrix_mlx_ewise_resident(key, scalar, paste0("r", op), out_key, defer = defer)
    },
    rowSums_resident = function(x_key, na.rm = FALSE, dims = 1L) {
      amatrix_mlx_rowSums_resident(x_key, na.rm = na.rm, dims = dims)
    },
    colSums_resident = function(x_key, na.rm = FALSE, dims = 1L) {
      amatrix_mlx_colSums_resident(x_key, na.rm = na.rm, dims = dims)
    },
    mean_omit_resident = function(x_key, margin, empty) {
      .Call(amatrix_mlx_mean_omit_resident_bridge, as.character(x_key),
            2L - margin, empty)
    },
    sinkhorn_steps = function(key, count, eps) {
      .Call("amatrix_mlx_sinkhorn_steps_bridge", as.character(key), as.integer(count),
            as.double(eps), PACKAGE = "amatrix.mlx")
    },
    rowSums_resident_key = function(x_key, out_key, na.rm = FALSE, dims = 1L) {
      amatrix_mlx_rowSums_resident_key(x_key, out_key, na.rm, dims)
    },
    colSums_resident_key = function(x_key, out_key, na.rm = FALSE, dims = 1L) {
      amatrix_mlx_colSums_resident_key(x_key, out_key, na.rm, dims)
    },
    broadcast_ewise_resident_inplace = function(lhs_key, v, margin, op) {
      amatrix_mlx_broadcast_ewise_resident_inplace(lhs_key, v, margin, op)
    },
    broadcast_ewise_resident_inplace_key = function(lhs_key, v_key, margin, op) {
      amatrix_mlx_broadcast_ewise_resident_inplace_key(lhs_key, v_key, margin, op)
    },
    broadcast_ewise_resident_key = function(lhs_key, v_key, margin, op, out_key, defer = FALSE) {
      .Call(amatrix_mlx_broadcast_ewise_resident_bridge,
            as.character(lhs_key), as.character(v_key), as.integer(margin),
            as.character(op), as.character(out_key), defer)
    },
    solve_resident = function(a_key, b_key = NULL, out_key) {
      amatrix_mlx_solve_resident(a_key, b_key = b_key, out_key = out_key)
    },
    solve_host_resident = amatrix_mlx_solve_host_resident,
    chol_resident = function(x_key, out_key) {
      amatrix_mlx_chol_resident(x_key, out_key = out_key)
    },
    qr_Q_resident = function(x_key, q_out_key) {
      amatrix_mlx_qr_Q_resident(x_key, q_out_key)
    },
    chol_solve_factor = function(R, B) {
      amatrix_mlx_chol_solve_factor(R, B)
    },
    svd = function(x, nu, nv, ...) {
      amatrix_mlx_svd(x, nu = nu, nv = nv)
    },
    rsvd = function(x, k, n_oversamples = 10L, n_iter = 2L, ...) {
      amatrix_mlx_rsvd(x, k = k, n_oversamples = n_oversamples, n_iter = n_iter)
    },
    eigen = function(x, symmetric, only.values = FALSE, EISPACK = FALSE) {
      # x is already a host matrix (materialized by amatrix_dispatch_op)
      if (!isTRUE(symmetric)) {
        return(base::eigen(x, symmetric = FALSE, only.values = only.values))
      }
      res <- amatrix_mlx_eigh(x)
      if (isTRUE(only.values)) {
        list(values = res$values, vectors = NULL)
      } else {
        res
      }
    },
    covariance = function(x, center = TRUE, denom) {
      amatrix_mlx_covariance(x, center = center, denom = denom)
    },
    sparse_resident_store = function(key, x_sp) {
      .Call("amatrix_mlx_sparse_store_bridge",
            as.character(key),
            as.double(x_sp@x), as.integer(x_sp@p), as.integer(x_sp@i),
            as.integer(x_sp@Dim),
            PACKAGE = "amatrix.mlx")
      invisible(TRUE)
    },
    sparse_resident_has = function(key) {
      .Call("amatrix_mlx_sparse_has_bridge", as.character(key),
            PACKAGE = "amatrix.mlx")
    },
    sparse_resident_drop = function(key) {
      .Call("amatrix_mlx_sparse_drop_bridge", as.character(key),
            PACKAGE = "amatrix.mlx")
      invisible(TRUE)
    },
    spmm_resident = function(sp_key, B, trans_lhs = FALSE) {
      B_mat <- if (is.matrix(B)) B else as.matrix(B)
      if (!is.double(B_mat)) storage.mode(B_mat) <- "double"
      .Call("amatrix_mlx_spmm_resident_bridge",
            as.character(sp_key), B_mat, as.logical(trans_lhs),
            PACKAGE = "amatrix.mlx")
    },
    spmm_resident_key = function(sp_key, y_key, out_key, trans_lhs = FALSE, defer = FALSE) {
      amatrix_mlx_spmm_resident_key(sp_key, y_key, out_key, trans_lhs = trans_lhs, defer = defer)
    }
  )
  # Publish the same lower bounds used by supports. A positive match
  # still requires full planning, including availability and calibration.
  attr(backend$supports, "amatrix.dense_min_dim") <- list(
    override = quote(amatrix.mlx.available),
    matmul = thresholds$matmul_min_dim,
    crossprod = thresholds$crossprod_min_dim,
    tcrossprod = thresholds$tcrossprod_min_dim,
    ewise = thresholds$ewise_min_dim,
    rowSums = thresholds$ewise_min_dim, colSums = thresholds$ewise_min_dim,
    solve = thresholds$solve_min_dim, solve_rhs = 4096L
  )
  # Cold sparse support is limited to binary products above these bounds.
  attr(backend$supports, "amatrix.sparse_min_nnz") <- sparse_min_nnz
  attr(backend$supports, "amatrix.mlx.managed_upload") <- TRUE
  attr(backend$supports, "amatrix.mlx.parallel_upload") <- thresholds$parallel_upload
  # A replaced availability or precision function invalidates this hint.
  attr(backend, "amatrix.fast_probe") <- list(
    available = backend$available, precision_modes = backend$precision_modes,
    ready = .amatrix_mlx_fast_ready, override = quote(amatrix.mlx.available),
    session = .amatrix_mlx_session
  )
  # A warm coefficient matrix alone does not justify solving a narrow
  # system through float32. Other resident methods retain their own rules.
  backend$supports_resident <- function(op, x, y = NULL) {
    !identical(op, "solve") || backend$supports(op, x, y)
  }
  # An eager host copy needs no transfer. Below this size GPU launch and
  # vector readback cost more than a native pass on Apple Silicon. Leave
  # device-only inputs, explicit policies and live overrides alone.
  attr(backend$supports_resident, "amatrix.cached_margin_max") <- 4096^2
  attr(backend, "amatrix.shared_margin") <- list(
    methods = backend[c("supports_resident", "resident_has", "resident_store",
                        "resident_drop", "rowSums_resident", "colSums_resident",
                        "mean_omit_resident")],
    reduce = function(key, kind, remove, empty) {
      .Call(amatrix_mlx_shared_margin_bridge, key, kind, remove, empty, FALSE)
    },
    reduce_matrix = function(key, kind, remove, empty) {
      .Call(amatrix_mlx_shared_margin_bridge, key, kind, remove, empty, TRUE)
    }
  )
  backend
}

amatrix_mlx_register <- function(overwrite = TRUE) {
  register_backend <- getExportedValue("amatrix", "amatrix_register_backend")
  register_backend("mlx", amatrix_mlx_backend(), overwrite = overwrite)
  invisible("mlx")
}

# ---------------------------------------------------------------------------
# Host-matrix bridge wrapper for the amatrix core package.
#
# Thin wrapper exposing the MLX tcrossprod bridge that amatrix's
# distance/kernel routines (am_dist, am_kernel) call. Exported so core can
# reach it via getExportedValue() instead of calling
# .Call(PACKAGE = "amatrix.mlx") across the package boundary. Pure
# pass-through: argument preparation stays at the call site.
# ---------------------------------------------------------------------------

amatrix_mlx_tcrossprod_host_bridge <- function(x, y) {
  .Call("amatrix_mlx_tcrossprod_bridge", x, y, PACKAGE = "amatrix.mlx")
}
