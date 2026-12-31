.amatrix_next_object_id <- function() .Call(am_object_id, .amatrix_state)

# Short-lived CPU temporaries have no resources to reclaim. Give them a
# private environment, but register cleanup only when a factor is cached
# or a device buffer is bound. The token is an environment so it loses
# identity across serialization, just as R discards registered finalizers.
.amatrix_cleanup_token <- new.env(hash = FALSE, parent = emptyenv())

.amatrix_make_finalizer_env <- function(object_id) {
  e <- new.env(hash = FALSE, parent = emptyenv())
  e$object_id <- object_id
  # Callers have just allocated a new id. A pre-existing device binding
  # belongs to another object. The next upload invalidates this token.
  generation <- .amatrix_state$residency_generation
  if (!is.null(generation)) e$host_only <- generation
  e
}

.amatrix_register_cleanup <- function(x) {
  e <- x@finalizer_env
  if (!identical(e$cleanup_token, .amatrix_cleanup_token)) {
    reg.finalizer(e, .amatrix_finalize_object, onexit = TRUE)
    e$cleanup_token <- .amatrix_cleanup_token
  }
  invisible(NULL)
}

.amatrix_finalize_object <- function(env) {
  oid <- get0("object_id", envir = env, inherits = FALSE)
  if (is.null(oid) || !nzchar(oid)) {
    return(invisible(NULL))
  }
  # Cached factors (chol / QR / XtX / SVD) are keyed by this object's id.
  # Once the object is unreachable no lookup can ever hit them again, so
  # drop them here; otherwise the model cache grows without bound.
  if (length(.amatrix_state$model_cache)) {
    try(.amatrix_cache_invalidate_object(oid), silent = TRUE)
  }
  if (!length(.amatrix_state$residency)) return(invisible(NULL))
  object_key <- paste0("obj:", oid)
  entry <- get0(object_key, envir = .amatrix_state$residency, inherits = FALSE)
  if (is.null(entry)) {
    return(invisible(NULL))
  }
  backend_name <- entry$backend
  resident_key <- entry$resident_key
  if (!.amatrix_forget_binding(object_key, entry)) return(invisible(NULL))
  backend <- tryCatch(
    .amatrix_get_backend(backend_name),
    error = function(e) NULL
  )
  if (!is.null(backend) && .amatrix_backend_residency_capable(backend)) {
    if (isTRUE(entry$sparse) && is.function(backend$sparse_resident_drop)) {
      try(backend$sparse_resident_drop(resident_key), silent = TRUE)
    } else {
      try(backend$resident_drop(resident_key), silent = TRUE)
    }
  } else if (identical(backend_name, "mlx") && requireNamespace("amatrix.mlx", quietly = TRUE)) {
    ns <- asNamespace("amatrix.mlx")
    drop_fun <- tryCatch(
      get(
        if (isTRUE(entry$sparse)) "amatrix_mlx_sparse_drop" else "amatrix_mlx_resident_drop",
        envir = ns,
        inherits = FALSE
      ),
      error = function(e) NULL
    )
    if (!is.null(drop_fun)) {
      try(drop_fun(resident_key), silent = TRUE)
    }
  }
  invisible(NULL)
}

.amatrix_object_key <- function(x) {
  if (!inherits(x, "aMatrix")) {
    return(NULL)
  }

  paste0("obj:", x@object_id)
}

# Return the residency registry entry for x's source (original matrix when x is
# a transposed view). Returns NULL if x has no src_id or if the source is not
# currently in the registry.
.amatrix_src_resident_entry <- function(x) {
  if (!inherits(x, "aMatrix") || !nzchar(x@src_id)) return(NULL)
  get0(paste0("obj:", x@src_id), envir = .amatrix_state$residency, inherits = FALSE)
}

.amatrix_next_resident_key <- function(backend) {
  .amatrix_state$resident_counter <- .amatrix_state$resident_counter + 1
  sprintf("%s:%.0f", backend, .amatrix_state$resident_counter)
}

.amatrix_resident_entry <- function(x) {
  generation <- .amatrix_state$residency_generation
  if (is.null(generation)) return(NULL)
  object_key <- .amatrix_object_key(x)
  if (is.null(object_key)) {
    return(NULL)
  }
  entry <- get0(object_key, envir = .amatrix_state$residency, inherits = FALSE)
  if (is.null(entry)) {
    # A miss stays valid until the next upload, even if unrelated entries
    # are released. The token loses identity across serialization.
    env <- x@finalizer_env
    if (identical(env$object_id, x@object_id)) {
      env$host_only <- generation
    }
  }
  entry
}

# The slot is authoritative for ordinary and read-through vectors. Mutable
# device handles can supersede either, including a previous host download.
.amatrix_host_slot_stale <- function(x) {
  env <- x@finalizer_env
  isTRUE(env$host_deferred) || isTRUE(env$cache_state$modified)
}

.amatrix_is_dead_deferred <- function(x) {
  if (!inherits(x, "adgeMatrix")) {
    return(FALSE)
  }

  fenv <- x@finalizer_env
  if (!isTRUE(fenv$host_deferred) || !is.null(fenv$host_x)) {
    return(FALSE)
  }

  entry <- .amatrix_resident_entry(x)
  if (is.null(entry)) {
    return(TRUE)
  }

  backend <- tryCatch(.amatrix_get_backend(entry$backend), error = function(e) NULL)
  if (is.null(backend) || !is.function(backend$resident_has)) {
    return(TRUE)
  }

  !isTRUE(backend$resident_has(entry$resident_key))
}

.amatrix_dead_deferred_error <- function() {
  stop(
    "deferred adgeMatrix cannot survive serialization (saveRDS/readRDS) without host materialization; GPU resident data is unavailable",
    call. = FALSE
  )
}

# Keep a reverse index of object ids, never the objects or their finalizer
# environments. Looking up the last owner or rotating a key then costs work
# proportional to the number of aliases, independent of other live matrices.
.amatrix_buffer_id <- function(backend, key, sparse) {
  paste0(if (isTRUE(sparse)) "s" else "d", nchar(backend), ":", backend, key)
}

# Remove one binding. TRUE means the caller now owns the last reference.
.amatrix_forget_binding <- function(object_key, entry) {
  owners <- .amatrix_state$resident_owners
  id <- .amatrix_buffer_id(entry$backend, entry$resident_key, entry$sparse)
  keys <- owners[[id]]
  rest <- keys[keys != object_key]
  rm(list = object_key, envir = .amatrix_state$residency)
  # Check for an empty registry on removal, not on every host operation.
  if (!length(.amatrix_state$residency)) .amatrix_state$residency_generation <- NULL
  if (length(rest)) {
    owners[[id]] <- rest
    return(FALSE)
  }
  if (length(keys)) rm(list = id, envir = owners)
  TRUE
}

# Benchmark workers also need to forget keys they have already dropped.
.amatrix_drop_resident_binding <- function(x) {
  entry <- .amatrix_resident_entry(x)
  if (is.null(entry)) return(invisible(FALSE))
  .amatrix_forget_binding(.amatrix_object_key(x), entry)
  invisible(TRUE)
}

.amatrix_bind_resident <- function(x, backend, resident_key, sparse = FALSE) {
  object_key <- .amatrix_object_key(x)
  if (is.null(object_key)) {
    return(x)
  }

  # Do not drop the prior key while another Matrix still uses it.
  prev <- get0(object_key, envir = .amatrix_state$residency, inherits = FALSE)
  id <- .amatrix_buffer_id(backend, resident_key, sparse)
  owners <- .amatrix_state$resident_owners
  if (is.null(prev) || !identical(prev$backend, backend) ||
      !identical(prev$resident_key, resident_key) ||
      !identical(isTRUE(prev$sparse), isTRUE(sparse))) {
    if (!is.null(prev) && .amatrix_forget_binding(object_key, prev)) {
      .amatrix_release_resident_key(prev$backend, prev$resident_key, sparse = prev$sparse)
    }
    owners[[id]] <- c(owners[[id]], object_key)
  }

  # Store cache_state (a forward-only child env), NOT finalizer_env itself —
  # a direct ref to finalizer_env would form a cycle that prevents GC from
  # firing its finalizer, leaking residency entries.
  .amatrix_register_cleanup(x)
  cache_state <- NULL
  if (inherits(x, "adgeMatrix")) {
    e <- x@finalizer_env
    if (is.null(e$cache_state)) {
      e$cache_state <- new.env(hash = FALSE, parent = emptyenv())
    }
    cache_state <- e$cache_state
    # The registry already interns this key. Keep only its name for
    # checking eager host copies, never a reference to a device or owner.
    cache_state$registry_key <- as.name(object_key)
  }
  # Invalidate all cached misses before a new binding becomes visible.
  # Another copy can have the same object id and a different environment.
  generation <- new.env(hash = FALSE, parent = emptyenv())
  .amatrix_state$residency_generation <- generation
  assign(
    object_key,
    list(
      backend = backend,
      resident_key = resident_key,
      sparse = isTRUE(sparse),
      cache_state = cache_state
    ),
    envir = .amatrix_state$residency
  )
  # A finalizer may have released the last prior key during allocation.
  if (is.null(.amatrix_state$residency_generation))
    .amatrix_state$residency_generation <- generation

  if (inherits(x, "adgeMatrix") && !isTRUE(sparse) && !isTRUE(x@finalizer_env$host_deferred)) {
    cache_state$host_cache_valid <- TRUE
  }

  x
}

.amatrix_update_resident_aliases <- function(backend, old_key, new_key = NULL, sparse = FALSE) {
  owners <- .amatrix_state$resident_owners
  id <- .amatrix_buffer_id(backend, old_key, sparse)
  keys <- owners[[id]]
  if (!length(keys)) return(0L)
  rotate <- !is.null(new_key) && !identical(new_key, old_key)
  if (rotate) {
    next_id <- .amatrix_buffer_id(backend, new_key, sparse)
    owners[[next_id]] <- c(owners[[next_id]], keys)
    rm(list = id, envir = owners)
  }
  registry <- .amatrix_state$residency
  for (key in keys) {
    entry <- registry[[key]]
    if (rotate) {
      entry$resident_key <- new_key
      registry[[key]] <- entry
    }
    cs <- entry$cache_state
    if (is.environment(cs)) {
      cs$host_cache_valid <- FALSE
      cs$modified <- TRUE
    }
    if (length(.amatrix_state$model_cache))
      .amatrix_cache_invalidate_object(substring(key, 5L))
  }
  length(keys)
}

.amatrix_release_resident <- function(x, keep_view = FALSE) {
  if (!inherits(x, "aMatrix")) {
    return(invisible(FALSE))
  }

  entry <- .amatrix_resident_entry(x)
  if (is.null(entry)) {
    return(invisible(FALSE))
  }

  # Keep the binding live if a required download fails. An in-place
  # operation can make even an initially eager object's host slot stale.
  if (inherits(x, "adgeMatrix")) {
    fenv <- x@finalizer_env
    if (isTRUE(fenv$cache_state$modified) ||
        (isTRUE(fenv$host_deferred) && is.null(fenv$host_x))) {
      amatrix_materialize_dense(x)
    } else if (!keep_view && isTRUE(fenv$host_view)) {
      .amatrix_force_host_view(x)
    }
  }
  if (.amatrix_forget_binding(.amatrix_object_key(x), entry)) {
    .amatrix_release_resident_key(entry$backend, entry$resident_key, sparse = entry$sparse)
  }
  invisible(TRUE)
}

.amatrix_resident_backend <- function(x) {
  entry <- .amatrix_resident_entry(x)
  if (is.null(entry)) {
    return(NULL)
  }
  entry$backend
}

.amatrix_live_resident_entry <- function(x) {
  entry <- .amatrix_resident_entry(x)
  if (is.null(entry)) {
    return(NULL)
  }

  backend <- .amatrix_get_backend(entry$backend)
  if (!.amatrix_backend_residency_capable(backend) ||
      !.amatrix_backend_has_resident_key(backend, entry$resident_key, sparse = isTRUE(entry$sparse))) {
    return(NULL)
  }

  entry
}

.amatrix_live_resident_backend <- function(x) {
  .amatrix_live_resident_entry(x)$backend
}

.amatrix_resident_key <- function(x, backend = NULL) {
  entry <- .amatrix_resident_entry(x)
  if (is.null(entry)) {
    return(NULL)
  }

  if (!is.null(backend) && !identical(entry$backend, backend)) {
    return(NULL)
  }

  entry$resident_key
}

.amatrix_backend_residency_capable <- function(backend) {
  is.function(backend[["resident_store"]]) &&
    is.function(backend[["resident_has"]]) &&
    is.function(backend[["resident_drop"]])
}

.amatrix_backend_has_resident_key <- function(backend, resident_key, sparse = FALSE) {
  if (isTRUE(sparse) && is.function(backend$sparse_resident_has)) {
    return(isTRUE(backend$sparse_resident_has(resident_key)))
  }

  is.function(backend$resident_has) && isTRUE(backend$resident_has(resident_key))
}

.amatrix_sparse_resident_probe_rhs <- function(x, method) {
  if (!inherits(x, "adgCMatrix") || !(method %in% c("matmul", "crossprod", "tcrossprod"))) {
    return(NULL)
  }

  dims <- dim(x)
  if (is.null(dims) || length(dims) != 2L) {
    return(NULL)
  }

  nrow_probe <- switch(
    method,
    matmul = dims[[2L]],
    crossprod = dims[[1L]],
    tcrossprod = dims[[2L]],
    NULL
  )

  if (is.null(nrow_probe) || is.na(nrow_probe) || nrow_probe < 1L) {
    return(NULL)
  }

  matrix(0, nrow = as.integer(nrow_probe), ncol = 1L)
}

.amatrix_backend_supports_resident_op <- function(backend, method, x = NULL, y = NULL) {
  if (inherits(x, "adgCMatrix") && method %in% c("matmul", "crossprod", "tcrossprod")) {
    # The resident SpMM interface takes a dense RHS and produces dense
    # output. A sparse RHS must never go through its upload or host shim.
    if (inherits(y, "sparseMatrix")) return(FALSE)
    sparse_fn <- if (identical(method, "matmul") && is.function(backend$spmm_resident_key)) {
      backend$spmm_resident_key
    } else if (is.function(backend$spmm_resident)) {
      backend$spmm_resident
    } else {
      NULL
    }

    if (is.null(sparse_fn)) {
      return(FALSE)
    }

    predicate <- backend[["supports_resident"]]
    if (is.function(predicate) && !is.null(x)) {
      probe_y <- y
      if (is.null(probe_y)) {
        probe_y <- .amatrix_sparse_resident_probe_rhs(x, method)
      }
      return(isTRUE(predicate(method, x, y = probe_y)))
    }

    return(TRUE)
  }

  resident_fn <- backend[[paste0(method, "_resident")]]
  if (!is.function(resident_fn)) {
    return(FALSE)
  }

  predicate <- backend[["supports_resident"]]
  if (is.function(predicate) && !is.null(x)) {
    return(isTRUE(predicate(method, x, y = y)))
  }

  TRUE
}

.amatrix_object_is_resident <- function(x, backend_name) {
  if (!inherits(x, "aMatrix")) {
    return(FALSE)
  }

  entry <- .amatrix_resident_entry(x)
  if (is.null(entry) || !identical(entry$backend, backend_name)) {
    return(FALSE)
  }

  backend <- .amatrix_get_backend(backend_name)
  .amatrix_backend_residency_capable(backend) &&
    .amatrix_backend_has_resident_key(backend, entry$resident_key, sparse = isTRUE(entry$sparse))
}

#' Query GPU residency state of an aMatrix object
#'
#' Returns a single-row data.frame describing whether \code{x} is
#' currently uploaded to a GPU backend and, if so, which backend holds
#' it and whether that binding is still live (the device buffer still
#' exists).
#'
#' @param x An \code{aMatrix} object.
#'
#' @return A data.frame with one row and columns:
#'   \describe{
#'     \item{backend}{Character. Backend name, or \code{NA} when not
#'       resident.}
#'     \item{resident_key}{Character. Internal device buffer key, or
#'       \code{NA}.}
#'     \item{pinned_backend}{Character. Backend name when the binding
#'       is confirmed live, otherwise \code{NA}.}
#'     \item{live}{Logical. \code{TRUE} when the backend still holds
#'       the buffer identified by \code{resident_key}.}
#'   }
#'
#' @examples
#' m <- adgeMatrix(matrix(1:4, 2, 2))
#' amatrix_residency_info(m)
#'
#' @seealso \code{\link{amatrix_materialize_host}},
#'   \code{\link{amatrix_memory_stats}}
#' @export
amatrix_residency_info <- function(x) {
  stopifnot(inherits(x, "aMatrix"))
  entry <- .amatrix_resident_entry(x)
  pinned_backend <- .amatrix_live_resident_backend(x)

  if (is.null(entry)) {
    return(data.frame(
      backend = NA_character_,
      resident_key = NA_character_,
      pinned_backend = NA_character_,
      live = FALSE,
      stringsAsFactors = FALSE
    ))
  }

  backend <- .amatrix_get_backend(entry$backend)
  data.frame(
    backend = entry$backend,
    resident_key = entry$resident_key,
    pinned_backend = if (is.null(pinned_backend)) NA_character_ else pinned_backend,
    live = .amatrix_backend_has_resident_key(backend, entry$resident_key, sparse = isTRUE(entry$sparse)),
    stringsAsFactors = FALSE
  )
}

# ── Residency tripwire ──────────────────────────────────────────────────────
#
# Track 3 mechanism: transfers requested by the host materializer use
# `.amatrix_tripwire_record()`. Tests that enable the tripwire (via the
# `amatrix.residency.tripwire` option or the `AMATRIX_RESIDENCY_TRIPWIRE=1`
# env var) assert that the counter is 0 after an op, which would mean S4
# dispatch silently fell through to a base/Matrix generic and pulled a
# resident tensor home. See planning_docs/quality-tracking.md §7 rule 6.
#
# The tripwire does NOT fire on host-only reads (e.g. an adgeMatrix that
# was never pushed to GPU). Direct native reads of a Matrix slot bypass the
# R materializer and are tested separately with R memory profiling.

.amatrix_tripwire_enabled <- function() {
  opt <- getOption("amatrix.residency.tripwire")
  if (!is.null(opt)) {
    return(isTRUE(opt))
  }
  identical(Sys.getenv("AMATRIX_RESIDENCY_TRIPWIRE", unset = "0"), "1")
}

.amatrix_tripwire_record <- function(op, backend_name, resident_key, dim = NULL) {
  if (!.amatrix_tripwire_enabled()) return(invisible())
  if (is.null(.amatrix_state$tripwire_events)) {
    .amatrix_state$tripwire_count <- 0L
    .amatrix_state$tripwire_events <- list()
  }
  .amatrix_state$tripwire_count <- .amatrix_state$tripwire_count + 1L
  idx <- length(.amatrix_state$tripwire_events) + 1L
  .amatrix_state$tripwire_events[[idx]] <- list(
    op = op,
    backend = backend_name,
    key = resident_key,
    dim = dim,
    timestamp = Sys.time()
  )
  invisible()
}

.amatrix_tripwire_count <- function() {
  .amatrix_state$tripwire_count %||% 0L
}

.amatrix_tripwire_events <- function() {
  .amatrix_state$tripwire_events %||% list()
}

.amatrix_tripwire_reset <- function() {
  .amatrix_state$tripwire_count <- 0L
  .amatrix_state$tripwire_events <- list()
  invisible()
}

.amatrix_force_host_view <- function(x) {
  if (.Call(am_force_host, x@x) && .amatrix_tripwire_enabled()) {
    entry <- .amatrix_resident_entry(x)
    .amatrix_tripwire_record("materialize_dense.view", entry$backend,
                             entry$resident_key, x@Dim)
  }
  invisible(NULL)
}

amatrix_materialize_dense <- function(x) {
  if (!inherits(x, "adgeMatrix")) stop("expected an adgeMatrix", call. = FALSE)

  # In-place handle operations invalidate both an eager slot and any
  # earlier download. Reuse the deferred path to keep the next host copy
  # after release without modifying a shared R vector in place.
  fenv <- x@finalizer_env
  if (isTRUE(fenv$cache_state$modified)) {
    fenv$host_deferred <- TRUE
    fenv$host_view <- NULL
    fenv$host_x <- NULL
    fenv$cache_state$modified <- FALSE
  }
  if (isTRUE(fenv$host_deferred)) {
    if (.amatrix_is_dead_deferred(x)) {
      .amatrix_dead_deferred_error()
    }

    if (is.null(fenv$host_x)) {
      # First host access — download from GPU and cache in the shared env
      entry <- .amatrix_resident_entry(x)
      if (!is.null(entry)) {
        backend <- tryCatch(.amatrix_get_backend(entry$backend), error = function(e) NULL)
        if (!is.null(backend) && is.function(backend$resident_materialize) &&
            isTRUE(backend$resident_has(entry$resident_key))) {
          .amatrix_tripwire_record(
            "materialize_dense.deferred",
            entry$backend, entry$resident_key, x@Dim
          )
          mat <- backend$resident_materialize(entry$resident_key)
          # Convert a base matrix only once. Updating dimnames on a shared
          # base matrix would also copy the entire downloaded payload.
          if (!is.matrix(mat) && !inherits(mat, "dgeMatrix")) mat <- as.matrix(mat)
          host <- .amatrix_dense_base(mat)
          if (!identical(unname(host@Dim), unname(x@Dim))) {
            stop("resident backend returned unexpected dimensions", call. = FALSE)
          }
          fenv$host_x <- .amatrix_plain_dge(host@x, x@Dim, x@Dimnames)
        }
      }
      if (is.null(fenv$host_x)) {
        stop("deferred adgeMatrix lost its GPU resident data", call. = FALSE)
      }
    }
    # Earlier serialized objects may still have a base matrix here.
    host <- .amatrix_dense_base(fenv$host_x)
    if (identical(host@Dimnames, x@Dimnames)) return(host)
    return(.amatrix_plain_dge(host@x, x@Dim, x@Dimnames))
  }

  if (isTRUE(fenv$cache_state$host_cache_valid)) {
    if (isTRUE(fenv$host_view)) .amatrix_force_host_view(x)
    return(.amatrix_plain_dge(x@x, x@Dim, x@Dimnames, x@factors))
  }

  # ── Eager path (existing logic) ─────────────────────────────────────────
  entry <- .amatrix_resident_entry(x)
  if (is.null(entry)) {
    return(.amatrix_plain_dge(x@x, x@Dim, x@Dimnames, x@factors))
  }

  backend <- .amatrix_get_backend(entry$backend)
  if (!is.function(backend$resident_materialize) || !isTRUE(backend$resident_has(entry$resident_key))) {
    return(.amatrix_plain_dge(x@x, x@Dim, x@Dimnames, x@factors))
  }

  .amatrix_tripwire_record(
    "materialize_dense.eager",
    entry$backend, entry$resident_key, x@Dim
  )
  materialized <- backend$resident_materialize(entry$resident_key)
  if (inherits(materialized, "dgeMatrix")) {
    return(materialized)
  }
  if (inherits(materialized, "denseMatrix")) {
    return(.amatrix_dense_base(materialized))
  }
  if (is.matrix(materialized)) {
    return(.amatrix_dense_base(materialized))
  }

  stop("resident backend returned an unsupported dense materialization type")
}

#' Force materialization of an aMatrix to a host Matrix object
#'
#' Downloads any GPU-resident data and returns a standard
#' \code{Matrix}-package object on the host. For \code{adgeMatrix}
#' inputs the result is a \code{dgeMatrix}; for \code{adgCMatrix}
#' inputs the result is a \code{dgCMatrix}; for \code{aTransposeView}
#' the transposed dense host matrix is returned. An \code{amQR} returns
#' the CPU factor or reconstructs a host factor from the backend data.
#' An \code{amChol} returns the upper-triangular class used by the
#' installed version of \code{Matrix::chol}. An \code{amLU} returns its
#' \code{denseLU} factor. For empty or missing-value LU inputs without
#' a cached factor, \code{Matrix::lu} determines the result or error.
#' Other host-only objects are returned unchanged.
#'
#' @param x An \code{aMatrix} object (\code{adgeMatrix},
#'   \code{adgCMatrix}, or \code{aTransposeView}) or a factor
#'   (\code{amQR}, \code{amChol}, or \code{amLU}).
#'
#' @return A host matrix, a host factorization, or the original object
#'   if no materialization is needed.
#'
#' @examples
#' m <- adgeMatrix(matrix(1:6, 2, 3))
#' host <- amatrix_materialize_host(m)
#' class(host)
#'
#' @seealso \code{\link{amatrix_residency_info}},
#'   \code{\link{amatrix_gc}}
#' @export
amatrix_materialize_host <- function(x) {
  host <- .Call(am_cpu_materialize, .amatrix_state, x, FALSE)
  if (!is.null(host)) return(host)
  if (inherits(x, "adgeMatrix")) {
    return(amatrix_materialize_dense(x))
  }

  if (inherits(x, "aTransposeView")) {
    return(t(amatrix_materialize_dense(x@source)))
  }

  if (inherits(x, "adgCMatrix")) {
    return(.amatrix_plain_dgc(x))
  }

  if (inherits(x, "amQR")) return(.amatrix_qr_host(x))
  if (inherits(x, "amChol")) return(.amatrix_chol_host(x))
  if (inherits(x, "amLU")) return(.amatrix_lu_host(x))
  x
}

# Plain Matrix views of an amatrix object's slots. The slots come from an
# object that is already valid, so re-running new() + validObject() on every
# host access (~0.3 ms each) is pure overhead: copy a cached prototype and set
# the slots directly instead.
.amatrix_plain_dge <- function(x, dim, dimnames, factors = list()) {
  obj <- .amatrix_state$dge_prototype
  if (is.null(obj)) {
    obj <- new("dgeMatrix")
    .amatrix_state$dge_prototype <- obj
  }
  attr(obj, "x") <- x
  attr(obj, "Dim") <- dim
  attr(obj, "Dimnames") <- dimnames
  attr(obj, "factors") <- factors
  obj
}

.amatrix_plain_dgc <- function(x) {
  obj <- .amatrix_state$dgc_prototype
  if (is.null(obj)) {
    obj <- new("dgCMatrix")
    .amatrix_state$dgc_prototype <- obj
  }
  attr(obj, "i") <- x@i
  attr(obj, "p") <- x@p
  attr(obj, "x") <- x@x
  attr(obj, "Dim") <- x@Dim
  attr(obj, "Dimnames") <- x@Dimnames
  attr(obj, "factors") <- x@factors
  obj
}
