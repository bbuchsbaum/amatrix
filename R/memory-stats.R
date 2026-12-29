# amatrix_memory_stats() -- snapshot of GPU residency and model cache usage.
# amatrix_gc()          -- free dead residency entries and optionally clear cache.

#' Report GPU residency, CPU workspace and model cache usage
#'
#' Returns a snapshot of GPU device memory usage and model cache
#' occupancy for the current session. Backends that expose a
#' \code{memory_usage()} method contribute device byte counts;
#' backends without that method show \code{NA} for byte fields.
#'
#' On Apple Silicon, x86-64 Linux and x86-64 Windows, amatrix can reuse up to 64 MiB of idle storage for
#' dense results between 512 KiB and 8 MiB. Other platforms default to
#' zero. Set \code{options(amatrix.cpu_workspace_mb = 0)} to disable reuse
#' or choose a limit in MiB up to 64. The limit is applied on the next
#' eligible allocation, memory report or \code{amatrix_gc()} call.
#' A buffer becomes eligible only after R collects its last owner.
#'
#' Dense CPU solves can reuse one double-precision LU factorization up to
#' order 2048. A private copy of the coefficients is checked before every
#' reuse. The two arrays use at most 64 MiB plus 8 KiB of pivots. Set
#' \code{options(amatrix.cache_lu = FALSE)} to disable this cache. Call
#' \code{amatrix_gc()} to release it immediately.
#'
#' @return An object of class \code{amatrix_memory_stats} with components
#'   \describe{
#'     \item{residency}{data.frame with one row per registered backend
#'       and columns \code{backend} (character), \code{resident_objects}
#'       (integer count of GPU-resident R objects), \code{bytes_used}
#'       (numeric, device bytes in use, or \code{NA}), and
#'       \code{bytes_total} (numeric, total device capacity, or
#'       \code{NA}).}
#'     \item{model_cache}{List with \code{n_entries} (integer, number
#'       of cached matrix factors) and \code{max_size} (integer or
#'       \code{Inf}, the cache size limit).}
#'     \item{cpu_workspace}{List giving the number of idle buffers,
#'       their total \code{bytes}, the \code{max_bytes} limit and the
#'       cumulative number of \code{reuses} in this session.}
#'     \item{cpu_solve}{Order of the last cached linear system and its
#'       total storage in bytes, both zero when the cache is empty.}
#'   }
#'
#' @examples
#' stats <- amatrix_memory_stats()
#' print(stats)
#'
#' @seealso \code{\link{amatrix_gc}}, \code{\link{amatrix_residency_info}}
#' @export
amatrix_memory_stats <- function() {
  res_env <- .amatrix_state$residency
  keys    <- ls(envir = res_env, all.names = FALSE)

  entries <- lapply(keys, function(k) {
    get0(k, envir = res_env, inherits = FALSE)
  })

  all_backends <- tryCatch(amatrix_backend_names(), error = function(e) "cpu")
  # Also include any backend that has a live residency entry (e.g. unloaded)
  resident_backends <- unique(vapply(entries, function(e) e$backend, character(1)))
  all_backends <- unique(c(all_backends, resident_backends))

  rows <- lapply(all_backends, function(be) {
    be_obj <- tryCatch(.amatrix_get_backend(be), error = function(e) NULL)
    n_res <- sum(vapply(entries, function(e) {
      identical(e$backend, be) &&
        !is.null(be_obj) &&
        .amatrix_backend_residency_capable(be_obj) &&
        .amatrix_backend_has_resident_key(be_obj, e$resident_key, sparse = isTRUE(e$sparse))
    }, logical(1)))
    bytes_used  <- NA_real_
    bytes_total <- NA_real_

    if (!is.null(be_obj) && is.function(be_obj[["memory_usage"]])) {
      mem <- tryCatch(be_obj$memory_usage(), error = function(e) NULL)
      if (is.list(mem)) {
        bytes_used  <- as.numeric(mem$used)
        bytes_total <- as.numeric(mem$total)
      }
    }

    data.frame(
      backend          = be,
      resident_objects = n_res,
      bytes_used       = bytes_used,
      bytes_total      = bytes_total,
      stringsAsFactors = FALSE
    )
  })

  cache_n <- length(ls(envir = .amatrix_state$model_cache, all.names = FALSE))
  lu <- .amatrix_state$solve_cache
  n <- if (is.null(lu)) 0L else length(lu[[3L]])

  structure(
    list(
      residency   = do.call(rbind, rows),
      model_cache = list(n_entries = cache_n, max_size = .amatrix_cache_max_size()),
      cpu_workspace = .amatrix_workspace_stats(),
      cpu_solve = list(order = n, bytes = 16 * n * n + 4 * n)
    ),
    class = "amatrix_memory_stats"
  )
}

.amatrix_workspace_stats <- function(clear = FALSE) {
  stats <- .Call(am_buffer_stats, .amatrix_state$cpu_buffers, clear)
  list(buffers = as.integer(stats[1L]), bytes = stats[2L],
       max_bytes = stats[3L], reuses = stats[4L])
}

#' @exportS3Method print amatrix_memory_stats
print.amatrix_memory_stats <- function(x, ...) {
  cat("-- amatrix memory stats ----------------------------------------\n")

  max_s <- x$model_cache$max_size
  max_label <- if (is.infinite(max_s)) "unlimited" else as.character(max_s)
  cat(sprintf("  model cache: %d entries (max: %s)\n",
    x$model_cache$n_entries, max_label))
  if (isTRUE(x$cpu_solve$order > 0)) {
    cat(sprintf("  CPU solve: order %d (%.2f MiB)\n",
                x$cpu_solve$order, x$cpu_solve$bytes / 1048576))
  }
  cpu <- x$cpu_workspace
  if (!is.null(cpu) && cpu$max_bytes > 0) {
    cat(sprintf("  CPU workspace: %.1f / %.1f MiB idle (%d buffers, %.0f reuses)\n",
                cpu$bytes / 1048576, cpu$max_bytes / 1048576, cpu$buffers, cpu$reuses))
  }

  cat("  residency:\n")
  for (i in seq_len(nrow(x$residency))) {
    r <- x$residency[i, ]
    bytes_str <- if (is.na(r$bytes_used)) "" else {
      used_mb  <- r$bytes_used  / 1048576
      total_mb <- r$bytes_total / 1048576
      sprintf("  %.1f / %.1f MB", used_mb, total_mb)
    }
    cat(sprintf("    %-12s  %d resident object(s)%s\n",
      r$backend, r$resident_objects, bytes_str))
  }
  cat("----------------------------------------------------------------\n")
  invisible(x)
}

#' Free idle CPU buffers, stale GPU residency entries and optionally the model cache
#'
#' Releases idle CPU buffers and the last dense solve factorization
#' without affecting live results.
#' Scans the residency registry and removes entries whose backend no
#' longer reports the associated device buffer as present. Such stale
#' entries arise when a backend is unloaded or the device is reset
#' between sessions. Optionally flushes all cached matrix factors (QR,
#' Cholesky, SVD) from the session model cache.
#'
#' @param cache Logical. If \code{TRUE}, also remove all model-cache
#'   entries. Default \code{FALSE}.
#'
#' @return Invisibly, a list with two integer elements:
#'   \describe{
#'     \item{dead_entries}{Number of stale residency slots removed.}
#'     \item{cache_entries_cleared}{Number of model-cache entries
#'       flushed (0 when \code{cache = FALSE}).}
#'   }
#'
#' @examples
#' amatrix_gc()
#' amatrix_gc(cache = TRUE)
#'
#' @seealso \code{\link{amatrix_memory_stats}},
#'   \code{\link{amatrix_residency_info}}
#' @export
amatrix_gc <- function(cache = FALSE) {
  .amatrix_workspace_stats(clear = TRUE)
  .amatrix_state$solve_cache <- NULL
  res_env <- .amatrix_state$residency
  keys    <- ls(envir = res_env, all.names = FALSE)
  dead    <- 0L

  for (k in keys) {
    entry <- get0(k, envir = res_env, inherits = FALSE)
    if (is.null(entry)) next

    be_obj <- tryCatch(.amatrix_get_backend(entry$backend), error = function(e) NULL)
    alive  <- !is.null(be_obj) &&
              .amatrix_backend_residency_capable(be_obj) &&
              .amatrix_backend_has_resident_key(be_obj, entry$resident_key, isTRUE(entry$sparse))

    if (!alive) {
      .amatrix_forget_binding(k, entry)
      dead <- dead + 1L
    }
  }

  cleared <- 0L
  if (cache) {
    cache_keys <- ls(envir = .amatrix_state$model_cache, all.names = FALSE)
    cleared <- length(cache_keys)
    if (cleared > 0L) {
      rm(list = cache_keys, envir = .amatrix_state$model_cache)
      # Also clear LRU access-time tracking
      atime_env <- .amatrix_state$cache_atime
      if (!is.null(atime_env)) {
        rm(list = ls(envir = atime_env), envir = atime_env)
      }
    }
  }

  invisible(list(dead_entries = dead, cache_entries_cleared = cleared))
}
