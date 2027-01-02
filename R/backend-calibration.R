# Profile-guided dispatch calibration.
#
# GPU backends win only above a machine-specific matrix-size threshold. Below
# that threshold the upload + JIT overhead dominates and GPU is slower than CPU.
#
# amatrix_calibrate() benchmarks the requested backends, derives per-(op,
# backend) element-count thresholds, and stores them in the session and
# optionally on disk. amatrix_backend_plan() then uses these thresholds to
# gate cold-path GPU dispatch automatically.
#
# The resident path is never gated by calibration: if a matrix is already on
# the device the upload cost has been paid, so GPU is always preferred.

# ── Public API ────────────────────────────────────────────────────────────────

#' Calibrate GPU dispatch thresholds for this machine
#'
#' Runs micro-benchmarks for each (op, backend, size) combination and
#' derives the minimum matrix element count at which each GPU backend
#' reliably outperforms CPU. Results are stored in the current session
#' and optionally persisted to disk for reuse in future sessions.
#'
#' @param backend Character vector of backend names to benchmark.
#'   Defaults to all registered non-CPU backends that report
#'   \code{available = TRUE}.
#' @param ops Character vector of operations to benchmark. Supported
#'   values: \code{"matmul"} (alias for \code{"gemm"}), \code{"gemm"},
#'   \code{"gemv"}, \code{"spmv"}, \code{"spmm"}, \code{"crossprod"},
#'   \code{"rowSums"}, \code{"colSums"}, \code{"qr"}, \code{"chol"},
#'   \code{"solve"}, \code{"svd"}.
#' @param sizes List of integer vectors of length 2 giving
#'   \code{c(nrow, ncol)} test matrix dimensions. The default \code{NULL} goes
#'   up to 4096 by 2048 for \code{"gemm"} and \code{"crossprod"}, where a GPU
#'   needs large inputs to win, and up to 1024 by 512 for the others.
#' @param sparse_densities Numeric vector of target fill densities used
#'   when benchmarking \code{"spmv"} and \code{"spmm"}.
#' @param n_reps Positive integer. Number of timed repetitions per
#'   benchmark cell, after 2 warm-up repetitions. Very short operations are
#'   timed in groups. Repetitions of slow ones stop after about a second, once
#'   there are three.
#' @param margin Non-negative numeric less than 1. Fraction by which
#'   GPU median time must beat CPU to count as a GPU win (default
#'   \code{0.10} means GPU must be at least 10\% faster).
#' @param persist Logical. If \code{TRUE}, save the calibration to the
#'   user cache directory (\code{tools::R_user_dir("amatrix", "cache")}) so
#'   future sessions load it automatically. The default \code{FALSE} keeps
#'   it in the current session only; nothing is written to disk unless you
#'   ask for it.
#' @param quiet Logical. Suppress progress messages.
#'
#' @details A threshold applies only to what was measured. The built-in size
#'   rules still decide for operations without a measurement, and for inputs
#'   larger than any tested if the GPU didn't win at the largest size. All test matrices are
#'   square or twice as tall as wide, so a threshold can be wrong for very
#'   narrow ones.
#'
#' @return Invisibly, a list with elements \code{version},
#'   \code{calibrated_at} (POSIXct), \code{thresholds} (nested list
#'   keyed by backend then op), \code{tested} (the largest workload measured,
#'   in the same form), and \code{results} (data.frame of all
#'   benchmark measurements).
#'
#' @examples
#' # Time one small product on available accelerators for illustration.
#' # Use the default grid for a full calibration.
#' cal <- amatrix_calibrate(ops = "matmul", sizes = list(c(64L, 32L)),
#'                          n_reps = 3L, quiet = TRUE)
#' names(cal)
#'
#' @seealso \code{\link{amatrix_calibration_info}},
#'   \code{\link{amatrix_backend_plan}}
#' @export
amatrix_calibrate <- function(
  backend  = NULL,
  ops      = c("gemm", "gemv", "crossprod", "rowSums", "colSums", "qr", "chol", "solve", "svd"),
  sizes    = NULL,
  sparse_densities = c(0.01, 0.05, 0.20),
  n_reps   = 10L,
  margin   = 0.10,
  persist  = FALSE,
  quiet    = FALSE
) {
  stopifnot(
    is.character(ops), length(ops) >= 1L,
    is.null(sizes) || (is.list(sizes) && length(sizes) >= 1L),
    is.numeric(n_reps), n_reps >= 1L,
    is.numeric(margin), margin >= 0, margin < 1
  )
  n_reps <- as.integer(n_reps)
  ops <- .amatrix_normalize_calibration_ops(ops)
  sparse_densities <- as.numeric(sparse_densities)
  stopifnot(length(sparse_densities) >= 1L, all(is.finite(sparse_densities)), all(sparse_densities > 0), all(sparse_densities <= 1))

  if (is.null(backend)) {
    backend <- setdiff(amatrix_backend_names(), "cpu")
  }
  backend <- as.character(backend)

  all_rows <- list()
  thresholds <- list()
  tested <- list()

  for (be in backend) {
    be_obj <- tryCatch(.amatrix_get_backend(be), error = function(e) NULL)
    if (is.null(be_obj) || !.amatrix_backend_available_safe(be_obj)) {
      if (!quiet) message(sprintf("amatrix_calibrate: '%s' not available, skipping", be))
      next
    }

    precision <- if ("fast" %in% be_obj$precision_modes()) "fast" else "strict"
    caps      <- be_obj$capabilities()
    be_rows   <- list()

    for (op in ops) {
      if (!.amatrix_backend_supports_calibration_op(be_obj, op)) next

      density_values <- if (op %in% c("spmv", "spmm")) sparse_densities else NA_real_
      for (density in density_values) {
      for (sz in sizes %||% .amatrix_calibration_sizes(op)) {
        nr <- as.integer(sz[[1L]])
        nc <- as.integer(sz[[2L]])

        if (!quiet) message(sprintf(
          "  calibrating %s / %s / %dx%d%s ...", be, op, nr, nc,
          if (is.na(density)) "" else sprintf(" @ density %.3f", density)
        ), appendLF = FALSE)

        row <- tryCatch(
          .amatrix_benchmark_op(be, be_obj, op, nr, nc, precision, n_reps, sparse_density = density),
          error = function(e) conditionMessage(e)
        )

        if (!is.list(row)) {
          if (!quiet) message(
            if (is.null(row)) " not supported at this size, skipped"
            else paste(" failed, skipped:", row)
          )
          next
        }

        row$margin <- margin
        row$gpu_wins <- row$gpu_ms < row$cpu_ms * (1 - margin)

        if (!quiet) message(sprintf(
          " cpu=%.3gms  gpu=%.3gms  speedup=%.2fx  %s",
          row$cpu_ms, row$gpu_ms,
          row$cpu_ms / row$gpu_ms,
          if (row$gpu_wins) "GPU wins" else "CPU wins"
        ))

        be_rows[[length(be_rows) + 1L]] <- row
      }
      }
    }

    if (length(be_rows) == 0L) next

    results_be <- do.call(rbind, lapply(be_rows, as.data.frame, stringsAsFactors = FALSE))
    all_rows   <- c(all_rows, be_rows)
    thresholds[[be]] <- .amatrix_derive_thresholds(results_be, unique(results_be$op))
    tested[[be]] <- lapply(split(results_be$elements, results_be$op), max)
  }

  results_df <- if (length(all_rows) > 0L) {
    do.call(rbind, lapply(all_rows, as.data.frame, stringsAsFactors = FALSE))
  } else {
    data.frame(
      backend = character(), op = character(), op_base = character(),
      nrow = integer(), ncol = integer(), elements = integer(),
      nnz = integer(), density = numeric(), density_bucket = character(),
      cpu_ms = numeric(), gpu_ms = numeric(),
      margin = numeric(), gpu_wins = logical(),
      stringsAsFactors = FALSE
    )
  }

  calibration <- list(
    version       = "2",
    calibrated_at = Sys.time(),
    sys_hash      = .amatrix_sys_hash(),
    thresholds    = thresholds,
    tested        = tested,
    results       = results_df
  )

  .amatrix_state$calibration <- calibration

  if (persist) {
    path <- .amatrix_calibration_path()
    dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
    saved <- tryCatch({
      saveRDS(calibration, path)
      TRUE
    }, error = function(e) {
      if (!quiet) message(sprintf("amatrix_calibrate: could not persist to %s: %s", path, e$message))
      FALSE
    })
    if (saved && !quiet) message(sprintf("amatrix_calibrate: saved to %s", path))
  }

  if (!quiet) {
    message("\nThresholds (smallest workload sent to the GPU, for data not already there):")
    for (be in names(thresholds)) {
      for (op in names(thresholds[[be]])) {
        thresh <- thresholds[[be]][[op]]
        message(sprintf("  %-12s %-10s  %s",
          be, op,
          if (is.infinite(thresh)) "none (CPU won at the largest size tested)"
          else paste(">=", format(thresh, big.mark = ",", scientific = FALSE))
        ))
      }
    }
  }

  invisible(calibration)
}

#' Retrieve the current calibration state
#'
#' Returns the calibration data stored in the current session. If no
#' calibration has been run yet, the function attempts to load a
#' previously persisted calibration from the user cache directory.
#' Returns \code{NULL} when no calibration is available.
#'
#' @return A list as returned by \code{\link{amatrix_calibrate}}, or
#'   \code{NULL} if no calibration data exists for this session.
#'
#' @examples
#' cal <- amatrix_calibration_info()
#' is.null(cal) # TRUE when no calibration has been run
#'
#' @seealso \code{\link{amatrix_calibrate}}
#' @export
amatrix_calibration_info <- function() {
  .amatrix_load_calibration()
  .amatrix_state$calibration
}

#' Report amatrix benchmark status across ops and backends
#'
#' Reads a machine-local benchmark baseline CSV (a table of recorded
#' per-op cold and warm timings), if one is present, together with the
#' cached calibration in the user cache directory, and returns a
#' structured data.frame surfacing per-op cold vs warm timings and the
#' currently-calibrated dispatch thresholds.
#'
#' This is the user-facing honesty surface for Track 4's speed contract:
#' users can see (a) which backends are calibrated on their machine,
#' (b) cold-start vs warm-run ratios per op, and (c) where the
#' dispatcher will currently route.
#'
#' @param baseline_path Path to a benchmark baseline CSV of recorded
#'   per-op timings. Defaults to a \code{baseline.csv} looked up relative
#'   to the current working directory. Pass \code{NULL} to skip baseline
#'   reading entirely and return only calibration data.
#'
#' @return A list with two elements:
#'   \describe{
#'     \item{baseline}{data.frame with columns \code{op}, \code{size},
#'       \code{backend}, \code{cold_ms}, \code{warm_ms},
#'       \code{warm_vs_cold_ratio}, \code{speedup_vs_cpu}. Rows with
#'       missing cold OR warm data use \code{NA} for the missing variant.
#'       Empty when the baseline file is absent.}
#'     \item{calibration}{data.frame with columns \code{backend}, \code{op},
#'       \code{threshold_elements}, \code{gpu_wins}. Rows come from the
#'       cached calibration; empty when no calibration is available.}
#'   }
#'
#' @examples
#' \dontrun{
#' rep <- amatrix_benchmark_report()
#' head(rep$baseline)
#' head(rep$calibration)
#' }
#'
#' @seealso \code{\link{amatrix_calibrate}},
#'   \code{\link{amatrix_calibration_info}}
#' @export
amatrix_benchmark_report <- function(baseline_path = file.path("tools", "baseline.csv")) {
  baseline_df <- data.frame(
    op = character(0), size = character(0), backend = character(0),
    cold_ms = numeric(0), warm_ms = numeric(0),
    warm_vs_cold_ratio = numeric(0), speedup_vs_cpu = numeric(0),
    stringsAsFactors = FALSE
  )

  if (!is.null(baseline_path) && file.exists(baseline_path)) {
    raw <- tryCatch(
      utils::read.csv(baseline_path, stringsAsFactors = FALSE),
      error = function(e) NULL
    )

    # Accept both the legacy report schema (op/size/backend) and the canonical
    # benchmark-harness schema (op/size_label/requested_backend). The harness
    # no longer ships a `speedup_vs_cpu` column, so it is derived below from the
    # per-(op, size) cpu reference time rather than read.
    if (!is.null(raw)) {
      if (!"size" %in% names(raw) && "size_label" %in% names(raw)) {
        raw$size <- raw$size_label
      }
      if (!"backend" %in% names(raw) && "requested_backend" %in% names(raw)) {
        raw$backend <- raw$requested_backend
      }
    }

    if (!is.null(raw) && all(c("op", "size", "backend", "variant", "median_ms") %in% names(raw))) {
      if ("status" %in% names(raw)) {
        raw <- raw[raw$status == "ok", , drop = FALSE]
      }
      # Pivot cold/warm rows into side-by-side columns. Speedup is backend-local.
      key <- paste(raw$op, raw$size, raw$backend, sep = "\001")
      cold_idx <- raw$variant == "cold"
      warm_idx <- raw$variant == "warm"
      cold_map <- stats::setNames(raw$median_ms[cold_idx], key[cold_idx])
      warm_map <- stats::setNames(raw$median_ms[warm_idx], key[warm_idx])
      all_keys <- unique(c(names(cold_map), names(warm_map)))

      parts <- strsplit(all_keys, "\001", fixed = TRUE)
      ops      <- vapply(parts, `[[`, character(1), 1L)
      sizes    <- vapply(parts, `[[`, character(1), 2L)
      backends <- vapply(parts, `[[`, character(1), 3L)

      cold_vec <- cold_map[all_keys]
      warm_vec <- warm_map[all_keys]
      # Representative time per cell: warm (steady state) if present, else cold.
      rep_ms <- ifelse(is.finite(warm_vec), warm_vec, cold_vec)

      # speedup_vs_cpu = cpu reference time / this cell's time, matched on
      # (op, size). cpu cells are 1 by construction (same numerator and
      # denominator). A recorded column, when present, takes precedence.
      cpu_ms <- rep_ms[match(paste(ops, sizes, "cpu", sep = "\001"), all_keys)]
      speedup <- cpu_ms / rep_ms
      if ("speedup_vs_cpu" %in% names(raw)) {
        sp_cold <- stats::setNames(raw$speedup_vs_cpu[cold_idx], key[cold_idx])
        sp_warm <- stats::setNames(raw$speedup_vs_cpu[warm_idx], key[warm_idx])
        recorded <- ifelse(is.na(sp_cold[all_keys]), sp_warm[all_keys], sp_cold[all_keys])
        speedup <- ifelse(is.na(recorded), speedup, recorded)
      }

      ratio    <- ifelse(
        is.finite(cold_vec) & is.finite(warm_vec) & warm_vec > 0,
        cold_vec / warm_vec,
        NA_real_
      )

      baseline_df <- data.frame(
        op = ops,
        size = sizes,
        backend = backends,
        cold_ms = unname(cold_vec),
        warm_ms = unname(warm_vec),
        warm_vs_cold_ratio = unname(ratio),
        speedup_vs_cpu = unname(speedup),
        stringsAsFactors = FALSE
      )
      rownames(baseline_df) <- NULL
      # Stable ordering for readability.
      baseline_df <- baseline_df[order(baseline_df$backend, baseline_df$op, baseline_df$size), , drop = FALSE]
      rownames(baseline_df) <- NULL
    }
  }

  .amatrix_load_calibration()
  calibration_df <- data.frame(
    backend = character(0), op = character(0),
    threshold_elements = numeric(0), gpu_wins = logical(0),
    stringsAsFactors = FALSE
  )
  cal <- .amatrix_state$calibration
  if (!is.null(cal) && !is.null(cal$thresholds)) {
    rows <- list()
    for (be in names(cal$thresholds)) {
      for (op in names(cal$thresholds[[be]])) {
        thresh <- cal$thresholds[[be]][[op]]
        rows[[length(rows) + 1L]] <- data.frame(
          backend = be,
          op = op,
          threshold_elements = if (is.infinite(thresh)) Inf else as.numeric(thresh),
          gpu_wins = !is.infinite(thresh),
          stringsAsFactors = FALSE
        )
      }
    }
    if (length(rows) > 0L) {
      calibration_df <- do.call(rbind, rows)
      rownames(calibration_df) <- NULL
    }
  }

  list(
    baseline = baseline_df,
    calibration = calibration_df
  )
}

# ── Internals ─────────────────────────────────────────────────────────────────

.amatrix_calibration_path <- function() {
  cache_dir <- tryCatch(
    tools::R_user_dir("amatrix", "cache"),
    error = function(e) file.path(Sys.getenv("HOME"), ".amatrix", "cache")
  )
  file.path(cache_dir, "calibration.rds")
}

# Hardware / runtime identity hash. When this changes we invalidate cached
# calibration data — thresholds measured on one CPU class are not portable
# to another. Track 4.
.amatrix_sys_hash <- function() {
  # Stable identity string for cache invalidation. We don't need a
  # cryptographic hash — just a short, deterministic fingerprint of the
  # fields that would change if the calibration target moves. Using the
  # fields directly (joined by pipe) keeps the implementation base-R-only
  # and makes hash mismatches self-documenting in the cache file.
  # v2: earlier calibrations timed a slower path than the one in use.
  paste0(
    "v2|",
    Sys.info()[["sysname"]], "|",
    Sys.info()[["release"]], "|",
    Sys.info()[["machine"]], "|",
    R.version$platform, "|",
    R.version$major, ".", R.version$minor, "|",
    .amatrix_cpu_model(), "|",
    .amatrix_host_blas_class(),
    # Thresholds measured before large products used Accelerate are too low.
    if (.amatrix_direct_accelerate()) "|accelerate"
  )
}

# Two Macs with different chips can otherwise look the same.
.amatrix_cpu_model <- function() {
  model <- .amatrix_state$cpu_model
  if (is.null(model)) {
    model <- tryCatch(suppressWarnings(switch(Sys.info()[["sysname"]],
      Darwin = system2("/usr/sbin/sysctl", c("-n", "machdep.cpu.brand_string"), stdout = TRUE, stderr = FALSE),
      Linux = sub("^[^:]*:\\s*", "", grep("^model name", readLines("/proc/cpuinfo"), value = TRUE)),
      Sys.getenv("PROCESSOR_IDENTIFIER")
    )), error = function(e) "")
    model <- if (length(model)) model[[1L]] else ""
    .amatrix_state$cpu_model <- model
  }
  model
}

# Lazy-load calibration from disk on first use. Invalidates the cached file
# when the sys_hash changes (hardware or R version).
.amatrix_load_calibration <- function(use_negative_cache = FALSE) {
  if (!is.null(.amatrix_state$calibration)) return(invisible(NULL))
  # This runs on every dispatch. Resolving the cache path (tools::R_user_dir)
  # and probing the file cost ~10% of a small operation, and a stale or
  # malformed file was re-read each time. Remember, per cache location, that
  # there is nothing usable to load.
  # Match tools::R_user_dir(..., "cache"), including the Windows default.
  # Keep these names with the values for the native negative lookup.
  location_key <- Sys.getenv(c("R_USER_CACHE_DIR", "XDG_CACHE_HOME",
                               if (.Platform$OS.type == "windows") "LOCALAPPDATA" else "HOME"))
  # Explicit queries must see a cache written or replaced since the last
  # miss. Only automatic dispatch can reuse the negative lookup.
  if (use_negative_cache && identical(.amatrix_state$calibration_absent_key, location_key)) {
    return(invisible(NULL))
  }
  .amatrix_state$calibration_absent_key <- location_key
  path <- .amatrix_calibration_path()
  if (!file.exists(path)) return(invisible(NULL))
  cal <- tryCatch(readRDS(path), error = function(e) NULL)
  # A readable but malformed cache file must never break dispatch.
  if (!is.list(cal) || !is.list(cal$thresholds)) return(invisible(NULL))

  # Version 1 had no hash and was measured with the old, slower GPU path.
  if (!identical(cal$version, "2")) return(invisible(NULL))

  # Skip the cache if the hardware, R or the measurement method changed.
  current_hash <- tryCatch(.amatrix_sys_hash(), error = function(e) NULL)
  if (is.null(current_hash) || !identical(cal$sys_hash, current_hash)) {
    return(invisible(NULL))
  }

  .amatrix_state$calibration <- cal
  invisible(NULL)
}

# Returns TRUE when the workload clears the calibrated threshold for
# (op class, backend). Without a measurement that covers it, the built-in size
# rules decide. Always TRUE for the CPU backend.
.amatrix_calibration_ok <- function(x, op, backend_name, y = NULL) {
  if (backend_name == "cpu") return(TRUE)
  .amatrix_load_calibration(use_negative_cache = TRUE)
  measured <- .amatrix_calibrated(x, op, backend_name, y)
  if (is.null(measured)) return(.amatrix_uncalibrated_ok(x, op, backend_name, y))
  measured$workload >= measured$threshold
}

# The calibrated threshold and the workload to compare with it, or NULL if the
# calibration says nothing about this case. The threshold is infinite if the
# GPU didn't win at the largest workload tested, and holds only up to there.
.amatrix_calibrated <- function(x, op, backend_name, y = NULL) {
  cal <- .amatrix_state$calibration
  if (is.null(cal)) return(NULL)
  # The dense cross-product was measured for one matrix with itself, and
  # solve() with a right-hand side. The other forms do different work.
  if (inherits(x, "adgeMatrix") &&
      ((op %in% c("crossprod", "tcrossprod") && !is.null(y)) ||
       (op == "solve" && is.null(y)))) return(NULL)
  key <- .amatrix_dispatch_signature(x, op, y = y)
  threshold <- cal$thresholds[[backend_name]][[key]]
  if (is.null(threshold)) return(NULL)
  workload <- .amatrix_dispatch_workload(x, op, y = y)
  if (is.infinite(threshold)) {
    largest <- cal$tested[[backend_name]][[key]]
    if (!is.null(largest) && isTRUE(workload > largest)) return(NULL)
  } else if (!is.finite(workload) || workload == 0) {
    return(NULL)
  }
  list(threshold = threshold, workload = workload)
}

# Routing rule for the accelerator backends when the user has not run
# amatrix_calibrate(). Without it every operation, however small, was sent to
# the device. Two cases lose on any hardware and are kept on the CPU:
#
#   * small inputs, where the fixed cost of a device round trip exceeds the
#     work (the recorded benchmarks lose at 256 x 32 against both a slow and a
#     fast CPU BLAS);
#   * element-wise operations and row/column reductions on data that is not
#     already on the device: they are memory-bound, so uploading n values and
#     downloading the result cannot beat one pass over host memory.
#
# This gates the cold path only; operands already resident on a device stay
# there. It applies to the optional accelerator backends by name, so custom
# and test backends are unaffected. options(amatrix.uncalibrated_min_elements
# = 0) switches the rule off.
.amatrix_transfer_bound_ops <- c("ewise", "broadcast_ewise", "rowSums", "colSums", "diag")
.amatrix_accelerator_backend_names <- c("mlx", "opencl", "arrayfire", "metal")

# Is R linked to an optimized BLAS (Accelerate, OpenBLAS, MKL, ...) or to the
# reference implementation? The answer moves the break-even point of an
# accelerator by about two orders of magnitude: recorded timings on one Apple
# Silicon machine show MLX ~50x faster than the reference BLAS for a
# 4096 x 1024 product but only ~1x-1.5x faster than Accelerate, and slower
# than Accelerate for everything below a few million elements.
# options(amatrix.host_blas = "optimized" | "reference") overrides detection.
# On a Mac whose R links the reference BLAS, large dense products call
# Accelerate directly (src/mac_blas.c). Only products are fast then, so name
# the operation to ask about it. Factorizations still use R's own LAPACK.
.amatrix_host_blas_class <- function(op = NULL) {
  forced <- getOption("amatrix.host_blas", NULL)
  if (is.character(forced) && length(forced) == 1L && forced %in% c("optimized", "reference")) {
    return(forced)
  }
  out <- .amatrix_state$host_blas_class
  if (is.null(out)) {
    out <- .amatrix_detect_host_blas()
    .amatrix_state$host_blas_class <- out
  }
  if (!is.null(op) && op %in% c("matmul", "crossprod", "tcrossprod") &&
      .amatrix_direct_accelerate()) return("optimized")
  out
}

# Does this Mac have Accelerate while R links the reference BLAS?
.amatrix_direct_accelerate <- function() {
  identical(.amatrix_state$host_blas_class, "reference") && .Call(am_has_accelerate)
}

.amatrix_detect_host_blas <- function() {
  paths <- c(
    tryCatch(unname(extSoftVersion()[["BLAS"]]), error = function(e) ""),
    tryCatch(La_library(), error = function(e) "")
  )
  paths <- paths[nzchar(paths)]
  resolved <- tryCatch(normalizePath(paths, mustWork = FALSE), error = function(e) paths)
  optimized <- any(grepl(
    "openblas|mkl|accelerate|veclib|libBLAS\\.dylib|blis|atlas|flexiblas|armpl|nvpl|essl",
    c(paths, resolved), ignore.case = TRUE
  ))
  if (optimized) "optimized" else "reference"
}

.amatrix_reusable_view <- function(backend, x) {
  check <- backend[["reusable_view"]]
  is.function(check) && isTRUE(check(x))
}

.amatrix_uncalibrated_ok <- function(x, op, backend_name, y = NULL) {
  if (!(backend_name %in% .amatrix_accelerator_backend_names)) {
    return(TRUE)
  }
  setting <- getOption("amatrix.uncalibrated_min_elements")
  min_elements <- setting %||% 32768
  if (!is.numeric(min_elements) || length(min_elements) != 1L || is.na(min_elements) ||
      min_elements <= 0) {
    return(TRUE)
  }
  # Sparse products are gated by the backends' own nnz thresholds.
  if (!inherits(x, "adgeMatrix")) return(TRUE)
  check_shape <- FALSE
  managed <- FALSE
  parallel_upload <- FALSE
  if (op %in% .amatrix_transfer_bound_ops) {
    # A plain Matrix result can still own its native MLX storage. Keep
    # larger continuations there only when *all* matrix operands are
    # reusable. An extra host upload was slower even at 3072 square.
    if (backend_name == "mlx" && op %in% c("ewise", "rowSums", "colSums") &&
        length(x@x) >= max(min_elements, 2^21)) {
      backend <- .amatrix_state$backends$mlx
      if (.amatrix_reusable_view(backend, x) &&
          (is.null(y) || (is.numeric(y) && !is.object(y) && is.null(dim(y)) && length(y) == 1L) ||
           .amatrix_reusable_view(backend, y))) return(TRUE)
    }
    min_elements <- Inf
  } else if (identical(.amatrix_host_blas_class(op), "optimized")) {
    # Cold factorizations did not beat an optimized BLAS. Matrix products
    # amortize their uploads only for larger inputs.
    if (op %in% c("svd", "chol")) min_elements <- Inf
    if (op %in% c("matmul", "crossprod", "tcrossprod", "solve")) {
      check_shape <- op != "solve"
      managed <- check_shape && backend_name == "mlx" &&
        isTRUE(attr(.amatrix_state$backends$mlx$supports, "amatrix.mlx.managed_upload"))
      parallel_upload <- managed &&
        isTRUE(attr(.amatrix_state$backends$mlx$supports, "amatrix.mlx.parallel_upload"))
      element_floor <- if (parallel_upload) 1e6 else if (managed) 1250000 else 2097152
      # The hybrid MLX solver keeps only the wide RHS and result on device.
      # Its supports() method also checks RHS width against the system size.
      if (op == "solve" && backend_name == "mlx" &&
          is.function(.amatrix_state$backends$mlx$solve_host_resident)) {
        element_floor <- 256^2
        # Against optimized LAPACK the two cold transfers pay off at
        # about two million RHS elements. Resident or explicitly selected
        # solves retain the driver's wider range of supported shapes.
        # The same object flag used for automatic sparse products records
        # that the caller left the MLX preference to the package.
        if (is.null(setting) && is.null(getOption("amatrix.mlx.available")) &&
            isTRUE(x@finalizer_env$auto_spmm) && identical(x@policy, "auto") &&
            identical(amatrix_default_policy(), "auto") &&
            !is.null(y) && as.double(nrow(x)) * .amatrix_rhs_width(y) < 2^21 &&
            !.amatrix_object_is_resident(y, backend_name)) return(FALSE)
      }
      min_elements <- max(min_elements, element_floor)
    }
  }

  # The native CPU shortcut can reuse a negative decision for a smaller
  # dense input. Store the rule, never a result. A different accelerator,
  # calibration, option or cache directory invalidates the shortcut.
  if (op %in% c("matmul", "crossprod", "tcrossprod", "ewise", "rowSums", "colSums")) {
    .amatrix_state$cold_limits[[op]] <- list(
      backend_name, setting, getOption("amatrix.host_blas"),
      .amatrix_state$host_blas_class, as.double(min_elements), NULL
    )
  }
  if (as.double(nrow(x)) * ncol(x) < min_elements) return(FALSE)
  if (!check_shape || (is.null(y) && op == "matmul")) return(TRUE)

  # Do this after saving the size rule. A narrow RHS must never disable
  # a later wide product. A live LHS bypasses cold calibration entirely.
  if (!is.null(y) && .amatrix_object_is_resident(y, backend_name)) return(TRUE)
  m <- as.double(if (op == "crossprod") ncol(x) else nrow(x))
  k <- as.double(if (op == "crossprod") nrow(x) else ncol(x))
  rhs <- .amatrix_rhs_dims(y)
  n <- if (is.null(y)) m else rhs[if (op == "tcrossprod") 1L else 2L]

  # A self product uploads just one input. Matrix's symmetric kernel only
  # computes one triangle. Charge that saving only for unary Gram products.
  self <- is.null(y) || (inherits(y, "aMatrix") && identical(x@object_id, y@object_id))
  transferred <- m * k + m * n + if (self) 0 else k * n
  work <- m * k * n
  worth_upload <- min(m, k, n) > 1
  if (managed) {
    # M3 Max cold timings including the final host read. Require enough
    # work both to launch and to cover the bytes moved (quality tracking 3.7).
    if (is.null(y)) work <- work / 2
    if (parallel_upload) {
      # Unary Gram products upload once. With parallel transfers, an
      # aligned square LHS also pays for itself earlier than general
      # rectangles. Include the final host read in both crossovers.
      per_element <- 160
      launch <- if (is.null(y)) {
        0.75e9
      } else if (any(c(m, k, n) %% 32 != 0)) {
        1.25e9
      } else if (op == "matmul" && m == k && m %% 64 == 0 && m >= 1536 && m <= 4096) {
        # With a large aligned left operand the parallel bridge can also
        # pay for narrower outputs. Retain the traffic bound so even a
        # very large input cannot trigger a vector upload by size alone.
        per_element <- 144
        if (n %% 64 == 0) 0.75e9 else 0.80e9
      } else if (op == "matmul" && m == k && all(c(m, n) %% 64 == 0)) {
        0.90e9
      } else {
        1.15e9
      }
      worth_upload <- worth_upload && work >= max(launch, per_element * transferred)
    } else {
      worth_upload <- worth_upload && work >= max(1.05e9, 200 * transferred)
    }
  } else if (backend_name == "mlx") {
    # Older bridges copy both inputs a second time.
    worth_upload <- worth_upload && work >= 3e8 + 224 * transferred
  }
  if (!worth_upload && !self) {
    # Remember one exact pair of shapes alongside the general size rule.
    # Neither operand nor any computed data is retained.
    .amatrix_state$cold_limits[[op]][[6L]] <- c(x@Dim, as.integer(rhs))
  }
  worth_upload
}

.amatrix_calibration_sizes <- function(op) {
  sizes <- list(c(64L, 32L), c(128L, 64L), c(256L, 128L), c(512L, 256L), c(1024L, 512L))
  if (op %in% c("gemm", "crossprod")) {
    sizes <- c(sizes, list(c(2048L, 1024L), c(2048L, 2048L), c(4096L, 2048L)))
  }
  sizes
}

# Median time of one call in milliseconds. Short calls are repeated until a
# group is long enough for the clock, which ticks more slowly on Windows.
.amatrix_time_ms <- function(fn, reps, budget = 1,
                             resolution = if (.Platform$OS.type == "windows") 0.02 else 0.002) {
  run <- function(calls) {
    start <- Sys.time()
    for (i in seq_len(calls)) fn()
    max(0, as.numeric(Sys.time() - start, units = "secs"))
  }
  run(1L)
  calls <- 1L
  took <- run(calls)
  while (took < resolution && calls < 1e6) {
    calls <- calls * 4L
    took <- run(calls)
  }
  times <- numeric()
  while (length(times) < reps && (length(times) < 3L || sum(times) < budget)) {
    times <- c(times, run(calls))
  }
  stats::median(times) / calls * 1000
}

# Benchmark one (backend, op, size) cell. Returns a one-row list, or NULL if
# the backend does not run the cell. Both sides use the operators that users
# call, on newly wrapped matrices, because a backend's own functions can take a
# much slower path than the one the planner chooses.
.amatrix_benchmark_op <- function(be_name, be_obj, op, nr, nc, precision, n_reps, sparse_density = NA_real_) {
  sparse <- op %in% c("spmv", "spmm")
  # Regular values such as 1, 2, 3, ... give a matrix of rank two, which base
  # R's QR handles very slowly. These have full rank and use no random numbers.
  values <- function(nrow, ncol) matrix(sin(as.double(seq_len(nrow * ncol))^2), nrow, ncol)
  width_option <- if (sparse) "amatrix.calibration.spmm_rhs_width" else "amatrix.calibration.solve_rhs_width"
  rhs_width <- min(max(2L, getOption(width_option, 8L)), max(2L, nc))
  svd_rank <- min(nr, nc, max(1L, as.integer(getOption("amatrix.calibration.svd_rank", 16L))))

  X <- if (sparse) .amatrix_sparse_benchmark_matrix(nr, nc, density = sparse_density) else values(nr, nc)
  if (op %in% c("chol", "solve")) X <- crossprod(X) + diag(nc)
  Y <- switch(op,
    gemm = values(nc, nc),
    gemv = , spmv = values(nc, 1L),
    solve = , spmm = values(nc, rhs_width),
    NULL
  )
  on_backend <- function(z) {
    wrap <- if (inherits(z, "sparseMatrix")) as_adgCMatrix else as_adgeMatrix
    wrap(z, preferred_backend = be_name, policy = "auto", precision = precision)
  }
  on_cpu <- function(z) {
    wrap <- if (inherits(z, "sparseMatrix")) as_adgCMatrix else as_adgeMatrix
    wrap(z, preferred_backend = "cpu", policy = "cpu", precision = "strict")
  }
  base_op <- if (op %in% c("gemm", "gemv", "spmv", "spmm")) "matmul" else op
  if (!isTRUE(be_obj$supports(base_op, on_backend(X), y = if (!is.null(Y)) on_backend(Y)))) {
    return(NULL)
  }

  run <- switch(op,
    gemm = , gemv = , spmv = , spmm = function(wrap) wrap(X) %*% wrap(Y),
    crossprod = function(wrap) crossprod(wrap(X)),
    rowSums = function(wrap) rowSums(wrap(X)),
    colSums = function(wrap) colSums(wrap(X)),
    qr = function(wrap) qr(wrap(X)),
    chol = function(wrap) chol(wrap(X)),
    solve = function(wrap) solve(wrap(X), wrap(Y)),
    svd = function(wrap) svd(wrap(X), nu = svd_rank, nv = svd_rank)
  )
  # A result can stay on the device until it is read, so read it.
  read <- function(z) if (inherits(z, "Matrix")) as.matrix(z)[1L] else z

  # Put back the session's settings. Leave these runs out of an enclosing
  # trace, and keep a failure here from taking the backend out of use.
  old <- mget(c("calibration", "default_policy", "strict_scope", "execution"),
              envir = .amatrix_state, ifnotfound = list(NULL))
  health <- .amatrix_state$backend_health[[be_name]]
  on.exit({
    for (name in names(old)) assign(name, old[[name]], envir = .amatrix_state)
    if (!.amatrix_backend_health_eligible(be_name)) {
      .amatrix_state$backend_health[[be_name]] <- health
    }
  }, add = TRUE)
  .amatrix_state$execution <- NULL
  .amatrix_state$default_policy <- "auto"
  .amatrix_state$strict_scope <- FALSE
  # Let the backend run work that the size rules would give to the CPU.
  keys <- c("gemm", "gemv", "crossprod", "rowSums", "colSums", "qr", "chol", "solve", "svd",
            outer(c("spmv:", "spmm:"), c("ultra_sparse", "sparse", "semi_dense", "denseish"), paste0))
  .amatrix_state$calibration <- list(
    thresholds = structure(list(as.list(structure(numeric(length(keys)), names = keys))), names = be_name)
  )

  # An error ends the cell. Timing it would make a broken call look fast.
  events <- amatrix_trace(read(run(on_backend)))$events
  events <- events[events$backend == be_name, ]
  if (!all(events$success)) stop(events$reason[!events$success][[1L]], call. = FALSE)
  if (!nrow(events)) return(NULL)
  gpu_ms <- .amatrix_time_ms(function() read(run(on_backend)), n_reps)
  cpu_ms <- .amatrix_time_ms(function() read(run(on_cpu)), n_reps)

  density_value <- if (sparse) .amatrix_sparse_density(X) else NA_real_
  density_bucket <- if (sparse) .amatrix_sparse_density_bucket(density_value) else NA_character_
  list(
    backend  = be_name,
    op       = if (sparse) paste0(op, ":", density_bucket) else op,
    op_base  = op,
    nrow     = nr,
    ncol     = nc,
    nnz      = if (sparse) length(X@x) else NA_integer_,
    density  = density_value,
    density_bucket = density_bucket,
    elements = if (sparse) length(X@x) * ncol(Y) else .amatrix_benchmark_workload(op, nr, nc),
    cpu_ms   = cpu_ms,
    gpu_ms   = gpu_ms
  )
}

# For each op, find the smallest element count from which gpu_wins remains
# TRUE for all larger tested workloads. Returns Inf if GPU never wins.
.amatrix_derive_thresholds <- function(results, ops) {
  thresholds <- list()
  for (op in ops) {
    sub <- results[results$op == op, , drop = FALSE]
    if (nrow(sub) == 0L) next
    sub <- sub[order(sub$elements), ]
    winners <- which(sub$gpu_wins)
    if (length(winners) == 0L) {
      thresholds[[op]] <- Inf
      next
    }

    threshold_idx <- NA_integer_
    for (idx in winners) {
      if (all(sub$gpu_wins[idx:nrow(sub)])) {
        threshold_idx <- idx
        break
      }
    }

    thresholds[[op]] <- if (is.na(threshold_idx)) Inf else sub$elements[[threshold_idx]]
  }
  thresholds
}

.amatrix_normalize_calibration_ops <- function(ops) {
  stopifnot(is.character(ops), length(ops) >= 1L)
  ops <- vapply(ops, function(op) {
    if (identical(op, "matmul")) "gemm" else op
  }, character(1))

  allowed <- c("gemm", "gemv", "crossprod", "rowSums", "colSums", "qr", "chol", "solve", "svd", "spmv", "spmm")
  invalid <- setdiff(ops, allowed)
  if (length(invalid) > 0L) {
    stop(sprintf(
      "unsupported calibration ops: %s",
      paste(invalid, collapse = ", ")
    ), call. = FALSE)
  }

  unique(ops)
}

.amatrix_backend_supports_calibration_op <- function(backend, op) {
  caps <- backend$capabilities()
  if (op %in% c("gemm", "gemv", "spmv", "spmm")) {
    return("matmul" %in% caps)
  }
  op %in% caps
}

.amatrix_rhs_dims <- function(y) {
  if (is.null(y)) {
    return(NULL)
  }

  dims <- dim(y)
  if (is.null(dims)) {
    return(c(length(y), 1L))
  }

  if (length(dims) == 1L) {
    return(c(dims[[1L]], 1L))
  }

  dims
}

.amatrix_rhs_width <- function(y, op = "matmul") {
  if (identical(op, "tcrossprod") && length(dim(y)) == 2L) return(as.integer(nrow(y)))
  dims <- .amatrix_rhs_dims(y)
  if (is.null(dims)) {
    return(NA_integer_)
  }
  as.integer(dims[[2L]])
}

.amatrix_dispatch_signature <- function(x, op, y = NULL) {
  # A transposed sparse-by-dense product launches the same SpMM kernel.
  # Unary Gram matrices and sparse pairs have separate implementations.
  if (!identical(op, "matmul") &&
      !(op %in% c("crossprod", "tcrossprod") && inherits(x, "adgCMatrix") &&
        !is.null(y) && !inherits(y, "sparseMatrix"))) {
    return(op)
  }

  width <- .amatrix_rhs_width(y, op)
  if (inherits(x, "adgCMatrix")) {
    bucket <- .amatrix_sparse_density_bucket(x)
    if (!is.na(width) && width <= 1L) {
      return(paste0("spmv:", bucket))
    }
    return(paste0("spmm:", bucket))
  }

  if (!is.na(width) && width <= 1L) {
    return("gemv")
  }

  "gemm"
}

.amatrix_dispatch_workload <- function(x, op, y = NULL) {
  sig <- .amatrix_dispatch_signature(x, op, y = y)
  width <- .amatrix_rhs_width(y, op)
  width_eff <- if (is.na(width)) 1 else max(1, as.numeric(width))

  # Workloads are element counts and routinely exceed .Machine$integer.max
  # (e.g. 2000 x 1200 %*% 1200 x 1000), so all arithmetic is done in doubles.
  if (inherits(x, "adgCMatrix")) {
    nnz <- as.numeric(length(x@x))
    return(nnz * if (startsWith(sig, "spmm:")) width_eff else 1)
  }

  base_work <- as.numeric(nrow(x)) * as.numeric(ncol(x))
  if (identical(sig, "solve")) {
    return(base_work * width_eff)
  }
  if (identical(sig, "svd")) {
    return(base_work * min(nrow(x), ncol(x)))
  }
  if (sig %in% c("gemm")) {
    return(base_work * width_eff)
  }

  base_work
}

.amatrix_benchmark_workload <- function(op, nr, nc) {
  nr <- as.numeric(nr)
  nc <- as.numeric(nc)
  switch(op,
    gemm = nr * nc * nc,
    gemv = nr * nc,
    crossprod = nr * nc,
    rowSums = nr * nc,
    colSums = nr * nc,
    qr = nr * nc,
    chol = nc * nc,
    solve = nc * nc * min(max(2, getOption("amatrix.calibration.solve_rhs_width", 8L)), max(2, nc)),
    svd = nr * nc * min(nr, nc),
    spmv = nr * nc,
    spmm = nr * nc * nc,
    nr * nc
  )
}

.amatrix_sparse_density <- function(x) {
  stopifnot(inherits(x, "sparseMatrix"))
  total <- nrow(x) * ncol(x)
  if (total <= 0L) {
    return(0)
  }
  length(x@x) / total
}

.amatrix_sparse_density_bucket <- function(x) {
  density <- if (inherits(x, "sparseMatrix")) .amatrix_sparse_density(x) else as.double(x)

  if (!is.finite(density) || density <= 0.01) {
    return("ultra_sparse")
  }
  if (density <= 0.05) {
    return("sparse")
  }
  if (density <= 0.20) {
    return("semi_dense")
  }
  "denseish"
}

.amatrix_sparse_benchmark_matrix <- function(nr, nc, density = 0.05) {
  stopifnot(nr >= 1L, nc >= 1L, is.finite(density), density > 0, density <= 1)

  total <- nr * nc
  target <- max(1L, min(total, as.integer(ceiling(total * density))))
  # Scattered, but without using the caller's random numbers.
  positions <- order(sin(as.double(seq_len(total))^2))[seq_len(target)]
  rows <- ((positions - 1L) %% nr) + 1L
  cols <- ((positions - 1L) %/% nr) + 1L

  missing_cols <- setdiff(seq_len(nc), unique(cols))
  if (length(missing_cols) > 0L) {
    rows <- c(rows, (missing_cols * 31L) %% nr + 1L)
    cols <- c(cols, missing_cols)
  }

  vals <- seq_along(rows) / (length(rows) + 1L)
  Matrix::sparseMatrix(
    i = rows,
    j = cols,
    x = vals,
    dims = c(nr, nc),
    giveCsparse = TRUE
  )
}
