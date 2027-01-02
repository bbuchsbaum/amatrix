.amatrix_optional_backends_enabled <- function() {
  !identical(getOption("amatrix.optional_backends", TRUE), FALSE)
}

.amatrix_runtime_context <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  list(
    interactive = interactive(),
    direct_file_entry = any(startsWith(args, "--file=")),
    command_args = args
  )
}

.amatrix_optional_backend_specs <- function() {
  list(
    mlx = list(
      package = "amatrix.mlx",
      register_fun = "amatrix_mlx_register",
      disable_option = "amatrix.disable_mlx",
      probe_env = "AMATRIX_MLX_PROBE_GPU",
      enable_probe_fun = "amatrix_mlx_enable_gpu_probe",
      available_bridge = "amatrix_mlx_native_available_bridge",
      native_probe = TRUE,
      auto_probe = TRUE,
      contained_probe = TRUE
    ),
    metal = list(
      package = "amatrix.metal",
      register_fun = "amatrix_metal_register",
      disable_option = "amatrix.disable_metal"
    ),
    opencl = list(
      package = "amatrix.opencl",
      register_fun = "amatrix_opencl_register",
      disable_option = "amatrix.disable_opencl",
      probe_env = "AMATRIX_OPENCL_PROBE_GPU"
    ),
    arrayfire = list(
      package = "amatrix.arrayfire",
      register_fun = "amatrix_arrayfire_register",
      disable_option = "amatrix.disable_arrayfire"
    )
  )
}

# The driver interface shared by the core and its backend packages. Raise it
# here and in each backend's R/contract.R whenever a method is added that the
# core relies on, or when the meaning of an existing one changes. An older
# driver can otherwise return wrong values without any error.
.amatrix_backend_contract <- 2L

.amatrix_backend_install_call <- function(packages) {
  packages <- paste0('"', packages, '"', collapse = ", ")
  if (grepl(",", packages, fixed = TRUE)) packages <- sprintf("c(%s)", packages)
  sprintf(
    'install.packages(%s, repos = c("https://bbuchsbaum.r-universe.dev", "https://cloud.r-project.org"))',
    packages
  )
}

# NA when a backend package matches this core, otherwise the reason it cannot
# be used. Packages built before the contract existed do not declare one.
.amatrix_backend_contract_problem <- function(package, ns = asNamespace(package)) {
  found <- get0(".amatrix_backend_contract", envir = ns, inherits = FALSE)
  if (identical(as.integer(found), .amatrix_backend_contract)) {
    return(NA_character_)
  }
  # A newer driver means that the core is the package to update.
  stale <- if (length(found) == 1L && found > .amatrix_backend_contract) {
    "amatrix"
  } else {
    package
  }
  sprintf(
    "%s %s does not match amatrix %s, so it is not used. Update it with %s and restart R",
    package, getNamespaceVersion(ns), getNamespaceVersion("amatrix"),
    .amatrix_backend_install_call(stale)
  )
}

# For code that calls a backend package directly and not through the registry.
.amatrix_backend_package_usable <- function(package) {
  requireNamespace(package, quietly = TRUE) &&
    is.na(.amatrix_backend_contract_problem(package))
}

# Check only drivers defined by one of the backend packages. Other code may
# register its own implementation, under any name.
.amatrix_backend_source_package <- function(name, backend) {
  package <- .amatrix_optional_backend_specs()[[name]]$package
  if (is.null(package) || !isNamespaceLoaded(package)) return(NULL)
  home <- environment(backend$capabilities)
  if (is.null(home) || !identical(topenv(home), asNamespace(package))) return(NULL)
  package
}

# NA unless the package was compiled without its GPU library. Ask only after
# the backend was found to be unavailable: this query may itself probe.
.amatrix_backend_mock_reason <- function(name, spec = .amatrix_optional_backend_specs()[[name]]) {
  if (!isNamespaceLoaded(spec$package)) return(NA_character_)
  info <- tryCatch(
    get(sprintf("amatrix_%s_bridge_info", name), envir = asNamespace(spec$package))(),
    error = function(e) NULL
  )
  engine <- info$engine
  if (!is.character(engine) || length(engine) != 1L || !startsWith(engine, "mock")) {
    return(NA_character_)
  }
  fix <- switch(name,
    mlx = if (identical(Sys.info()[["sysname"]], "Darwin") && grepl("^aarch64|^arm64", R.version$arch)) {
      paste("Reinstall it with", .amatrix_backend_install_call(spec$package), "and restart R")
    } else {
      "MLX needs an Apple Silicon Mac and an Apple Silicon build of R"
    },
    metal = "Metal needs macOS",
    opencl = "Install the OpenCL headers and loader, then reinstall the package from source",
    arrayfire = "Install ArrayFire, then reinstall the package from source"
  )
  sprintf("%s was built without its GPU library and cannot use a GPU. %s", spec$package, fix)
}

.amatrix_optional_backend_probe_policy <- function(name, spec = NULL) {
  stopifnot(is.character(name), length(name) == 1L, nzchar(name))

  spec <- spec %||% .amatrix_optional_backend_specs()[[name]]
  context <- .amatrix_runtime_context()
  if (is.null(spec)) {
    return(list(allowed = TRUE, reason = NA_character_, context = context))
  }

  probe_env <- spec$probe_env %||% NA_character_
  probe_enabled <- !is.na(probe_env) &&
    identical(Sys.getenv(probe_env, unset = ""), "1")
  probe_opted_out <- !is.na(probe_env) &&
    identical(Sys.getenv(probe_env, unset = ""), "0")

  if (probe_opted_out) {
    return(list(
      allowed = FALSE,
      reason = sprintf("probe disabled via %s=0", probe_env),
      context = context
    ))
  }

  if (isTRUE(spec$auto_probe) &&
      !probe_enabled &&
      !isTRUE(getOption("amatrix.auto_probe", TRUE))) {
    return(list(
      allowed = FALSE,
      reason = sprintf(
        "auto probe disabled via options(amatrix.auto_probe = FALSE); set %s=1 or call amatrix_use_gpu() to probe explicitly",
        probe_env
      ),
      context = context
    ))
  }

  if (identical(name, "opencl") &&
      !probe_enabled &&
      !isTRUE(getOption("amatrix.opencl.available", FALSE))) {
    return(list(
      allowed = FALSE,
      reason = "probe disabled; call amatrix_use_gpu() or set AMATRIX_OPENCL_PROBE_GPU=1 for explicit probe runs",
      context = context
    ))
  }

  list(allowed = TRUE, reason = NA_character_, context = context)
}

.amatrix_optional_backend_enabled <- function(spec) {
  disable_option <- spec$disable_option
  if (is.null(disable_option) || !nzchar(disable_option)) {
    return(TRUE)
  }
  !isTRUE(tryCatch(getOption(disable_option, FALSE), error = function(e) FALSE))
}

.amatrix_contained_probe_cache <- new.env(parent = emptyenv())

# Keep the same installed packages, but skip startup profiles in the child.
.amatrix_probe_process <- function(expr, native = FALSE) {
  rscript <- file.path(R.home("bin"), "Rscript")
  # Set R_LIBS in the parent rather than via system2(env = ...): on Windows,
  # system2 pastes env strings into the command line as literal arguments
  # (there is no shell to interpret VAR=value prefixes), so the child would
  # receive "R_LIBS=..." as its script filename and fail to launch.
  old_rlibs <- Sys.getenv("R_LIBS", unset = NA)
  Sys.setenv(R_LIBS = paste(.libPaths(), collapse = .Platform$path.sep))
  on.exit({
    if (is.na(old_rlibs)) Sys.unsetenv("R_LIBS") else Sys.setenv(R_LIBS = old_rlibs)
  }, add = TRUE)
  tryCatch(
    suppressWarnings(system2(
      rscript,
      c("--vanilla", if (native) "--default-packages=NULL", "-e", shQuote(expr)),
      stdout = TRUE, stderr = TRUE, timeout = 60
    )),
    error = function(e) structure(character(), status = -1L)
  )
}

# ArrayFire can enumerate OpenCL devices while the dynamic loader resolves
# libaf, before the package's C++ exception handlers are active. Check the
# installed package once without enabling its optional GPU probe. Do not
# load it in this process if the child failed, even for an explicit request.
.amatrix_arrayfire_loadable <- function() {
  if (isNamespaceLoaded("amatrix.arrayfire")) return(TRUE)
  cache <- .amatrix_contained_probe_cache
  if (!is.null(cache$arrayfire_load)) return(cache$arrayfire_load)
  if (!nzchar(system.file(package = "amatrix.arrayfire"))) return(FALSE)
  out <- .amatrix_probe_process(
    'loadNamespace("amatrix.arrayfire"); cat("AMATRIX-LOAD-OK")'
  )
  ok <- is.null(attr(out, "status")) && any(out == "AMATRIX-LOAD-OK")
  if (!ok) {
    .amatrix_backend_health_mark(
      "arrayfire", "unprobed",
      sprintf("isolated ArrayFire library load failed (exit status %s)",
              attr(out, "status") %||% 0L)
    )
  }
  cache$arrayfire_load <- ok
  ok
}

# Run a backend's first GPU probe of the session in a disposable child
# process. A Metal/driver crash then kills the child, not the user's
# session; the backend is marked unavailable with an actionable reason
# and everything proceeds on CPU. The verdict is cached per session and
# exported to the probe env var so subsequent in-process availability
# checks are deterministic (and safe: a failed verdict hard-blocks
# in-process device init via <probe_env>=0).
.amatrix_contained_gpu_probe <- function(name, spec) {
  probe_env <- spec$probe_env %||% NA_character_
  bridge <- spec$available_bridge %||% NA_character_
  set_probe_env <- function(value) {
    env_args <- list(value)
    names(env_args) <- probe_env
    do.call(Sys.setenv, env_args)
  }

  cached <- get0(name, envir = .amatrix_contained_probe_cache, inherits = FALSE)
  if (!is.null(cached)) {
    # Drivers read the verdict from the flag. Export it again if the flag was
    # cleared, for example when withr::with_envvar() ended after the first
    # probe. Without it the driver stays undecided for the whole session and
    # the direct resident paths are skipped. Keep an explicit "0" or "1".
    if (!is.na(probe_env) && !nzchar(Sys.getenv(probe_env))) {
      set_probe_env(if (isTRUE(cached)) "1" else "0")
    }
    return(cached)
  }

  if (is.na(probe_env) || is.na(bridge)) {
    return(TRUE)
  }

  # An explicit user opt-in skips containment: trust the user.
  if (identical(Sys.getenv(probe_env, unset = ""), "1")) {
    assign(name, TRUE, envir = .amatrix_contained_probe_cache)
    return(TRUE)
  }

  # MLX's device probe is self-contained. Test the very same binary as
  # the parent, without reloading Matrix and registering backends in the
  # child. Keep the namespace path for drivers needing R initialization.
  expr <- spec$probe_expr
  native <- FALSE
  if (is.null(expr)) {
    loader <- call("loadNamespace", spec$package)
    if (isTRUE(spec$native_probe) && isNamespaceLoaded(spec$package)) {
      path <- getNamespaceInfo(spec$package, "DLLs")[[spec$package]][["path"]]
      if (!is.null(path) && file.exists(path)) {
        loader <- call("dyn.load", path)
        native <- TRUE
      }
    }
    expr <- sprintf(
      'Sys.setenv(%s = "1"); ok <- tryCatch({ %s; isTRUE(.Call("%s", PACKAGE = "%s")) }, error = function(e) FALSE); cat(if (ok) "AMATRIX-PROBE-OK" else "AMATRIX-PROBE-NO")',
      probe_env, deparse1(loader), bridge, spec$package
    )
  }
  out <- .amatrix_probe_process(expr, native = native)
  status <- attr(out, "status") %||% 0L

  verdict <- FALSE
  if (identical(status, 0L) && any(grepl("AMATRIX-PROBE-OK", out, fixed = TRUE))) {
    verdict <- TRUE
    set_probe_env("1")
  } else {
    set_probe_env("0")
    reason <- if (identical(status, 0L)) {
      sprintf("no usable GPU device (isolated %s probe)", name)
    } else {
      sprintf(
        "GPU probe crashed in isolated child process (exit status %s); %s disabled this session \u2014 set %s=1 to force an in-process probe",
        status, name, probe_env
      )
    }
    .amatrix_backend_health_mark(name, "unprobed", reason)
  }

  assign(name, verdict, envir = .amatrix_contained_probe_cache)
  verdict
}

.amatrix_activate_optional_backend_probe <- function(name, ns, spec) {
  if (isTRUE(spec$contained_probe) && !isTRUE(.amatrix_contained_gpu_probe(name, spec))) {
    return(invisible(FALSE))
  }

  fun_name <- spec$enable_probe_fun
  if (is.null(fun_name) || !nzchar(fun_name)) {
    return(invisible(FALSE))
  }

  enable_probe <- get0(fun_name, envir = ns, inherits = FALSE)
  if (!is.function(enable_probe)) {
    return(invisible(FALSE))
  }

  isTRUE(tryCatch(
    enable_probe(),
    error = function(e) {
      .amatrix_backend_health_mark(
        name,
        "unprobed",
        sprintf("gpu probe activation failed: %s", conditionMessage(e))
      )
      FALSE
    }
  ))
}

.amatrix_try_register_optional_backend <- function(name) {
  stopifnot(is.character(name), length(name) == 1L, nzchar(name))

  if (!.amatrix_optional_backends_enabled()) {
    return(FALSE)
  }

  if (exists(name, envir = .amatrix_state$backends, inherits = FALSE)) {
    return(TRUE)
  }

  spec <- .amatrix_optional_backend_specs()[[name]]
  if (is.null(spec)) {
    return(FALSE)
  }
  if (!.amatrix_optional_backend_enabled(spec)) {
    .amatrix_backend_health_mark(name, "unprobed", sprintf("disabled by option %s", spec$disable_option))
    return(FALSE)
  }

  policy <- .amatrix_optional_backend_probe_policy(name, spec)
  if (!isTRUE(policy$allowed)) {
    .amatrix_backend_health_mark(name, "unprobed", policy$reason)
    return(FALSE)
  }

  # Negative cache: a failed loadNamespace() costs ~0.2 ms and this function is
  # reached on every dispatch for objects that prefer an optional backend.
  # Remember per session that the package is not installed; amatrix_use_gpu()
  # clears the cache so a freshly installed backend is picked up.
  missing_pkgs <- .amatrix_state$backend_pkg_missing
  if (!isNamespaceLoaded(spec$package) && isTRUE(missing_pkgs[[spec$package]])) {
    return(FALSE)
  }

  if (identical(name, "arrayfire") && !.amatrix_arrayfire_loadable()) {
    if (is.null(.amatrix_contained_probe_cache$arrayfire_load)) {
      .amatrix_state$backend_pkg_missing[[spec$package]] <- TRUE
      .amatrix_backend_health_mark(name, "unprobed", "package amatrix.arrayfire not installed")
    }
    return(FALSE)
  }
  lib_locs <- unique(c(.libPaths(), .Library, .Library.site))
  ns <- tryCatch(
    loadNamespace(spec$package, lib.loc = lib_locs),
    error = function(e) {
      .amatrix_backend_health_mark(name, "unprobed", sprintf("namespace unavailable: %s", conditionMessage(e)))
      if (is.null(missing_pkgs)) missing_pkgs <- list()
      missing_pkgs[[spec$package]] <- TRUE
      .amatrix_state$backend_pkg_missing <- missing_pkgs
      NULL
    }
  )
  if (is.null(ns)) {
    return(FALSE)
  }

  mismatch <- .amatrix_backend_contract_problem(spec$package, ns)
  if (!is.na(mismatch)) {
    .amatrix_backend_health_mark(name, "unhealthy", mismatch)
    return(FALSE)
  }

  .amatrix_activate_optional_backend_probe(name, ns, spec)

  register_backend <- get0(spec$register_fun, envir = ns, inherits = FALSE)
  if (!is.function(register_backend)) {
    .amatrix_backend_health_mark(name, "unhealthy", sprintf("register function '%s' not found", spec$register_fun))
    return(FALSE)
  }

  isTRUE(tryCatch({
    register_backend(overwrite = TRUE)
    exists(name, envir = .amatrix_state$backends, inherits = FALSE)
  }, error = function(e) {
    .amatrix_backend_health_mark(name, "unhealthy", sprintf("registration error: %s", conditionMessage(e)))
    FALSE
  }))
}

# Index static lower bounds once. A hit can only exclude a device for a
# cold input. The native reader checks the live backend identity, policy,
# residency and override options before relying on these bounds.
.amatrix_index_cold_support <- function(name, backend) {
  index <- .amatrix_state$cold_support
  # Only the first automatic choice can prove a preference by itself.
  # The opt-in query must be non-throwing and must not initiate discovery.
  # Its two public methods must still be the ones that supplied the hint.
  if (identical(name, .amatrix_auto_fast_backend_order()[[1L]])) {
    probe <- attr(backend, "amatrix.fast_probe", exact = TRUE)
    .amatrix_state$first_fast <- if (is.list(probe) && is.function(probe$ready) &&
        is.symbol(probe$override) && identical(probe$available, backend$available) &&
        identical(probe$precision_modes, backend$precision_modes)) {
      # Use the prepared expression only for the callback that provided
      # it. Older drivers and replacements still use the live closure.
      session <- probe[["session"]]
      ready <- if (is.environment(session) && identical(session$ready, probe$ready)) {
        session
      } else probe$ready
      list(backend, as.name(name), name, probe$override, ready)
    }
    # A short reduction may read the driver's shared buffer directly.
    # Use that callback only while the corresponding methods are intact.
    shared <- attr(backend, "amatrix.shared_margin", exact = TRUE)
    eligible <- !is.null(.amatrix_state$first_fast) && is.list(shared) &&
      is.function(shared$reduce) && is.list(shared$methods) &&
      identical(shared$methods, backend[names(shared$methods)])
    # Use the driver's input-aware reduction only when the installed
    # Matrix treats both NA and NaN inputs as NA. Older drivers and
    # Matrix versions keep the original ambiguous-result fallback.
    exact <- if (eligible && isTRUE(.amatrix_state$nan_as_missing) &&
                 is.function(shared[["reduce_matrix"]])) shared[["reduce_matrix"]]
    .amatrix_state$matrix_margin <- exact
    .amatrix_state$shared_margin <- if (!is.null(exact)) exact else if (eligible) shared$reduce
  }
  supports <- backend[["supports"]]
  dense <- attr(supports, "amatrix.dense_min_dim", exact = TRUE)
  sparse <- attr(supports, "amatrix.sparse_min_nnz", exact = TRUE)
  if (is.null(dense) && is.null(sparse)) {
    if (exists(name, envir = index, inherits = FALSE)) rm(list = name, envir = index)
    return(invisible(NULL))
  }

  # Field and operation order are shared with cold_support and dense_cpu.
  floors <- flag <- NULL
  if (is.list(dense) && !is.object(dense) && is.symbol(dense[["override"]])) {
    flag <- dense[["override"]]
    ops <- c("matmul", "crossprod", "tcrossprod", "ewise", "rowSums", "colSums",
             "solve", "solve_rhs")
    floors <- vapply(ops, function(op) {
      value <- dense[[op]]
      if (!is.object(value) && is.numeric(value) && length(value) == 1L) {
        as.double(value)
      } else NA_real_
    }, 0)
  }
  cached <- attr(backend[["supports_resident"]], "amatrix.cached_margin_max", exact = TRUE)
  if (!is.object(cached) && is.numeric(cached) && length(cached) == 1L &&
      is.finite(cached) && cached > 0) {
    cached <- as.double(cached)
  } else cached <- NULL
  index[[name]] <- list(backend = backend, dense = floors, override = flag, sparse = sparse,
                        cached_margin_max = cached)
  invisible(NULL)
}

#' Register a backend with the amatrix dispatch system
#'
#' Adds a named backend to the session backend registry. The backend
#' must be a named list containing all required callable fields. Once
#' registered, the backend is available for dispatch by any
#' \code{aMatrix} object whose \code{preferred_backend} or \code{policy}
#' slot names it.
#'
#' @param name Character string. Unique identifier for the backend
#'   (e.g. \code{"mlx"}, \code{"opencl"}).
#' @param backend Named list implementing the backend contract. Required
#'   fields: \code{capabilities}, \code{features}, \code{precision_modes}
#'   (each a zero-argument function returning a character vector),
#'   \code{available} (zero-argument logical function), \code{supports},
#'   \code{am_matmul}, \code{crossprod}, \code{tcrossprod}, \code{am_ewise},
#'   \code{rowSums}, \code{colSums}.
#'   For GPU policies, a custom backend supplies \code{is_gpu()} to
#'   confirm the active device and \code{execution_device(op, path)}
#'   to report \code{"gpu"}, \code{"cpu"}, \code{"unknown"} or
#'   \code{"fallback"} after a dispatch. Sparse products use
#'   \code{"spmm"} as the operation key. Only confirmed GPU operations
#'   satisfy \code{"gpu-required"}. An optional \code{ignore_size}
#'   argument to \code{supports} can bypass performance thresholds
#'   while retaining validity and capability checks.
#' @param overwrite Logical. Allow replacement of an existing registration
#'   with the same \code{name}. Default \code{FALSE}.
#'
#' @return Invisibly, \code{name}.
#'
#' @examples
#' # Minimal no-op backend for illustration only
#' noop <- list(
#'   capabilities   = function() character(),
#'   features       = function() character(),
#'   precision_modes = function() "strict",
#'   available      = function() FALSE,
#'   supports       = function(op, x, y = NULL) FALSE,
#'   matmul         = function(x, y) x,
#'   crossprod      = function(x, y = NULL) x,
#'   tcrossprod     = function(x, y = NULL) x,
#'   ewise          = function(x, y, op) x,
#'   rowSums        = function(x) numeric(nrow(x)),
#'   colSums        = function(x) numeric(ncol(x))
#' )
#' amatrix_register_backend("noop_test", noop, overwrite = TRUE)
#'
#' @seealso \code{\link{amatrix_backend_names}},
#'   \code{\link{amatrix_backend_status}}
#' @export
amatrix_register_backend <- function(name, backend, overwrite = FALSE) {
  stopifnot(is.character(name), length(name) == 1L, nzchar(name))

  .bad_backend <- function(msg) {
    stop(errorCondition(msg, class = "amatrix_bad_backend", call = sys.call(-1L)))
  }

  if (!is.list(backend)) {
    .bad_backend("backend must be a named list")
  }

  required_fields <- c(
    "capabilities",
    "features",
    "precision_modes",
    "available",
    "supports",
    "matmul",
    "crossprod",
    "tcrossprod",
    "ewise",
    "rowSums",
    "colSums"
  )
  missing_fields <- setdiff(required_fields, names(backend))
  if (length(missing_fields) > 0L) {
    .bad_backend(sprintf("backend is missing required fields: %s", paste(missing_fields, collapse = ", ")))
  }

  if (!is.function(backend$capabilities)) {
    stop("backend$capabilities must be a function")
  }
  if (!is.function(backend$features)) {
    stop("backend$features must be a function")
  }
  if (!is.function(backend$precision_modes)) {
    stop("backend$precision_modes must be a function")
  }

  backend_capabilities <- backend$capabilities()
  backend_features <- backend$features()
  backend_precision_modes <- backend$precision_modes()
  if (!is.character(backend_capabilities)) {
    stop("backend$capabilities() must return a character vector")
  }
  if (!is.character(backend_features)) {
    stop("backend$features() must return a character vector")
  }
  if (!is.character(backend_precision_modes)) {
    stop("backend$precision_modes() must return a character vector")
  }
  if (length(backend_precision_modes) == 0L) {
    stop("backend$precision_modes() must return at least one precision mode")
  }
  if (!all(backend_precision_modes %in% .amatrix_valid_precisions)) {
    stop(sprintf(
      "backend$precision_modes() must be a subset of: %s",
      paste(.amatrix_valid_precisions, collapse = ", ")
    ))
  }

  source_package <- .amatrix_backend_source_package(name, backend)
  if (!is.null(source_package)) {
    mismatch <- .amatrix_backend_contract_problem(source_package)
    if (!is.na(mismatch)) {
      .amatrix_backend_health_mark(name, "unhealthy", mismatch)
      warning(warningCondition(mismatch, class = "amatrix_backend_mismatch", call = NULL))
      return(invisible(name))
    }
  }

  exists_already <- exists(name, envir = .amatrix_state$backends, inherits = FALSE)
  if (exists_already && !overwrite) {
    stop(errorCondition(
      sprintf("backend '%s' is already registered", name),
      class = c("amatrix_backend_exists", "amatrix_bad_backend"),
      call = NULL
    ))
  }

  assign(name, backend, envir = .amatrix_state$backends)
  .amatrix_index_cold_support(name, backend)
  # Uncalibrated thresholds depend on the active upload implementation.
  # A backend can change under the same name, including after lazy discovery.
  .amatrix_state$cold_limits <- new.env(hash = FALSE, parent = emptyenv())
  # A verdict on an earlier driver, or on a package that was refused, does not
  # apply to this one.
  if (!is.null(.amatrix_state$backend_health)) {
    .amatrix_state$backend_health[[name]] <- NULL
  }
  if (isTRUE(exists_already)) {
    calibration <- .amatrix_state$calibration
    if (!is.null(calibration)) {
      if (!is.null(calibration$thresholds)) {
        calibration$thresholds[[name]] <- NULL
      }
      calibration$tested[[name]] <- NULL
      if (is.data.frame(calibration$results) && "backend" %in% names(calibration$results)) {
        calibration$results <- calibration$results[calibration$results$backend != name, , drop = FALSE]
      }
      .amatrix_state$calibration <- calibration
    }

    .amatrix_cache_clear()
  }
  invisible(name)
}

.amatrix_get_backend <- function(name) {
  backend <- get0(name, envir = .amatrix_state$backends, inherits = FALSE)
  if (is.null(backend) && isTRUE(.amatrix_try_register_optional_backend(name))) {
    backend <- get0(name, envir = .amatrix_state$backends, inherits = FALSE)
  }
  if (is.null(backend)) {
    stop(sprintf("backend '%s' is not registered", name))
  }
  backend
}

#' List names of all registered backends
#'
#' Returns the names of every backend currently in the session registry.
#' When optional backends are enabled (the default), this also attempts
#' to auto-register any installed optional backend packages before
#' returning the list.
#'
#' @return Character vector of registered backend names, sorted
#'   alphabetically. Always includes at least \code{"cpu"}.
#'
#' @examples
#' amatrix_backend_names()
#'
#' @seealso \code{\link{amatrix_backend_status}},
#'   \code{\link{amatrix_register_backend}}
#' @export
amatrix_backend_names <- function() {
  if (.amatrix_optional_backends_enabled()) {
    invisible(lapply(names(.amatrix_optional_backend_specs()), .amatrix_try_register_optional_backend))
  }
  sort(ls(envir = .amatrix_state$backends, all.names = FALSE))
}

#' Query the capabilities of a registered backend
#'
#' Returns the unique capability strings advertised by the named backend,
#' as reported by its \code{capabilities()} function.
#'
#' @param name Character string. Name of a registered backend.
#'
#' @return Character vector of capability identifiers (e.g.
#'   \code{"matmul"}, \code{"svd"}).
#'
#' @examples
#' amatrix_backend_capabilities("cpu")
#'
#' @seealso \code{\link{amatrix_backend_features}},
#'   \code{\link{amatrix_backend_status}}
#' @export
amatrix_backend_capabilities <- function(name) {
  stopifnot(is.character(name), length(name) == 1L, nzchar(name))
  backend <- .amatrix_get_backend(name)
  unique(backend$capabilities())
}

#' Query the features of a registered backend
#'
#' Returns the unique feature strings advertised by the named backend,
#' as reported by its \code{features()} function. Features describe
#' optional capabilities such as sparse residency or deferred execution.
#'
#' @param name Character string. Name of a registered backend.
#'
#' @return Character vector of feature identifiers.
#'
#' @examples
#' amatrix_backend_features("cpu")
#'
#' @seealso \code{\link{amatrix_backend_capabilities}},
#'   \code{\link{amatrix_backend_status}}
#' @export
amatrix_backend_features <- function(name) {
  stopifnot(is.character(name), length(name) == 1L, nzchar(name))
  backend <- .amatrix_get_backend(name)
  unique(backend$features())
}

#' Query the precision modes supported by a registered backend
#'
#' Returns the precision mode strings advertised by the named backend.
#' Valid values are \code{"strict"} (double precision) and \code{"fast"}
#' (single/mixed precision).
#'
#' @param name Character string. Name of a registered backend.
#'
#' @return Character vector of precision mode identifiers, a subset of
#'   \code{c("strict", "fast")}.
#'
#' @examples
#' amatrix_backend_precision_modes("cpu")
#'
#' @seealso \code{\link{amatrix_backend_capabilities}},
#'   \code{\link{amatrix_backend_status}}
#' @export
amatrix_backend_precision_modes <- function(name) {
  stopifnot(is.character(name), length(name) == 1L, nzchar(name))
  backend <- .amatrix_get_backend(name)
  unique(backend$precision_modes())
}

# A backend's available() probe may itself error in degraded environments
# (e.g. its namespace loaded without the compiled bridge, so .Call cannot
# resolve the native symbol). Status, policy, and planning must treat a
# throwing probe as "not available" — never propagate the error.
.amatrix_backend_available_safe <- function(backend) {
  isTRUE(tryCatch(backend$available(), error = function(e) FALSE))
}

#' Summarise the status of registered backends
#'
#' Returns a data.frame with one row per backend describing its
#' availability, supported precision modes, features, capabilities,
#' and whether it supports GPU residency.
#'
#' @param names Character vector of backend names to query. When
#'   \code{NULL} (default) all registered backends are included,
#'   with optional backends auto-registered first if possible.
#'
#' @return A data.frame with columns:
#'   \describe{
#'     \item{name}{Character. Backend identifier.}
#'     \item{available}{Logical. Whether the backend reports itself
#'       as available on this machine.}
#'     \item{precision_modes}{Character. Comma-separated precision
#'       modes (\code{"strict"}, \code{"fast"}).}
#'     \item{features}{Character. Comma-separated feature strings.}
#'     \item{residency_capable}{Logical. Whether the backend
#'       supports GPU-resident matrix storage.}
#'     \item{capabilities}{Character. Comma-separated operation
#'       capability strings.}
#'   }
#'
#' @examples
#' amatrix_backend_status()
#' amatrix_backend_status("cpu")
#'
#' @seealso \code{\link{amatrix_backend_names}},
#'   \code{\link{amatrix_register_backend}}
#' @export
amatrix_backend_status <- function(names = NULL) {
  if (is.null(names)) {
    if (.amatrix_optional_backends_enabled()) {
      invisible(lapply(names(.amatrix_optional_backend_specs()), .amatrix_try_register_optional_backend))
    }
    names <- sort(unique(c(
      ls(envir = .amatrix_state$backends, all.names = FALSE),
      names(.amatrix_optional_backend_specs())
    )))
  }

  stopifnot(is.character(names))

  rows <- lapply(names, function(name) {
    spec <- .amatrix_optional_backend_specs()[[name]]
    backend <- tryCatch(.amatrix_get_backend(name), error = function(e) NULL)
    if (is.null(backend) && is.null(spec)) {
      stop(sprintf("backend '%s' is not registered", name))
    }
    health <- .amatrix_backend_health_get(name)

    if (is.null(backend)) {
      policy <- if (!is.null(spec)) .amatrix_optional_backend_probe_policy(name, spec) else NULL
      return(data.frame(
        name = name,
        available = FALSE,
        health = health$status,
        health_reason = health$reason %||% if (!is.null(policy)) policy$reason else NA_character_,
        precision_modes = NA_character_,
        features = NA_character_,
        residency_capable = FALSE,
        capabilities = NA_character_,
        stringsAsFactors = FALSE
      ))
    }

    policy <- if (!is.null(spec)) .amatrix_optional_backend_probe_policy(name, spec) else NULL
    available <- if (!is.null(policy) && !isTRUE(policy$allowed)) {
      if (identical(health$status, "unprobed") && is.na(health$reason)) {
        .amatrix_backend_health_mark(name, "unprobed", policy$reason)
        health <- .amatrix_backend_health_get(name)
      }
      FALSE
    } else {
      .amatrix_backend_available_safe(backend)
    }

    data.frame(
      name = name,
      available = available,
      health = health$status,
      health_reason = health$reason %||% NA_character_,
      precision_modes = paste(amatrix_backend_precision_modes(name), collapse = ","),
      features = paste(amatrix_backend_features(name), collapse = ","),
      residency_capable = .amatrix_backend_residency_capable(backend),
      capabilities = paste(amatrix_backend_capabilities(name), collapse = ","),
      stringsAsFactors = FALSE
    )
  })

  do.call(rbind, rows)
}

# ============================================================================
# Track 5: Backend health, fallback telemetry, and honest tiering
# ============================================================================
#
# Infrastructure for the three Track 5 contracts:
#
#   1. Health state:        Every backend has a health record. Default is
#                           "unprobed". A runtime failure in dispatch marks
#                           it "unhealthy:<reason>"; a successful canary
#                           probe or a clean dispatch marks it "healthy".
#                           amatrix_backend_status() surfaces this.
#
#   2. Fallback telemetry:  When a backend call fails and dispatch falls
#                           back to CPU, a structured event is appended to
#                           .amatrix_state$fallback_log. amatrix_fallback_log()
#                           returns the log as a data.frame. The conformance
#                           suite asserts the log is empty after a clean run —
#                           a non-empty log means a backend claimed support
#                           for an op it cannot actually execute.
#
#   3. Canary probe:        amatrix_backend_health_probe(name) runs a small
#                           10x10 matmul + residual check against base R
#                           and marks the backend healthy/unhealthy.
#
# See planning_docs/quality-tracking.md §7 (stop-ship rule 7) and §8.

.amatrix_backend_health_init <- function() {
  if (is.null(.amatrix_state$backend_health)) {
    .amatrix_state$backend_health <- new.env(parent = emptyenv())
  }
  if (is.null(.amatrix_state$fallback_log)) {
    .amatrix_state$fallback_log <- list()
  }
  invisible()
}

.amatrix_backend_health_mark <- function(name, status, reason = NULL) {
  .amatrix_backend_health_init()
  .amatrix_state$backend_health[[name]] <- list(
    status = status,
    reason = reason,
    timestamp = Sys.time()
  )
  invisible()
}

.amatrix_backend_health_get <- function(name) {
  .amatrix_backend_health_init()
  rec <- .amatrix_state$backend_health[[name]]
  if (is.null(rec)) {
    return(list(status = "unprobed", reason = NA_character_, timestamp = NA))
  }
  rec
}

#' Run a canary health probe against a registered backend
#'
#' Executes a small matmul round-trip against the named backend and
#' compares the result to the base R reference. On success the backend
#' is marked \code{healthy}; on failure it is marked
#' \code{unhealthy:<reason>}. Subsequent calls to
#' \code{amatrix_backend_status()} reflect the recorded health.
#'
#' The probe is intentionally tiny (10x10 double-precision matmul) so it
#' completes in milliseconds even on cold GPU. It is not a benchmark; it
#' is a liveness check.
#'
#' @param name Character string. Name of a registered backend.
#' @param tol Numeric. Residual tolerance for the probe, default
#'   \code{1e-8} (float64) or \code{1e-4} (if the backend only supports
#'   fast precision).
#'
#' @return Invisibly, the health record as a list with elements
#'   \code{status}, \code{reason}, \code{timestamp}.
#'
#' @examples
#' amatrix_backend_health_probe("cpu")
#'
#' @seealso \code{\link{amatrix_backend_status}},
#'   \code{\link{amatrix_fallback_log}}
#' @export
amatrix_backend_health_probe <- function(name, tol = NULL) {
  stopifnot(is.character(name), length(name) == 1L, nzchar(name))

  backend <- tryCatch(.amatrix_get_backend(name), error = function(e) NULL)
  if (is.null(backend)) {
    .amatrix_backend_health_mark(name, "unhealthy", "not registered")
    return(invisible(.amatrix_backend_health_get(name)))
  }

  availability <- tryCatch(backend$available(), error = function(e) e)
  if (inherits(availability, "error")) {
    .amatrix_backend_health_mark(
      name, "unhealthy",
      sprintf("backend$available() errored: %s", conditionMessage(availability))
    )
    return(invisible(.amatrix_backend_health_get(name)))
  }
  if (!isTRUE(availability)) {
    .amatrix_backend_health_mark(name, "unhealthy", "backend$available() returned FALSE")
    return(invisible(.amatrix_backend_health_get(name)))
  }

  if (!is.function(backend$matmul)) {
    .amatrix_backend_health_mark(name, "unhealthy", "backend$matmul is not a function")
    return(invisible(.amatrix_backend_health_get(name)))
  }

  # Determine tolerance from precision modes.
  modes <- tryCatch(unique(backend$precision_modes()), error = function(e) character())
  if (is.null(tol)) {
    tol <- if ("strict" %in% modes) 1e-8 else 1e-4
  }

  canary <- tryCatch({
    # Deterministic, well-scaled canary operands. Deliberately not drawn
    # from R's RNG so probing never alters the user's random stream.
    x_host <- matrix(sin(seq_len(100L)), nrow = 10L, ncol = 10L)
    y_host <- matrix(cos(seq_len(100L) * 0.7), nrow = 10L, ncol = 10L)
    x_a <- new_adgeMatrix(x_host, preferred_backend = name,
                          policy = "cpu", precision = if ("strict" %in% modes) "strict" else "fast")
    y_a <- new_adgeMatrix(y_host, preferred_backend = name,
                          policy = "cpu", precision = if ("strict" %in% modes) "strict" else "fast")
    result <- backend$matmul(x_a, y_a)
    host_result <- if (inherits(result, "aMatrix")) as.matrix(result)
      else if (inherits(result, "Matrix")) as.matrix(result)
      else result
    reference <- x_host %*% y_host
    max_err <- max(abs(host_result - reference))
    if (!is.finite(max_err) || max_err > tol) {
      list(ok = FALSE, reason = sprintf("canary residual %.2e exceeds tol %.2e", max_err, tol))
    } else {
      list(ok = TRUE, reason = NULL)
    }
  }, error = function(e) {
    list(ok = FALSE, reason = sprintf("canary error: %s", conditionMessage(e)))
  })

  if (isTRUE(canary$ok)) {
    .amatrix_backend_health_mark(name, "healthy", NULL)
  } else {
    .amatrix_backend_health_mark(name, "unhealthy", canary$reason)
  }

  invisible(.amatrix_backend_health_get(name))
}

# ---------------------------------------------------------------------------
# Fallback telemetry
# ---------------------------------------------------------------------------

.amatrix_log_fallback <- function(op, backend, reason,
                                  from_backend = NULL, to_backend = "cpu") {
  .amatrix_backend_health_init()
  .amatrix_execution_event(op, backend, "fallback", NA_character_, reason)
  # Keep the most recent entries only: a persistently failing backend would
  # otherwise grow this list for the life of the session.
  if (length(.amatrix_state$fallback_log) >= 1000L) {
    .amatrix_state$fallback_log <- utils::tail(.amatrix_state$fallback_log, 999L)
  }
  idx <- length(.amatrix_state$fallback_log) + 1L
  .amatrix_state$fallback_log[[idx]] <- list(
    timestamp = Sys.time(),
    op = op,
    from_backend = from_backend %||% backend,
    to_backend = to_backend,
    reason = reason
  )
  invisible()
}

#' Return the amatrix backend fallback log
#'
#' The fallback log records every runtime fall-through from a preferred
#' backend to the CPU reference path. A non-empty log after a clean
#' conformance run is a stop-ship condition: it means a backend claimed
#' support for an op it cannot actually execute, so the result silently
#' came from a different backend than the one that was requested.
#'
#' @return A data.frame with columns \code{timestamp}, \code{op},
#'   \code{from_backend}, \code{to_backend}, \code{reason}. Zero rows
#'   means no fallbacks have been recorded.
#'
#' @examples
#' amatrix_fallback_log()
#' amatrix_fallback_log_reset()
#'
#' @seealso \code{\link{amatrix_fallback_log_reset}},
#'   \code{\link{amatrix_backend_health_probe}}
#' @export
amatrix_fallback_log <- function() {
  .amatrix_backend_health_init()
  events <- .amatrix_state$fallback_log
  if (length(events) == 0L) {
    return(data.frame(
      timestamp = as.POSIXct(character(0)),
      op = character(0),
      from_backend = character(0),
      to_backend = character(0),
      reason = character(0),
      stringsAsFactors = FALSE
    ))
  }
  do.call(rbind, lapply(events, function(e) {
    data.frame(
      timestamp = e$timestamp,
      op = e$op %||% NA_character_,
      from_backend = e$from_backend %||% NA_character_,
      to_backend = e$to_backend %||% NA_character_,
      reason = e$reason %||% NA_character_,
      stringsAsFactors = FALSE
    )
  }))
}

#' Clear the amatrix backend fallback log
#'
#' Resets the fallback log to empty. Typically called at the start of a
#' test block to isolate the assertion that the log is empty after a
#' clean run.
#'
#' @return Invisibly, \code{NULL}.
#'
#' @examples
#' amatrix_fallback_log_reset()
#' nrow(amatrix_fallback_log())
#'
#' @seealso \code{\link{amatrix_fallback_log}}
#' @export
amatrix_fallback_log_reset <- function() {
  .amatrix_backend_health_init()
  .amatrix_state$fallback_log <- list()
  invisible()
}
