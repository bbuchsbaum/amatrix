# User-facing GPU enablement and diagnostics.
#
# amatrix_use_gpu() is the documented one-liner that turns on GPU
# acceleration: it walks the fast-backend preference order, enables and
# health-probes each installed backend (explicit user consent, so
# opt-in backends like opencl/arrayfire get their probe env set), and
# adopts the first healthy one as the session default.
#
# amatrix_gpu_status() is the one-call answer to "why am I not on the
# GPU?": a per-backend table of installed/registered/available/health
# with the registry's recorded reasons.

.amatrix_backend_enable_wrappers <- c(
  mlx = "amatrix_mlx_enable_gpu_probe",
  metal = "amatrix_metal_enable_probe",
  arrayfire = "amatrix_arrayfire_enable_probe",
  opencl = "amatrix_opencl_enable_probe"
)

# When the OpenCL backend has probed a device but CLBlast could not be loaded,
# GPU BLAS and linear algebra silently fall back to the CPU reference path.
# Surface that so amatrix_gpu_status()/amatrix_use_gpu() can point the user at
# amatrix_install_clblast(). Returns NA_character_ when not applicable. Fully
# defensive: never errors, and stays silent unless the opencl namespace is
# loaded and has actually probed OpenCL without CLBlast.
.amatrix_opencl_clblast_hint <- function() {
  if (!isNamespaceLoaded("amatrix.opencl")) {
    return(NA_character_)
  }
  info <- tryCatch(
    get("amatrix_opencl_availability_reason",
        envir = asNamespace("amatrix.opencl"))(),
    error = function(e) NULL
  )
  if (is.list(info) && isTRUE(info$opencl_loaded) && !isTRUE(info$clblast_loaded)) {
    return(paste0(
      "OpenCL device present but CLBlast not loaded, so GPU BLAS and linear ",
      "algebra fall back to the CPU; run amatrix.opencl::amatrix_install_clblast() ",
      "to enable them"
    ))
  }
  NA_character_
}

# ArrayFire also ships a CPU runtime, which reports a device and passes the
# health canary like any GPU. Ask which runtime is active. TRUE only when
# the driver positively answers "CPU" (AF_BACKEND_CPU = 1).
.amatrix_arrayfire_on_cpu <- function(ns) {
  active <- get0("amatrix_arrayfire_active_backend", envir = ns, inherits = FALSE)
  is.function(active) &&
    isTRUE(tryCatch(as.integer(active()) == 1L, error = function(e) FALSE))
}

.amatrix_arrayfire_cpu_reason <- paste0(
  "ArrayFire is using its CPU runtime, not a GPU; if this machine has a ",
  "supported GPU, set AMATRIX_ARRAYFIRE_BACKEND to its runtime (e.g. \"cuda\")"
)

# Undo a probe that amatrix_use_gpu() switched on, so that a refused CPU
# runtime cannot be picked up later by automatic "fast" dispatch. A probe
# the user had already enabled is left alone.
.amatrix_arrayfire_restore_probe <- function(ns, probe_env, enable_option) {
  options(amatrix.enable_arrayfire = enable_option)
  if (identical(probe_env, "1")) return(invisible())
  if (is.na(probe_env)) {
    Sys.unsetenv("AMATRIX_ARRAYFIRE_PROBE_GPU")
  } else {
    Sys.setenv(AMATRIX_ARRAYFIRE_PROBE_GPU = probe_env)
  }
  clear <- get0(".amatrix_arrayfire_probe_cache_clear", envir = ns, inherits = FALSE)
  if (is.function(clear)) clear()
  invisible()
}

# A backend may be usable for CPU computation without a GPU. Avoid
# treating availability overrides or a passing CPU canary as hardware.
.amatrix_gpu_device <- function(name, backend) {
  if (identical(name, "cpu")) return(FALSE)
  tryCatch({
    if (is.function(backend$is_gpu)) return(isTRUE(backend$is_gpu()))
    pkg <- paste0("amatrix.", name)
    if (!isNamespaceLoaded(pkg)) return(FALSE)
    ns <- asNamespace(pkg)
    switch(name,
      arrayfire = identical(ns$amatrix_arrayfire_active_backend(), 2L),
      opencl = {
        if (!isTRUE(ns$amatrix_opencl_native_available())) return(FALSE)
        info <- ns$amatrix_opencl_availability_reason()
        # Older drivers only permit CPU devices with this test switch.
        isTRUE(info$is_gpu %||% (Sys.getenv("AMATRIX_OPENCL_ALLOW_CPU_DEVICE") != "1"))
      },
      mlx = isTRUE(ns$amatrix_mlx_native_available()),
      metal = isTRUE(ns$amatrix_metal_native_available()),
      FALSE)
  }, error = function(e) FALSE)
}

.amatrix_gpu_install_hint <- function() {
  mac <- identical(Sys.info()[["sysname"]], "Darwin") &&
    identical(Sys.info()[["machine"]], "arm64")
  if (mac) {
    package <- "amatrix.mlx"
    backend_hint <- "amatrix.mlx (Apple Silicon GPU via MLX)"
  } else {
    package <- "amatrix.opencl"
    backend_hint <- "amatrix.opencl (portable OpenCL) or amatrix.arrayfire (ArrayFire)"
  }
  sprintf("no GPU backend packages installed; install %s, e.g. %s",
          backend_hint, .amatrix_backend_install_call(package))
}

#' Enable GPU acceleration for this session
#'
#' Finds, enables, and health-checks an installed GPU backend, then
#' adopts it as the session default for \code{"fast"}-precision work.
#' On Apple Silicon with \pkg{amatrix.mlx} installed this is usually
#' unnecessary: MLX probing is on by default and activates on first
#' use. Call this for the opt-in backends (\pkg{amatrix.opencl},
#' \pkg{amatrix.arrayfire}, \pkg{amatrix.metal}), to force a specific
#' backend, or to get an explicit confirmation line.
#'
#' GPU backends compute in float32 (\code{"fast"} precision, conformance
#' tolerance ~1e-4); \code{"strict"} float64 work always stays on the
#' CPU reference backend regardless of this setting.
#'
#' Activation preserves session precision unless explicitly requested.
#' Naming a backend sets the session policy on success. Use
#' \code{amatrix_set_default_policy("auto")} to restore automatic routing.
#'
#' ArrayFire can also run on its own CPU runtime, which is its default on
#' Apple Silicon. That runtime is not accepted as a GPU: it is skipped, the
#' session defaults stay as they were, and \code{\link{amatrix_gpu_status}}
#' gives the reason.
#'
#' @param backend Optional backend name (\code{"mlx"}, \code{"metal"},
#'   \code{"arrayfire"}, \code{"opencl"}). Default \code{NULL} tries
#'   the automatic preference order and adopts the first healthy one.
#'   When MLX is chosen automatically, large sparse products with a wide
#'   dense right-hand side can also use Metal. The first such product
#'   probes Metal in isolation. Naming a backend disables this selection.
#' @param quiet Logical; suppress the status messages. Default
#'   \code{FALSE}.
#'
#' @param precision Optional session precision, \code{"strict"} or
#'   \code{"fast"}. Default \code{NULL} keeps the current precision.
#'
#' @return Invisibly, the name of the enabled backend, or \code{FALSE}
#'   if no GPU backend could be enabled.
#'
#' @examples
#' status <- amatrix_gpu_status()
#' if (interactive()) amatrix_use_gpu()
#'
#' @seealso \code{\link{amatrix_gpu_status}},
#'   \code{\link{amatrix_backend_status}},
#'   \code{\link{amatrix_set_default_precision}}
#' @export
amatrix_use_gpu <- function(backend = NULL, quiet = FALSE, precision = NULL) {
  if (!is.null(precision) && !identical(precision, "fast") && !identical(precision, "strict"))
    stop("precision must be NULL, 'strict' or 'fast'", call. = FALSE)
  .amatrix_state$backend_pkg_missing <- NULL
  specs <- .amatrix_optional_backend_specs()
  order <- intersect(.amatrix_auto_fast_backend_order(), names(specs))
  if (!is.null(backend)) {
    backend <- match.arg(backend, order)
    order <- backend
  }

  say <- function(...) if (!isTRUE(quiet)) message(...)
  failures <- mismatched <- character()
  failure_reason <- function(name, spec, default) {
    mock <- .amatrix_backend_mock_reason(name, spec)
    if (!is.na(mock)) return(mock)
    .amatrix_backend_health_get(name)$reason %||% default
  }

  for (name in order) {
    spec <- specs[[name]]

    if (!.amatrix_optional_backends_enabled() || !.amatrix_optional_backend_enabled(spec)) {
      failures[name] <- "disabled by option"
      next
    }
    if (!nzchar(system.file(package = spec$package))) {
      failures[name] <- sprintf("package %s not installed", spec$package)
      next
    }

    if (identical(name, "arrayfire") && !.amatrix_arrayfire_loadable()) {
      failures[name] <- .amatrix_backend_health_get(name)$reason
      next
    }
    # A package that registers itself while loading warns about a mismatch.
    # It is reported below, once, and not at all when quiet.
    ns <- withCallingHandlers(
      tryCatch(loadNamespace(spec$package), error = function(e) NULL),
      amatrix_backend_mismatch = function(w) invokeRestart("muffleWarning")
    )
    if (is.null(ns)) {
      failures[name] <- sprintf("package %s failed to load", spec$package)
      next
    }

    mismatch <- .amatrix_backend_contract_problem(spec$package, ns)
    if (!is.na(mismatch)) {
      .amatrix_backend_health_mark(name, "unhealthy", mismatch)
      failures[name] <- mismatch
      mismatched <- c(mismatched, mismatch)
      next
    }

    # Explicit user consent: activate the backend's probe (sets its
    # AMATRIX_*_PROBE_GPU env), routed through containment for backends
    # that declare it.
    if (isTRUE(spec$contained_probe) &&
        !isTRUE(.amatrix_contained_gpu_probe(name, spec))) {
      failures[name] <- failure_reason(name, spec, "isolated GPU probe failed")
      next
    }
    old_probe <- Sys.getenv("AMATRIX_ARRAYFIRE_PROBE_GPU", unset = NA)
    old_enable <- getOption("amatrix.enable_arrayfire")
    wrapper <- .amatrix_backend_enable_wrappers[[name]]
    enable_fun <- get0(wrapper, envir = ns, inherits = FALSE)
    if (is.function(enable_fun)) {
      tryCatch(enable_fun(), error = function(e) NULL)
    }

    registered <- isTRUE(.amatrix_try_register_optional_backend(name))
    driver <- if (registered) .amatrix_get_backend(name)
    if (!registered || !.amatrix_backend_available_safe(driver) ||
        !.amatrix_gpu_device(name, driver)) {
      reason <- if (name == "arrayfire" && .amatrix_arrayfire_on_cpu(ns))
        .amatrix_arrayfire_cpu_reason else failure_reason(
          name, spec, if (registered) "no confirmed GPU device" else "registration failed")
      if (name == "arrayfire")
        .amatrix_arrayfire_restore_probe(ns, old_probe, old_enable)
      failures[name] <- reason
      .amatrix_backend_health_mark(name, "unprobed", reason)
      next
    }
    health <- amatrix_backend_health_probe(name)
    if (!identical(health$status, "healthy")) {
      if (name == "arrayfire")
        .amatrix_arrayfire_restore_probe(ns, old_probe, old_enable)
      failures[name] <- failure_reason(name, spec, "health probe failed")
      next
    }

    if (!is.null(precision)) amatrix_set_default_precision(precision)
    if (!is.null(backend)) {
      amatrix_set_default_policy(backend)
    }

    say("amatrix: GPU enabled - ", name, " backend. ",
        if (amatrix_default_precision() == "strict")
          "Strict precision stays on CPU. Use precision = 'fast' to allow float32."
        else "Fast precision permits float32 on eligible operations.")
    for (reason in mismatched) say(sprintf("amatrix: note - %s", reason))
    if (identical(name, "opencl")) {
      clblast_hint <- .amatrix_opencl_clblast_hint()
      if (!is.na(clblast_hint)) {
        say(sprintf("amatrix: note - %s", clblast_hint))
      }
    }
    return(invisible(name))
  }

  if (length(failures) == 0L) {
    say(sprintf("amatrix: %s", .amatrix_gpu_install_hint()))
  } else {
    say("amatrix: no GPU backend could be enabled:")
    for (name in names(failures)) {
      say(sprintf("  - %s: %s", name, failures[name]))
    }
    installed_any <- any(vapply(
      specs, function(s) nzchar(system.file(package = s$package)), logical(1)
    ))
    if (!installed_any) {
      say(sprintf("  %s", .amatrix_gpu_install_hint()))
    }
  }
  invisible(FALSE)
}

#' GPU backend status: why am I (not) on the GPU?
#'
#' One row per known GPU backend with the state of every gate between
#' "installed" and "computing on the GPU": package installed, backend
#' registered, device available, health, and the registry's recorded
#' reason when something is off. The reason says so when a backend package
#' was built without its GPU library, or for another version of
#' \pkg{amatrix}, and gives the command that replaces it.
#'
#' If \pkg{amatrix.mlx} is installed, this call loads it and checks the
#' device in a separate process, unless that was already done or is disabled.
#'
#' @return A data frame with columns \code{backend}, \code{package},
#'   \code{installed}, \code{registered}, \code{available} (usable runtime), \code{gpu} (confirmed GPU),
#'   \code{health}, and \code{reason}.
#'
#' @examples
#' amatrix_gpu_status()
#'
#' @seealso \code{\link{amatrix_use_gpu}},
#'   \code{\link{amatrix_backend_status}}, \code{\link{amatrix_explain}}
#' @export
amatrix_gpu_status <- function() {
  specs <- .amatrix_optional_backend_specs()
  order <- intersect(.amatrix_auto_fast_backend_order(), names(specs))

  rows <- lapply(order, function(name) {
    spec <- specs[[name]]
    installed <- nzchar(system.file(package = spec$package))
    # The first eligible operation would load MLX and check the device in a
    # child process. Do so now, so that a mock build, a version mismatch or
    # a missing device is reported.
    if (installed && isTRUE(spec$auto_probe)) .amatrix_try_register_optional_backend(name)
    registered <- exists(name, envir = .amatrix_state$backends, inherits = FALSE)
    available <- FALSE
    if (registered) {
      backend <- tryCatch(.amatrix_get_backend(name), error = function(e) NULL)
      available <- isTRUE(tryCatch(backend$available(), error = function(e) FALSE))
    }
    gpu <- available && .amatrix_gpu_device(name, backend)
    health <- .amatrix_backend_health_get(name)
    reason <- health$reason %||% NA_character_
    if (is.na(reason) && installed && !registered) {
      policy <- .amatrix_optional_backend_probe_policy(name, spec)
      reason <- if (!isTRUE(policy$allowed)) {
        policy$reason
      } else if (isTRUE(spec$auto_probe)) {
        "not yet registered (activates on first use)"
      } else {
        "opt-in backend; enable with amatrix_use_gpu()"
      }
    }
    if (is.na(reason) && registered && !identical(health$status, "healthy")) {
      reason <- if (available) {
        "registered; health canary not yet run (runs on first dispatch or amatrix_use_gpu())"
      } else {
        "registered but device unavailable; see amatrix_backend_status()"
      }
    }
    if (installed && registered && !available) {
      mock <- .amatrix_backend_mock_reason(name, spec)
      if (!is.na(mock)) reason <- mock
    }
    if (!installed) {
      reason <- sprintf("package %s not installed", spec$package)
    }
    if (available && !gpu) reason <- "no confirmed GPU device"
    if (identical(name, "arrayfire") && available &&
        isNamespaceLoaded(spec$package) &&
        .amatrix_arrayfire_on_cpu(asNamespace(spec$package))) {
      reason <- .amatrix_arrayfire_cpu_reason
    }
    if (identical(name, "opencl")) {
      clblast_hint <- .amatrix_opencl_clblast_hint()
      if (!is.na(clblast_hint)) {
        reason <- clblast_hint
      }
    }
    data.frame(
      backend = name,
      package = spec$package,
      installed = installed,
      registered = registered,
      available = available,
      gpu = gpu,
      health = health$status %||% "unprobed",
      reason = reason,
      stringsAsFactors = FALSE
    )
  })

  do.call(rbind, rows)
}
