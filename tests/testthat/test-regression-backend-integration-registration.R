# Mote bd-01MB1CH548Y3GX0AMMM0B2AAFD. R 4.5.1 aarch64-apple-darwin20, macOS 27.2.
# No RNG or operands. Cold optional backend registration before choosing
# precision. The old integration case failed for an installed OpenCL
# package with AMATRIX_OPENCL_PROBE_GPU unset. Keep it for all backends.
for (spec in optional_backend_specs()) {
  test_that(sprintf("optional backend %s auto-registers on demand", spec$backend), {
    skip_if_backend_package_missing(spec)

    ns <- optional_backend_namespace(spec$package)
    register_backend <- get(spec$register_fun, envir = ns, inherits = FALSE)

    had_backend <- exists(spec$backend, envir = amatrix:::.amatrix_state$backends, inherits = FALSE)
    saved_backend <- if (had_backend) {
      get(spec$backend, envir = amatrix:::.amatrix_state$backends, inherits = FALSE)
    } else {
      NULL
    }

    if (had_backend) {
      rm(list = spec$backend, envir = amatrix:::.amatrix_state$backends)
    }

    on.exit({
      if (exists(spec$backend, envir = amatrix:::.amatrix_state$backends, inherits = FALSE)) {
        rm(list = spec$backend, envir = amatrix:::.amatrix_state$backends)
      }
      if (!is.null(saved_backend)) {
        amatrix_register_backend(spec$backend, saved_backend, overwrite = TRUE)
      } else {
        register_backend(overwrite = TRUE)
      }
    }, add = TRUE)

    expect_false(exists(spec$backend, envir = amatrix:::.amatrix_state$backends, inherits = FALSE))

    if (identical(spec$backend, "opencl")) {
      # The installed package is discoverable but discovery is gated.
      # Check the default, even on a machine running explicit GPU tests.
      withr::with_envvar(c(AMATRIX_OPENCL_PROBE_GPU = NA_character_), {
        withr::with_options(list(amatrix.opencl.available = NULL), {
          expect_false(amatrix:::.amatrix_try_register_optional_backend("opencl"))
          expect_false(exists("opencl", amatrix:::.amatrix_state$backends, inherits = FALSE))
        })
      })
      # This local opt-in tests registration without requiring a physical
      # OpenCL device. A process-level opt-out must still take precedence.
      withr::local_options(amatrix.opencl.available = TRUE)
    }
    if (backend_probe_opted_out(spec)) {
      expect_error(amatrix:::.amatrix_get_backend(spec$backend), "not registered")
      expect_false(exists(spec$backend, amatrix:::.amatrix_state$backends, inherits = FALSE))
    } else {
      backend <- amatrix:::.amatrix_get_backend(spec$backend)
      status <- amatrix_backend_status(spec$backend)
      expect_true(is.list(backend))
      expect_true(exists(spec$backend, envir = amatrix:::.amatrix_state$backends, inherits = FALSE))
      expect_identical(status$name, spec$backend)
    }
  })
}

test_that("an explicit opt-out applies even to a registered OpenCL backend", {
  spec <- Filter(function(s) s$backend == "opencl", optional_backend_specs())[[1L]]
  skip_if_backend_package_missing(spec)
  withr::local_envvar(c(AMATRIX_OPENCL_PROBE_GPU = "0"))
  with_optional_backend_available(spec, {
    expect_true(backend_probe_opted_out(spec))
    expect_false(amatrix_backend_status("opencl")$available)
  })
})
