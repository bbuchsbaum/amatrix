.amatrix_mlx_session <- new.env(parent = environment())

.onLoad <- function(libname, pkgname) {
  .amatrix_mlx_session$active <- TRUE
  # Keep the call in this namespace so each check uses the live driver.
  # Cores that only know the ready function can still call it directly.
  .amatrix_mlx_session$ready <- .amatrix_mlx_fast_ready
  .amatrix_mlx_session$probe <- quote(.Call(amatrix_mlx_configured_available_bridge))
  # Register unconditionally (cheap, metadata-only); device probing is
  # separately guarded by the probe policy in the core registry.
  try(amatrix_mlx_register(overwrite = TRUE), silent = TRUE)
}

.onUnload <- function(libpath) {
  # A caller may retain a previous registration across a reload.
  .amatrix_mlx_session$active <- FALSE
  .amatrix_mlx_session$probe <- NULL
}
