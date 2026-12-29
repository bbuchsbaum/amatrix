.amatrix_mlx_session <- new.env(parent = emptyenv())

.onLoad <- function(libname, pkgname) {
  .amatrix_mlx_session$active <- TRUE
  # Register unconditionally (cheap, metadata-only); device probing is
  # separately guarded by the probe policy in the core registry.
  try(amatrix_mlx_register(overwrite = TRUE), silent = TRUE)
}

.onUnload <- function(libpath) {
  # A caller may retain a previous registration across a reload.
  .amatrix_mlx_session$active <- FALSE
}
