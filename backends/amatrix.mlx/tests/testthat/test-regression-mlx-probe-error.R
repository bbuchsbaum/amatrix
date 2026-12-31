# Mote bd-01MAZ6G12GYFAG1JGK66AN7F9F. No RNG or matrix allocation.
# MLX, fast, cold availability before a 2 x 2 product.
# R 4.5.1 aarch64-apple-darwin20. Simulate the driver to test even on CPU hosts.
test_that("an error starting the isolated probe cannot authorize in-process MLX", {
  old <- Sys.getenv("AMATRIX_MLX_PROBE_GPU", unset = NA_character_)
  on.exit(if (is.na(old)) Sys.unsetenv("AMATRIX_MLX_PROBE_GPU") else
            Sys.setenv(AMATRIX_MLX_PROBE_GPU = old), add = TRUE)
  Sys.unsetenv("AMATRIX_MLX_PROBE_GPU")

  probe <- amatrix_mlx_native_available
  ns <- environment(probe)
  shim <- new.env(parent = ns)
  shim$asNamespace <- function(...) {
    list(.amatrix_contained_gpu_probe = function(...) stop("child failed to start"))
  }
  entered <- FALSE
  shim$.Call <- function(symbol, ...) {
    if (identical(symbol, "amatrix_mlx_native_available_bridge") ||
        identical(symbol, ns$amatrix_mlx_native_available_bridge)) {
      entered <<- TRUE
      return(TRUE)
    }
    base::.Call(symbol, ...)
  }
  environment(probe) <- shim
  expect_false(probe())
  expect_false(entered)
})
