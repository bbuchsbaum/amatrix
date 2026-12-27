# Mote bd-01MAWERNVCGGSD5G7RW7WVPTXW. R 4.5.1 aarch64-apple-darwin20.
# Cold automatic fast MLX/Metal. Original seed 32521, 4096^2 with 1e6
# entries × 4096x128. Deterministic 2000x1000 × 1000x64 at the same gate.
test_that("scoped fast precision can select Metal without session GPU setup", {
  withr::local_options(list(amatrix.optional_backends = TRUE,
                            amatrix.disable_metal = FALSE, amatrix.mlx.spmm_min_nnz = NULL))
  withr::local_envvar(c(AMATRIX_METAL_PROBE_GPU = NA_character_))
  ml <- make_recording_backend(new.env(), supported_ops = "matmul", precision_modes = "fast")
  metal <- make_recording_backend(new.env(), supported_ops = "matmul",
                                  precision_modes = "fast", supports_sparse_matmul = TRUE)
  m <- methods::new("dgCMatrix", Dim = c(2000L, 1000L),
                    p = seq.int(0L, 1000000L, 1000L), i = rep.int(0:999, 1000L),
                    x = rep.int(1, 1000000L))
  old <- amatrix_default_precision()
  amatrix_with_test_backend({
    amatrix_with_test_backend({
      with_amatrix(policy = "auto", precision = "fast", wrap = TRUE, code = {
        x <- as_adgCMatrix(m)
        y <- matrix(1, 1000L, 64L)
        expect_identical(x@preferred_backend, "mlx")
        expect_identical(amatrix_backend_plan(x, "matmul", y)$chosen, "metal")
        expect_identical(amatrix_backend_plan(x, "matmul", y[, -1L])$chosen, "cpu")
        pinned <- adgCMatrix(m, backend = "mlx")
        expect_identical(amatrix_backend_plan(pinned, "matmul", y)$chosen, "cpu")
      })
    }, backend = metal, name = "metal")
  }, backend = ml, name = "mlx")
  expect_identical(amatrix_default_precision(), old)
})
