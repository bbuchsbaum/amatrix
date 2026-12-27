# Exercise the automatic wide-block route at a small scale without a GPU.
test_that("automatic MLX selection can use a healthy Metal sparse kernel", {
  state <- .amatrix_state
  old <- state$auto_spmm
  on.exit(state$auto_spmm <- old)
  state$auto_spmm <- c(nnz = 3L, width = 2L)
  withr::local_options(list(amatrix.optional_backends = TRUE, amatrix.disable_metal = FALSE,
                            amatrix.mlx.spmm_min_nnz = NULL))
  withr::local_envvar(c(AMATRIX_METAL_PROBE_GPU = NA_character_))
  calls <- new.env(parent = emptyenv())
  ml <- make_recording_backend(new.env(), supported_ops = "matmul", precision_modes = "fast")
  attr(ml$supports, "amatrix.sparse_min_nnz") <- c(amatrix.test.mv = Inf, amatrix.test.mm = Inf)
  metal <- make_recording_backend(calls, supported_ops = "matmul", precision_modes = "fast",
                                  supports_sparse_matmul = TRUE)
  amatrix_with_test_backend({
    amatrix_with_test_backend({
      with_amatrix(policy = "auto", precision = "fast", code = {
        m <- sparseMatrix(i = 1:3, j = c(3, 1, 2), x = c(2, 4, 9))
        h <- matrix(as.double(1:6), 3)
        y <- adgeMatrix(h)
        plan <- function(x, rhs = y) amatrix_backend_plan(x, "matmul", rhs)$chosen
        a <- adgCMatrix(m)
        expect_identical(plan(a), "metal")
        expect_identical(plan(as_adgCMatrix(m)), "metal")
        expect_identical(plan(new_adgCMatrix(m)), "metal")
        expect_identical(plan(a, h), "metal")
        expect_identical(plan(a * 2), "metal")
        expect_identical(plan(a, 1:3), "cpu")
        expect_identical(plan(a, a), "cpu")
        expect_identical(plan(adgCMatrix(m[1:2, ])), "cpu")
        expect_identical(plan(adgCMatrix(m, mode = "exact")), "cpu")
        expect_identical(plan(adgCMatrix(m, backend = "mlx")), "cpu")
        expect_identical(plan(as_adgCMatrix(m, preferred_backend = "mlx")), "cpu")
        expect_identical(plan(adgCMatrix(m, policy = "mlx")), "cpu")
        withr::with_options(list(amatrix.disable_metal = TRUE), expect_identical(plan(a), "cpu"))
        withr::with_options(list(amatrix.optional_backends = FALSE), expect_identical(plan(a), "cpu"))
        withr::with_envvar(c(AMATRIX_METAL_PROBE_GPU = "0"), expect_identical(plan(a), "cpu"))
        .amatrix_backend_health_mark("metal", "unhealthy", "test")
        expect_identical(plan(a), "cpu")
        .amatrix_backend_health_mark("metal", "healthy")
        .amatrix_prepare_resident_arg(y, "mlx")
        expect_identical(plan(a), "cpu")
        amatrix_release_resident(y)
        z <- a %*% y
        expect_identical(calls$spmm_resident_key, 1L)
        expect_identical(amatrix_residency_info(z)$pinned_backend, "metal")
        expect_equal(as.matrix(z), as.matrix(m %*% h))
        amatrix_release_resident(a)
        expect_identical(plan(a), "metal")
        for (obj in list(z, y, a)) amatrix_release_resident(obj)
      })
    }, backend = metal, name = "metal")
  }, backend = ml, name = "mlx")
})
