# Exercise the automatic wide-block route at a small scale without a GPU.
test_that("automatic sparse cross-products check the correct inner and output axes", {
  state <- .amatrix_state
  old <- state$auto_spmm
  on.exit(state$auto_spmm <- old)
  state$auto_spmm <- c(nnz = 3L, width = 4L, right_width = 6L)
  withr::local_options(list(amatrix.optional_backends = TRUE, amatrix.disable_metal = FALSE,
                            amatrix.mlx.spmm_min_nnz = NULL, amatrix.defer_host = NULL))
  withr::local_envvar(c(AMATRIX_METAL_PROBE_GPU = NA_character_))
  ops <- c("matmul", "crossprod", "tcrossprod")
  calls <- new.env(parent = emptyenv())
  ml <- make_recording_backend(new.env(), supported_ops = ops, precision_modes = "fast")
  attr(ml$supports, "amatrix.sparse_min_nnz") <- c(amatrix.test.mv = Inf, amatrix.test.mm = Inf)
  metal <- make_recording_backend(calls, supported_ops = ops, precision_modes = "fast",
                                  supports_sparse_ops = ops)
  amatrix_with_test_backend({
    amatrix_with_test_backend({
      with_amatrix(policy = "auto", precision = "fast", code = {
        s <- sparseMatrix(i = 1:3, j = c(3, 1, 2), x = c(2, 4, 9), dims = c(5, 3))
        for (op in c("crossprod", "tcrossprod")) {
          fun <- if (op == "crossprod") crossprod else tcrossprod
          wide <- if (op == "crossprod") matrix(1:20 + 0, 5) else matrix(1:12 + 0, 4)
          narrow <- if (op == "crossprod") wide[, 1:3] else wide[1:3, ]
          x <- adgCMatrix(s)
          y <- adgeMatrix(wide)
          plan <- function(a, b) amatrix_backend_plan(a, op, b)$chosen
          expect_identical(plan(x, y), "metal")
          expect_identical(plan(x, narrow), "cpu")
          expect_identical(plan(x, t(wide)), "cpu")
          expect_identical(plan(x, NULL), "cpu")
          expect_identical(plan(adgCMatrix(s, backend = "mlx"), y), "cpu")
          withr::with_options(list(amatrix.disable_metal = TRUE), expect_identical(plan(x, y), "cpu"))
          z <- fun(x, y)
          expect_identical(amatrix_residency_info(z)$pinned_backend, "metal")
          expect_equal(as.matrix(z), as.matrix(fun(s, wide)))
          amatrix_release_resident(z)
          amatrix_release_resident(x)
          amatrix_release_resident(y)
        }
        expect_identical(calls$spmm_resident_key, 2L)
        for (op in ops) {
          fun <- switch(op, matmul = `%*%`, crossprod = crossprod, tcrossprod = tcrossprod)
          a <- adgCMatrix(s)
          dense <- function(width) {
            m <- if (op == "tcrossprod") ncol(s) else nrow(s)
            h <- matrix(seq_len(m * width) + 0, width, m)
            if (op == "crossprod") t(h) else h
          }
          h <- dense(6L)
          x <- adgeMatrix(h)
          choice <- amatrix_backend_plan(x, op, a)
          expect_identical(choice$op, op)
          expect_identical(choice$chosen, "metal")
          expect_identical(amatrix_backend_plan(adgeMatrix(dense(5L)), op, a)$chosen, "cpu")
          z <- fun(x, a)
          expect_identical(amatrix_residency_info(a)$pinned_backend, "metal")
          expect_equal(as.matrix(z), as.matrix(fun(h, s)))
          amatrix_release_resident(z)
          amatrix_release_resident(a)
          amatrix_release_resident(x)
        }
      })
    }, backend = metal, name = "metal")
  }, backend = ml, name = "mlx")
})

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
