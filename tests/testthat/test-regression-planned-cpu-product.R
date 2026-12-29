# Mote bd-01MAZNASRDAQ489HD7BZ3RKE2V. R 4.5.1 aarch64-apple-darwin20.
# Auto fast, cold MLX preference, Metal declined. Seed 402719,
# 4096x4096 CSC with 500000 nonzeros by 4096x64. Deterministic 3x3 repro.
test_that("a planner decision for CPU retains the native mixed kernels", {
  state <- .amatrix_state
  old <- state$auto_spmm
  on.exit(state$auto_spmm <- old)
  state$auto_spmm <- c(nnz = 3L, width = 2L, right_width = 2L)
  withr::local_options(list(amatrix.optional_backends = TRUE, amatrix.disable_metal = TRUE))
  ml <- make_recording_backend(new.env(), supported_ops = c("matmul", "crossprod", "tcrossprod"),
                               precision_modes = "fast")
  attr(ml$supports, "amatrix.sparse_min_nnz") <- c(amatrix.test.mv = Inf, amatrix.test.mm = Inf)
  slow <- .amatrix_cpu_product
  calls <- 0L
  local_mocked_bindings(.amatrix_cpu_product = function(...) {
    calls <<- calls + 1L
    slow(...)
  }, .package = "amatrix")
  amatrix_with_test_backend({
    with_amatrix(policy = "auto", precision = "fast", code = {
      s <- sparseMatrix(i = 1:3, j = 3:1, x = c(-2, 3, 1))
      h <- matrix(1:9 + 0, 3)
      x <- adgCMatrix(s)
      y <- adgeMatrix(h)
      expect_true(isTRUE(x@finalizer_env$auto_spmm))
      for (op in list(`%*%`, crossprod, tcrossprod)) {
        expect_identical(as.matrix(op(x, y)), as.matrix(op(s, h)))
        expect_identical(as.matrix(op(y, x)), as.matrix(op(h, s)))
      }
      expect_identical(calls, 0L)
    })
  }, backend = ml, name = "mlx")
})
