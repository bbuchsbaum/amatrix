# Mote bd-01MAZRDST0TK5BV63K5ARGPFPE. R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3. Seed 1897, cold automatic fast, native MLX and Metal,
# 3072 x 4096 CSC (1000000 entries) and 512-wide dense panel.
# Deterministic 3 x 3 repro with scaled thresholds and recording backends.
test_that("one wrapped operand suffices to plan and run a wide sparse product", {
  state <- .amatrix_state
  old <- state$auto_spmm
  on.exit(state$auto_spmm <- old)
  state$auto_spmm <- c(nnz = 3L, width = 2L, right_width = 3L)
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
        s <- sparseMatrix(i = 1:3, j = c(3, 1, 2), x = c(2, 4, 9))
        h <- matrix(1:9 + 0, 3L)
        for (op in ops) {
          f <- switch(op, matmul = `%*%`, crossprod = crossprod, tcrossprod = tcrossprod)
          for (left in c(TRUE, FALSE)) for (sparse in c(TRUE, FALSE)) {
            a <- if (sparse) adgCMatrix(s) else s
            b <- if (sparse) h else adgeMatrix(h)
            x <- if (left) a else b
            y <- if (left) b else a
            plan <- tryCatch(amatrix_backend_plan(x, op, y)$chosen, error = conditionMessage)
            expect_identical(plan, "metal")
            expect_null(.Call(am_cpu_product, state, x, y, match(op, ops) - 1L))
            before <- calls$sparse_resident_store %||% 0L
            out <- f(x, y)
            expect_identical(calls$sparse_resident_store, before + 1L)
            ref <- if (left) f(s, h) else f(h, s)
            expect_equal(as.matrix(out), as.matrix(ref))
            amatrix_release_resident(out)
            amatrix_release_resident(if (sparse) a else b)
            expect_identical(calls$sparse_resident_drop, calls$sparse_resident_store)
          }
        }
        forced <- adgeMatrix(h, backend = "mlx", precision = "fast")
        expect_false(identical(amatrix_backend_plan(forced, "matmul", s)$chosen, "metal"))
        expect_false(identical(amatrix_backend_plan(s, "matmul", forced)$chosen, "metal"))
      })
    }, backend = metal, name = "metal")
  }, backend = ml, name = "mlx")
})
