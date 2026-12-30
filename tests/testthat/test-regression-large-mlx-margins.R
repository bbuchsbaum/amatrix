# Mote bd-01MB3230089JRGQSXNPYXS7JAF. No RNG. 1025 x 1024 and its transpose.
# R 4.5.1 aarch64-apple-darwin20, Matrix 1.7-3. Fast MLX, auto policy.
# A single missing input above the shared-buffer threshold downloaded
# the whole deferred matrix for each non-omitting S4 reduction.
test_that("large automatic MLX margins stay resident with missing inputs", {
  skip_if_not_installed("amatrix.mlx")
  skip_if_not(isTRUE(.amatrix_state$nan_as_missing), "needs Matrix's NA propagation")
  # Above one million cells a single host thread leaves the sum to MLX.
  withr::local_options(amatrix.mlx.available = NULL, amatrix.cpu_threads = 1L)
  skip_if_not(isTRUE(try(amatrix.mlx::amatrix_mlx_is_available(), silent = TRUE)),
              "mlx backend not available")
  old <- amatrix_default_policy()
  on.exit(amatrix_set_default_policy(old), add = TRUE)
  amatrix_set_default_policy("auto")
  expect_identical(amatrix_backend_health_probe("mlx")$status, "healthy")

  m <- matrix((seq_len(1025L * 1024L) %% 37L - 18) / 16, 1025L,
              dimnames = list(paste0("r", 1:1025), paste0("c", 1:1024)))
  m[1, ] <- NaN
  m[2, 2] <- NA_real_
  m[3, 1024] <- NaN
  m[4, 3:4] <- c(Inf, -Inf)
  m[1025, 5] <- NA_real_
  for (a in list(m, t(m))) {
    ref <- new("dgeMatrix", Dim = dim(a), Dimnames = dimnames(a), x = as.vector(a))
    h <- resident_handle(adgeMatrix(a, mode = "fast", policy = "auto"), "mlx")
    x <- as_adgeMatrix.resident_handle(h, defer_host = TRUE)
    for (f in list(rowSums, colSums, rowMeans, colMeans)) for (omit in c(FALSE, TRUE)) {
      want <- f(ref, na.rm = omit)
      got <- f(x, na.rm = omit)
      expect_identical(got, want)
      expect_identical(NaN + got, NaN + want)
      expect_true(is.null(x@finalizer_env$host_x))
    }
    expect_true(amatrix_release_resident(x))
    expect_identical(as.matrix(x), a)
  }
})
