# Mote bd-01MB1T0PXX83ZFAW0Z7YWE8WHQ, formerly test-bughunt-coverage-gap.R [amatrix-doj].
# Seed 42, 10 x 5 double, cold fast mode with CPU fallback, no ArrayFire.
# R 4.3.2 x86_64-apple-darwin20, Matrix 1.5-0, irlba 2.3.7.
# Returning 3 of 5 singular values elicits an upstream warning on fallback.
test_that("irlba_native returns nv singular values [amatrix-doj]", {
  skip_if_not_installed("irlba")
  set.seed(42)
  m <- matrix(rnorm(50), 10, 5)
  native <- .am_af_ok()
  trial <- .factor_outcome(am_irlba_native(m, nv = 3L, mode = "fast"))
  upstream <- if (native) character() else {
    .factor_outcome(irlba::irlba(m, nv = 3L, tol = sqrt(.Machine$double.eps),
                                 maxit = 100L))$warnings
  }
  expect_identical(trial$warnings, upstream)
  result <- trial$value
  expect_true(!is.null(result$d))
  expect_equal(length(result$d), 3L)
  ref <- base::svd(m)$d[1:3]
  expect_equal(result$d, ref, tolerance = 1e-6)
})
