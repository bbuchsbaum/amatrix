# Mote bd-01MB2HW8X8SJJB35QK7SR841FH. R 4.5.1, aarch64-apple-darwin20,
# Matrix 1.7-3, Accelerate. Seed 4501. Cold strict double CPU.
# The exact preflight of tools/benchmark-matrix-setup.R --blocks failed
# for the first 4 x 4 square after enabling short products.
test_that("short squares and rectangular products retain linked BLAS rounding", {
  set.seed(4501)
  for (dims in list(c(4L, 4L, 4L), c(8L, 8L, 8L), c(12L, 12L, 12L),
                    c(4L, 3L, 8L), c(8L, 7L, 12L), c(16L, 16L, 12L))) {
    m <- dims[1L]
    k <- dims[2L]
    n <- dims[3L]
    x <- new("dgeMatrix", Dim = c(m, k), x = rnorm(m * k))
    y <- if (all(dims == m)) x else new("dgeMatrix", Dim = c(k, n), x = rnorm(k * n))
    ref <- linked_blas_product(x, y)
    wrapped <- adgeMatrix(x, mode = "exact") %*% adgeMatrix(y, mode = "exact")
    expect_identical(wrapped@x, ref@x)
    expect_identical(with_amatrix(keep_classes = TRUE, code = x %*% y), ref)
  }
})

# Same environment and path, deterministic 4 x k by k x 4 inputs.
# The sign of an underflowed zero is visible in its reciprocal.
test_that("short products retain the BLAS sign of an underflowed zero", {
  for (k in c(1L, 2L, 3L, 8L)) {
    x <- new("dgeMatrix", Dim = c(4L, k), x = rep(-2^-1022, 4L * k))
    y <- new("dgeMatrix", Dim = c(k, 4L), x = rep(2^-1022, 4L * k))
    ref <- linked_blas_product(x, y)
    wrapped <- adgeMatrix(x, mode = "exact") %*% adgeMatrix(y, mode = "exact")
    scoped <- with_amatrix(keep_classes = TRUE, code = x %*% y)
    expect_identical(1 / wrapped@x, 1 / ref@x)
    expect_identical(1 / scoped@x, 1 / ref@x)
  }
})
