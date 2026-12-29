# Mote bd-01MAZQ2HJSP6F4183B5YGKCAM8. Seed 87128. CSC 521 x 317,
# 132081 entries. CPU strict, cold (R 4.5.1 aarch64-apple-darwin20,
# Matrix 1.7-3). Splitting an eight-entry scatter run at worker
# boundaries in the parallel prototype changed a sum by 1.07e-14.
# Also cover the larger 1041 x 659 case that still uses row partitioning.
test_that("worker limits leave single-RHS sparse sums bitwise unchanged", {
  check <- function(m, k, nnz) {
    s <- Matrix::rsparsematrix(m, k, nnz = nnz)
    x <- adgCMatrix(s, mode = "exact")
    b <- matrix(rnorm(k), k)
    g <- matrix(rnorm(m), m)
    y <- adgeMatrix(b, mode = "exact")
    yt <- adgeMatrix(t(b), mode = "exact")
    z <- adgeMatrix(g, mode = "exact")
    zt <- adgeMatrix(t(g), mode = "exact")
    run <- function() list(x %*% y, zt %*% x, crossprod(x, z), crossprod(z, x),
                            tcrossprod(x, yt), tcrossprod(yt, x))
    ref <- list(s %*% b, t(g) %*% s, crossprod(s, g), crossprod(g, s),
                tcrossprod(s, t(b)), tcrossprod(t(b), s))
    serial <- withr::with_options(list(amatrix.cpu_threads = 1L), run())
    for (workers in c(2L, 3L, 6L)) {
      result <- withr::with_options(list(amatrix.cpu_threads = workers), run())
      for (j in seq_along(ref)) {
        expect_identical(result[[j]]@x, serial[[j]]@x)
        expect_equal(result[[j]]@x, ref[[j]]@x, tolerance = 1e-10)
      }
    }
  }
  set.seed(87128)
  check(521L, 317L, 132081L)
  check(1041L, 659L, 538300L)
})
