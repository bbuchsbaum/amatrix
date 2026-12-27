test_that("a dense conversion has base matrix semantics on both sides of the copy threshold", {
  set.seed(2004)
  for (n in c(31L, 32L, 33L, 257L)) {
    h <- matrix(rnorm(64L * n), n, 64L, dimnames = list(
      rows = paste0("r", seq_len(n)), cols = paste0("c", 1:64)))
    h[1:3] <- c(NA, NaN, -Inf)
    a <- adgeMatrix(h, mode = "exact")
    z <- as.matrix(a)
    expect_identical(z, h)
    expect_identical(z[1:4, 2:5], h[1:4, 2:5])
    expect_identical(as.vector(z), as.vector(h))
    expect_identical(rowSums(z, na.rm = TRUE), rowSums(h, na.rm = TRUE))
    expect_identical(unserialize(serialize(z, NULL, version = 2L)), h)
    expect_identical(unserialize(serialize(z, NULL, version = 3L)), h)
    z[1L] <- 101
    dimnames(z)[[1L]][1L] <- "modified"
    expect_identical(as.matrix(a), h)
    b <- as_adgeMatrix(z)
    z[1L] <- 102
    expect_identical(b@x[1L], 101)
    copy <- as.matrix(a)
    a@x[10L] <- 77
    expect_identical(copy, h)
    expect_identical(as.matrix(a)[10L], 77)
  }
})

test_that("a base matrix keeps its backing workspace alive after wrapper collection", {
  withr::local_options(list(amatrix.cpu_workspace_mb = 4))
  on.exit(amatrix_gc(), add = TRUE)
  set.seed(254)
  h <- matrix(rnorm(256L^2), 256L)
  a <- adgeMatrix(h, mode = "exact")
  product <- as.matrix(a * 2)
  gram <- as.matrix(crossprod(a))
  invisible(gc())
  for (k in 3:5) {
    invisible(a * k)
    invisible(gc())
  }
  expect_identical(product, h * 2)
  expect_equal(gram, crossprod(h), tolerance = 1e-10)
  expect_equal(gram %*% product, crossprod(h) %*% (h * 2), tolerance = 1e-10)
  gram[1, ] <- 0
  expect_identical(product, h * 2)
})
