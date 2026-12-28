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

test_that("a borrowed base matrix and its attribute-free dense slot detach on write", {
  set.seed(68431)
  for (n in c(31L, 32L, 65L)) {
    original <- matrix(rnorm(n * 64L), n, dimnames = list(paste0("id", seq_len(n)), NULL))
    ref <- original + 0
    x <- as_adgeMatrix(original, mode = "exact")
    y <- with_amatrix(policy = "cpu", wrap = "original", code = original)
    expect_true(validObject(x))
    expect_null(attributes(x@x))
    expect_identical(x@x, as.double(ref))
    expect_identical(as.matrix(y), ref)
    expect_equal(as.matrix(crossprod(x)), crossprod(ref), tolerance = 1e-10)
    expect_equal(colMeans(x), base::colMeans(ref), tolerance = 1e-10)
    rhs <- matrix(rnorm(64L * 3L), 64L)
    expect_equal(as.matrix(x %*% adgeMatrix(rhs, mode = "exact")),
                 ref %*% rhs, tolerance = 1e-10)
    original[1L] <- 19
    rownames(original)[1L] <- "changed"
    expect_identical(as.matrix(x), ref)
    base_copy <- as.matrix(x)
    rewrapped <- adgeMatrix(base_copy, mode = "exact")
    base_copy[3L] <- 82
    x@x[2L] <- -27
    expect_identical(as.matrix(y), ref)
    expect_identical(as.matrix(rewrapped), ref)
    expect_identical(base_copy[2L], ref[2L])
    expect_identical(original[2L], ref[2L])
    for (version in 2:3) {
      restored <- unserialize(serialize(y, NULL, version = version))
      expect_true(validObject(restored))
      expect_identical(as.matrix(restored), ref)
    }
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
