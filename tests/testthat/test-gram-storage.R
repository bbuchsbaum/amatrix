test_that("dense Gram results expose both triangles across access patterns", {
  set.seed(4406)
  for (n in c(1L, 63L, 95L, 96L, 127L, 128L, 129L, 257L)) {
    h <- matrix(rnorm(27L * n), 27L, n)
    ref <- base::crossprod(h)
    v <- rnorm(n)
    for (trans in c(FALSE, TRUE)) {
      x <- adgeMatrix(if (trans) t(h) else h, mode = "exact")
      g <- if (trans) tcrossprod(x) else crossprod(x)
      expect_s4_class(g, "adgeMatrix")
      expect_identical(length(g@x), n * n)
      expect_equal(g@x[[n]], ref[n, 1L], tolerance = 1e-10)
      expect_equal(g@x[[1L + n * (n - 1L)]], ref[1L, n], tolerance = 1e-10)
      idx <- c(n, 1L, 1L, as.integer(ceiling(n / 2)))
      expect_equal(as.matrix(g[, idx, drop = FALSE]), ref[, idx, drop = FALSE], tolerance = 1e-10)
      expect_equal(as.matrix(g %*% v), ref %*% v, tolerance = 1e-10)
      expect_equal(diag(g), diag(ref), tolerance = 1e-10)
      expect_equal(as.matrix(g), ref, tolerance = 1e-10)
      expect_equal(rowSums(g), rowSums(ref), tolerance = 1e-10)
      expect_true(validObject(g))
    }
  }
})

test_that("a Gram matrix is an ordinary mutable general matrix after a write", {
  h <- matrix(seq_len(19L * 139L) / 20, 19L)
  colnames(h) <- paste0("V", seq_len(ncol(h)))
  ref <- base::crossprod(h)
  x <- adgeMatrix(h, mode = "exact")
  for (version in 2:3) {
    g <- crossprod(x)
    copy <- unserialize(serialize(g, NULL, version = version))
    expect_equal(as.matrix(copy), ref, tolerance = 1e-10)
  }
  g <- crossprod(x)
  y <- g
  y@x[2L] <- -100
  expect_identical(y@x[[2L]], -100)
  expect_equal(y@x[[140L]], ref[1L, 2L], tolerance = 1e-10)
  z <- ref
  z[2L, 1L] <- -100
  expect_equal(as.matrix(y %*% rep(1, ncol(h))), z %*% rep(1, ncol(h)), tolerance = 1e-10)
  expect_equal(diag(g), diag(ref), tolerance = 1e-10)
  expect_equal(as.matrix(g), ref, tolerance = 1e-10)
  expect_equal(as.matrix(y), z, tolerance = 1e-10)
})

test_that("Gram access preserves empty and non-finite inputs", {
  x <- matrix(1, 7L, 128L)
  x[1L, 1:3] <- c(NA_real_, NaN, Inf)
  for (m in list(x, x[FALSE, , drop = FALSE])) {
    a <- adgeMatrix(m, mode = "exact")
    g <- crossprod(a)
    expect_equal(as.matrix(g), base::crossprod(m), tolerance = 1e-10)
  }
})

test_that("partial reads leave a large symmetric product unexpanded", {
  set.seed(8224)
  h <- matrix(rnorm(53L * 193L), 53L)
  g <- crossprod(adgeMatrix(h, mode = "exact"))
  ref <- base::crossprod(h)
  expect_equal(g@x[193L], ref[193L, 1L], tolerance = 1e-10)
  expect_equal(diag(g), diag(ref), tolerance = 1e-10)
  expect_equal(as.matrix(g[, 1:3]), ref[, 1:3], tolerance = 1e-10)
  expect_equal(as.matrix(g %*% rep(1, 193)), ref %*% rep(1, 193), tolerance = 1e-10)
  for (f in list(rowSums, colSums, rowMeans, colMeans)) {
    expect_equal(f(g), f(ref), tolerance = 1e-10)
  }
  expect_true(.Call(am_force_host, g@x))
  expect_false(.Call(am_force_host, g@x))
  expect_equal(as.matrix(g), ref, tolerance = 1e-10)
})

test_that("direct dense readers preserve Matrix names and copy semantics", {
  for (dn in list(list(NULL, NULL), list(row = NULL, col = NULL),
                  list(letters[1:2], NULL), list(letters[1:2], letters[1:3]))) {
    a <- adgeMatrix(matrix(1:6 + 0, 2L, dimnames = dn), mode = "exact")
    h <- amatrix_materialize_host(a)
    expect_identical(as.matrix(a), as.matrix(h))
    expect_identical(diag(a), diag(h))
    expect_identical(diag(a, names = FALSE), diag(h, names = FALSE))
    m <- as.matrix(a)
    m[1, 1] <- 99
    expect_equal(a@x[1L], 1)
  }
})
