test_that("rectangular MLX products survive chained views and input release", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  set.seed(572)
  x <- matrix(rnorm(17 * 33), 17, 33)
  y <- matrix(rnorm(33 * 9), 33, 9)
  keys <- paste0("layout-", c("x", "y", "p", "q", "r", "s", "t"))
  on.exit(for (key in keys) b$resident_drop(key), add = TRUE)
  b$resident_store("layout-x", x)
  b$resident_store("layout-y", y)
  expect_equal(b$resident_materialize("layout-x"), x, tolerance = 1e-6)
  p <- x %*% y
  expect_equal(b$matmul_resident("layout-x", "layout-y", "layout-p"), p, tolerance = 1e-4)
  expect_null(b$crossprod_resident("layout-x", "layout-p", "layout-q", defer = TRUE))
  expect_equal(b$tcrossprod_resident("layout-p", "layout-y", "layout-r"),
               tcrossprod(p, y), tolerance = 1e-4)
  b$transpose_resident("layout-q", "layout-s")
  expect_null(b$matmul_resident("layout-s", "layout-y", "layout-t", defer = TRUE))
  for (key in keys[1:3]) b$resident_drop(key)
  expect_equal(b$resident_materialize("layout-q"), crossprod(x, p), tolerance = 1e-4)
  expect_equal(b$resident_materialize("layout-s"), crossprod(p, x), tolerance = 1e-4)
  expect_equal(b$resident_materialize("layout-t"), crossprod(p, x) %*% y, tolerance = 1e-4)
})

test_that("large uploads own their data until the last MLX view is read", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  set.seed(2042)
  keys <- c("upload-x", "upload-t")
  on.exit(for (key in keys) b$resident_drop(key), add = TRUE)
  # Small copying path, whole-page upload, and a partial final page.
  for (n in c(17L, 512L, 513L)) {
    x <- matrix(rnorm(n * 384), n, 384)
    expected <- t(x)
    b$resident_store(keys[1L], x)
    x[] <- 0
    b$transpose_resident(keys[1L], keys[2L])
    view <- b$resident_view(keys[2L], dim(expected))
    for (key in keys) b$resident_drop(key)
    invisible(gc())
    expect_equal(as.numeric(view), as.numeric(expected), tolerance = 1e-6)
  }
})

test_that("deferred input views own both buffers through the first evaluation", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  keys <- paste0("first-eval-", c("a", "b", "out"))
  on.exit(for (key in keys) b$resident_drop(key), add = TRUE)
  set.seed(3045)
  # Test both copied and managed buffers, including a partial final page.
  for (n in c(13L, 256L, 257L)) {
    a <- matrix(rnorm(n * 256L), n)
    y <- matrix(rnorm(256L * (n + 2L)), 256L)
    expected <- a %*% y
    b$resident_store(keys[1L], a)
    b$resident_store(keys[2L], y)
    a[] <- y[] <- 0
    invisible(gc())
    expect_null(b$matmul_resident(keys[1L], keys[2L], keys[3L], defer = TRUE))
    for (key in keys[1:2]) b$resident_drop(key)
    expect_equal(b$resident_materialize(keys[3L]), expected, tolerance = 1e-4)
    b$resident_drop(keys[3L])
  }
})

test_that("large contiguous transfers round-trip all stripes and the final partial page", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  key <- "striped-roundtrip"
  on.exit(b$resident_drop(key), add = TRUE)
  for (n in c(1023L, 1024L, 1025L, 2049L)) {
    # Exact float32 values expose missing rows or transposes without a tolerance.
    x <- matrix(as.double(seq_len(n * 768L)), n, 768L)
    b$resident_store(key, x)
    view <- b$resident_view(key, dim(x))
    expect_identical(b$resident_materialize(key), x)
    b$resident_drop(key)
    expect_identical(as.vector(view), as.vector(x))
  }
})

test_that("both transfer directions preserve every value across stripe cutoffs", {
  skip_if_not(amatrix_mlx_is_available(), "MLX GPU unavailable")
  b <- amatrix_mlx_backend()
  key <- "stripe-cutoffs"
  on.exit(b$resident_drop(key), add = TRUE)
  for (n in c(384L, 768L, 1024L, 4096L)) {
    for (r in n + (-1L:1L)) {
      x <- matrix(as.double(seq_len(r * 256L)), r)
      b$resident_store(key, x)
      expect_identical(b$resident_materialize(key), x)
      b$resident_drop(key)
    }
  }
})
