test_that("binary sparse products preserve both orientations and labelled margins", {
  set.seed(1893)
  for (width in c(0L, 1L, 3L, 4L, 7L, 8L, 9L, 12L, 17L, 31L, 64L, 257L)) {
    s <- Matrix::rsparsematrix(23L, 37L, density = 0.21)
    dimnames(s) <- list(features = paste0("x", 1:23), trials = paste0("k", 1:37))
    x <- adgCMatrix(s, mode = "exact")
    for (kind in 1:2) {
      fun <- if (kind == 1L) crossprod else tcrossprod
      d <- if (kind == 1L) c(23L, width) else c(width, 37L)
      b <- new("dgeMatrix", Dim = d, x = rnorm(prod(d)),
               Dimnames = list(rows = as.character(seq_len(d[1L])),
                               cols = as.character(seq_len(d[2L]))))
      y <- adgeMatrix(b, mode = "exact")
      for (flip in c(FALSE, TRUE)) {
        ref <- if (flip) fun(b, s) else fun(s, b)
        out <- if (flip) fun(y, x) else fun(x, y)
        expect_s4_class(out, "adgeMatrix")
        expect_identical(out@Dim, ref@Dim)
        expect_identical(out@Dimnames, ref@Dimnames)
        expect_equal(out@x, ref@x, tolerance = 1e-10)
        expect_true(validObject(out))
      }
    }
  }
})

test_that("empty inner dimensions give complete zero matrices", {
  for (kind in 1:2) {
    d <- if (kind == 1L) c(0L, 9L) else c(9L, 0L)
    s <- adgCMatrix(matrix(numeric(), d[1L], d[2L]), mode = "exact")
    d[d == 9L] <- 13L
    h <- adgeMatrix(matrix(numeric(), d[1L], d[2L]), mode = "exact")
    f <- if (kind == 1L) crossprod else tcrossprod
    expect_identical(as.matrix(f(s, h)), matrix(0, 9L, 13L))
    expect_identical(as.matrix(f(h, s)), matrix(0, 13L, 9L))
  }
})

test_that("implicit zeros and nonfinite explicit entries follow Matrix", {
  s <- Matrix::sparseMatrix(i = c(1L, 2L, 3L, 4L), j = c(4L, 1L, 3L, 2L),
                            x = c(0, Inf, NA_real_, NaN))
  x <- adgCMatrix(s, mode = "exact")
  for (w in c(1L, 7L, 9L)) {
    a <- new("dgeMatrix", Dim = c(4L, w), x = rep(c(Inf, 0, 2, 1), w))
    b <- Matrix::t(a)
    y <- adgeMatrix(a, mode = "exact")
    z <- adgeMatrix(b, mode = "exact")
    for (pair in list(list(crossprod(x, y), crossprod(s, a)),
                      list(crossprod(y, x), crossprod(a, s)),
                      list(tcrossprod(x, z), tcrossprod(s, b)),
                      list(tcrossprod(z, x), tcrossprod(b, s)))) {
      expect_identical(pair[[1L]]@x, pair[[2L]]@x)
    }
  }
})

test_that("worker limits preserve the order of sparse sums including partial panels", {
  set.seed(7474)
  s <- Matrix::rsparsematrix(521L, 271L, nnz = 73127L)
  h <- matrix(rnorm(271L * 131L), 271L)
  a <- matrix(rnorm(521L * 17L), 521L)
  x <- adgCMatrix(s, mode = "exact")
  y <- adgeMatrix(h, mode = "exact")
  z <- adgeMatrix(a, mode = "exact")
  yt <- adgeMatrix(t(h), mode = "exact")
  zt <- adgeMatrix(t(a), mode = "exact")
  run <- function() list(x %*% y, zt %*% x, crossprod(x, z), crossprod(z, x),
                          tcrossprod(x, yt), tcrossprod(yt, x))
  ref <- list(s %*% h, t(a) %*% s, crossprod(s, a), crossprod(a, s),
              tcrossprod(s, t(h)), tcrossprod(t(h), s))
  serial <- withr::with_options(list(amatrix.cpu_threads = 1L), run())
  for (workers in c(2L, 6L)) {
    result <- withr::with_options(list(amatrix.cpu_threads = workers), run())
    for (j in seq_along(ref)) {
      expect_identical(result[[j]]@x, serial[[j]]@x)
      expect_equal(as.matrix(result[[j]]), as.matrix(ref[[j]]), tolerance = 1e-10)
    }
  }
})

test_that("narrow sparse products check offsets and rows before reading or writing", {
  withr::local_options(list(amatrix.cpu_threads = 4L))
  m <- 1025L
  k <- 513L
  s <- Matrix::sparseMatrix(i = rep(seq_len(m), k), j = rep(seq_len(k), each = m),
                            x = rep(c(2^53, 1, -(2^53), rep(0, k - 3L)), each = m))
  a <- adgCMatrix(s, mode = "exact")
  v <- rep(1, k)
  y <- adgeMatrix(matrix(1, m, 1L), mode = "exact")
  expect_identical((a %*% v)@x, (s %*% v)@x)
  expect_identical(crossprod(a, y)@x, Matrix::crossprod(s, matrix(1, m, 1L))@x)
  check <- function(bad) {
    expect_null(.Call(am_cpu_product, .amatrix_state, bad, v, 0L))
    expect_null(.Call(am_cpu_product, .amatrix_state, bad, y, 1L))
    expect_null(.Call(am_cpu_product, .amatrix_state, y, bad, 1L))
  }
  for (pos in c(1L, 8L, 512L, 513L, m, m * k - 3L, m * k)) {
    bad <- a
    bad@i[pos] <- if (pos %% 2L) NA_integer_ else m
    check(bad)
  }
  for (value in c(-1L, NA_integer_, m * k + 1L, 2L)) {
    bad <- a
    bad@p[129L] <- value
    check(bad)
  }
})

test_that("narrow tiles preserve each dot product through a partial panel", {
  set.seed(2944)
  s <- Matrix::rsparsematrix(385L, 513L, nnz = 67637L)
  a <- adgCMatrix(s, mode = "exact")
  for (w in c(2L, 3L, 4L, 7L, 8L, 9L, 12L, 15L, 16L, 17L)) {
    d <- matrix(rnorm(w * 513L), 513L)
    g <- matrix(rnorm(w * 385L), 385L)
    b <- adgeMatrix(d, mode = "exact")
    bt <- adgeMatrix(t(d), mode = "exact")
    z <- adgeMatrix(g, mode = "exact")
    zt <- adgeMatrix(t(g), mode = "exact")
    ref <- list(s %*% d, t(g) %*% s, crossprod(s, g), crossprod(g, s),
                tcrossprod(s, t(d)), tcrossprod(t(d), s))
    run <- function() list(a %*% b, zt %*% a, crossprod(a, z), crossprod(z, a),
                            tcrossprod(a, bt), tcrossprod(bt, a))
    serial <- withr::with_options(list(amatrix.cpu_threads = 1L), run())
    parallel <- withr::with_options(list(amatrix.cpu_threads = 4L), run())
    for (j in seq_along(ref)) {
      expect_identical(parallel[[j]]@x, serial[[j]]@x)
      expect_equal(parallel[[j]]@x, ref[[j]]@x, tolerance = 1e-10)
    }
  }
})

test_that("packed cross-products validate both sides of a worker boundary", {
  withr::local_options(list(amatrix.cpu_threads = 4L))
  nc <- 65537L
  s <- Matrix::sparseMatrix(i = rep_len(c(1L, 3L, 2L), nc), j = seq_len(nc),
                            x = rep(1, nc), dims = c(3L, nc))
  h <- matrix(as.double(1:21), 3L)
  x <- adgCMatrix(s, mode = "exact")
  y <- adgeMatrix(h, mode = "exact")
  expect_identical(crossprod(x, y)@x, Matrix::crossprod(s, h)@x)
  expect_identical(crossprod(y, x)@x, Matrix::crossprod(h, s)@x)
  rejected <- function(bad) {
    expect_null(.Call(am_cpu_product, .amatrix_state, bad, y, 1L))
    expect_null(.Call(am_cpu_product, .amatrix_state, y, bad, 1L))
  }
  for (pos in c(16384L, 32768L, 49152L, 65536L)) {
    bad <- x
    bad@p[pos + 1L] <- nc + 1L
    rejected(bad)
    bad@p[pos + 1L] <- NA_integer_
    rejected(bad)
    bad <- x
    bad@i[pos] <- 3L
    rejected(bad)
    bad <- x
    bad@i[pos + 1L] <- -1L
    rejected(bad)
  }
})

test_that("wide dense lanes preserve both sparse orientations and partial panels", {
  set.seed(65599)
  for (m in c(257L, 512L, 513L)) {
    k <- 131L
    s <- Matrix::rsparsematrix(m, k, density = 0.12)
    rownames(s) <- paste0("s", seq_len(m))
    sw <- adgCMatrix(s, mode = "exact")
    for (n in c(127L, 128L, 129L, 257L)) {
      x <- new("dgeMatrix", Dim = c(n, k), x = rnorm(n * k),
               Dimnames = list(paste0("x", seq_len(n)), NULL))
      xw <- adgeMatrix(x, mode = "exact")
      ref <- list(tcrossprod(s, x), tcrossprod(x, s))
      run <- function() list(tcrossprod(s, xw), tcrossprod(xw, s),
                             tcrossprod(sw, xw), tcrossprod(xw, sw))
      serial <- withr::with_options(list(amatrix.cpu_threads = 1L), run())
      parallel <- withr::with_options(list(amatrix.cpu_threads = 6L), run())
      for (i in seq_along(serial)) {
        want <- ref[[if (i %% 2L) 1L else 2L]]
        expect_identical(serial[[i]]@x, parallel[[i]]@x)
        expect_identical(parallel[[i]]@Dimnames, want@Dimnames)
        expect_equal(parallel[[i]]@x, want@x, tolerance = 1e-10)
      }
    }
  }
})

test_that("wide dense right sides preserve CSC term order and the last partial panel", {
  withr::local_seed(48717L)
  m <- 129L
  k <- 131L
  a <- Matrix::rsparsematrix(m - 1L, k, nnz = 1600L)
  # Exactly one nonzero in each of the first three columns of the first
  # row. Combining the cancelling pair before the prefix would give three.
  s <- rbind(Matrix::sparseMatrix(i = rep(1L, 3L), j = 1:3,
                                  x = c(3, 1e20, -1e20), dims = c(1L, k)), a)
  rownames(s) <- paste0("r", seq_len(m))
  x <- adgCMatrix(s, mode = "exact")
  for (n in c(63L, 64L, 65L, 257L, 1025L)) {
    b <- matrix(rnorm(k * n), k, dimnames = list(NULL, paste0("c", seq_len(n))))
    b[1:3, ] <- 1
    b[5:7, n] <- c(NA_real_, NaN, Inf)
    h <- new("dgeMatrix", Dim = dim(b), x = as.double(b), Dimnames = dimnames(b))
    y <- adgeMatrix(h, mode = "exact")
    expected <- s %*% h
    serial <- withr::with_options(list(amatrix.cpu_threads = 1L), x %*% y)
    parallel <- withr::with_options(list(amatrix.cpu_threads = 6L), x %*% y)
    expect_identical(parallel@x, serial@x)
    expect_identical(dimnames(parallel), dimnames(expected))
    expect_identical(parallel@x[seq.int(1L, m * n, m)], numeric(n))
    expect_equal(as.matrix(parallel), as.matrix(expected), tolerance = 1e-10)
    ordinary <- with_amatrix(keep_classes = TRUE, code = s %*% h)
    expect_identical(class(ordinary), class(expected))
    expect_identical(dimnames(ordinary), dimnames(expected))
    expect_identical(ordinary@x, serial@x)
  }
  # The transpose indexes both arrays. Reject malformed offsets and rows
  # before allocating or writing the transposed representation.
  bad <- x
  bad@p[17L] <- -1L
  expect_null(.Call(am_cpu_product, .amatrix_state, bad, y, 0L))
  bad <- x
  bad@i[7L] <- m
  expect_null(.Call(am_cpu_product, .amatrix_state, bad, y, 0L))
})

test_that("very sparse products preserve stored zeros, empty columns and odd tails", {
  withr::local_seed(71612L)
  withr::local_options(list(amatrix.cpu_threads = 1L))
  for (dims in list(c(257L, 64L), c(64L, 257L), c(513L, 511L))) {
    m <- dims[1L]
    k <- dims[2L]
    s <- Matrix::sparseMatrix(i = c(1L, 1L, 1L, 2L, m),
                              j = c(1L, 2L, k - 1L, 4L, k),
                              x = c(3, 1e20, -1e20, 0, -2), dims = dims)
    rownames(s) <- paste0("r", seq_len(m))
    empty <- Matrix::sparseMatrix(i = integer(), j = integer(), x = numeric(), dims = dims)
    for (n in c(15L, 16L, 17L, 257L, 512L)) {
      b <- matrix(rnorm(k * n), k, n)
      b[c(1L, 2L, k - 1L), ] <- 1
      colnames(b) <- paste0("b", seq_len(n))
      h <- new("dgeMatrix", Dim = dim(b), Dimnames = dimnames(b), x = as.double(b))
      y <- adgeMatrix(h, mode = "exact")
      for (a in list(s, empty)) {
        x <- adgCMatrix(a, mode = "exact")
        expected <- a %*% h
        z <- x %*% y
        expect_identical(z@x, expected@x)
        expect_identical(z@x[seq.int(1L, m * n, m)], numeric(n))
        expect_identical(dimnames(z), dimnames(expected))
        ordinary <- with_amatrix(keep_classes = TRUE, code = a %*% h)
        expect_identical(ordinary, expected)
      }
    }
    # A structural zero does not multiply Inf. A stored zero does.
    h@x[seq.int(4L, k * n, k)] <- Inf
    z <- with_amatrix(keep_classes = TRUE, code = s %*% h)
    expect_identical(z, s %*% h)
    expect_true(all(is.nan(z@x[seq.int(2L, m * n, m)])))
    expect_true(all(z@x[seq.int(3L, m * n, m)] == 0))
    x <- adgCMatrix(s, mode = "exact")
    x@i[1L] <- m
    expect_null(.Call(am_cpu_product, .amatrix_state, x, y, 0L))
  }
  # More than four entries per column, yet fewer entries than output rows.
  s <- Matrix::rsparsematrix(2047L, 256L, nnz = 1280L)
  b <- new("dgeMatrix", Dim = c(256L, 257L), x = rnorm(256L * 257L))
  expect_equal(with_amatrix(keep_classes = TRUE, code = s %*% b), s %*% b,
               tolerance = 1e-10)
})

test_that("long right sides preserve the last row and partial four and eight lane panels", {
  withr::local_seed(64117L)
  for (m in c(96L, 1281L)) {
    k <- 1537L
    n <- 131L
    a <- Matrix::rsparsematrix(m, k, nnz = k * if (m < 512L) 2L else 8L)
    a[m, k] <- 3
    b <- new("dgeMatrix", Dim = c(k, n), x = rnorm(k * n))
    for (cross in c(FALSE, TRUE)) {
      h <- if (cross) Matrix::t(a) else a
      x <- adgCMatrix(h, mode = "exact")
      y <- adgeMatrix(b, mode = "exact")
      ref <- if (cross) Matrix::crossprod(h, b) else h %*% b
      product <- if (cross) function() crossprod(x, y) else function() x %*% y
      single <- withr::with_options(list(amatrix.cpu_threads = 1L), product())
      multi <- withr::with_options(list(amatrix.cpu_threads = 6L), product())
      expect_identical(multi@x, single@x)
      expect_identical(dim(multi), dim(ref))
      expect_equal(multi@x, ref@x, tolerance = 1e-10)
    }
  }
})

test_that("sparse column pairs use disjoint output slices for odd and even widths", {
  withr::local_seed(3139L)
  for (m in c(512L, 3072L)) {
    k <- 512L
    a <- Matrix::rsparsematrix(m, k, nnz = m)
    x <- adgCMatrix(a, mode = "exact")
    for (n in c(512L, 513L)) {
      b <- new("dgeMatrix", Dim = c(k, n), x = rnorm(k * n))
      y <- adgeMatrix(b, mode = "exact")
      ref <- a %*% b
      serial <- withr::with_options(list(amatrix.cpu_threads = 1L), x %*% y)
      expect_equal(serial@x, ref@x, tolerance = 1e-10)
      for (cap in c(2L, 3L, 4L)) {
        actual <- withr::with_options(list(amatrix.cpu_threads = cap), x %*% y)
        expect_identical(actual@x, serial@x)
      }
    }
  }
})

test_that("adjacent sparse rows keep independent order, empty rows and odd tails", {
  withr::local_seed(20645L)
  for (size in list(c(129L, 130L, 33L, 1260L), c(1025L, 192L, 129L, 730L),
                    c(513L, 128L, 385L, 768L), c(1027L, 1025L, 129L, 4608L))) {
    m <- size[1L]
    k <- size[2L]
    n <- size[3L]
    a <- Matrix::rsparsematrix(m - 3L, k, nnz = size[4L])
    # Empty middle row, exact cancellation in its neighbour and a
    # stored zero in the last, unpaired row. Include an infinite RHS.
    head <- Matrix::sparseMatrix(i = rep(1L, 3L), j = 1:3,
                                 x = c(3, 2^70, -2^70), dims = c(2L, k))
    tail <- Matrix::sparseMatrix(i = 1L, j = k, x = 0, dims = c(1L, k))
    a <- rbind(head, a, tail)
    h <- matrix(rnorm(k * n), k, n)
    h[1:3, ] <- 1
    h[k, c(1L, n - 1L)] <- Inf
    b <- new("dgeMatrix", Dim = dim(h), x = as.double(h))
    x <- adgCMatrix(a, mode = "exact")
    xt <- adgCMatrix(Matrix::t(a), mode = "exact")
    y <- adgeMatrix(b, mode = "exact")
    run <- function() list(x %*% y, crossprod(xt, y), crossprod(y, xt))
    ref <- a %*% b
    expected <- list(ref, ref, Matrix::t(ref))
    serial <- withr::with_options(list(amatrix.cpu_threads = 1L), run())
    expect_identical(as.matrix(serial[[1L]])[1:2, ], matrix(0, 2L, n))
    expect_true(all(is.nan(as.matrix(serial[[1L]])[m, c(1L, n - 1L)])))
    for (cap in c(2L, 4L, 6L)) {
      parallel <- withr::with_options(list(amatrix.cpu_threads = cap), run())
      for (j in seq_along(serial)) {
        expect_identical(parallel[[j]]@x, serial[[j]]@x)
        expect_equal(parallel[[j]]@x, expected[[j]]@x, tolerance = 1e-10)
      }
    }
  }
})
