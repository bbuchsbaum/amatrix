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
